//! The binding for `Channel`.
//!
//! A value enters or leaves the channel only while the thread holds the
//! interpreter, and a thread lets go of it only to sleep. Python's garbage
//! collector relies on that: it counts the references that a channel holds,
//! and a value taken out in the middle of its count would look like garbage.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use aloy_concurrency_core::channel::{self as core, Overflow, ReceiveError, SendError};
use aloy_concurrency_core::wait::{Place, WaitError, Waiter, Wake};
use pyo3::IntoPyObjectExt;
use pyo3::PyTraverseError;
use pyo3::exceptions::{
    PyOverflowError, PyRuntimeError, PyTimeoutError, PyTypeError, PyValueError,
};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyGenericAlias, PyString, PyType};

use crate::task::{Call, Look, begin, raised, visit_tasks};
use crate::waiting::{Caller, Stop, describe, sleep, timeout_from};

pyo3::create_exception!(
    aloy.concurrency,
    ChannelClosed,
    PyRuntimeError,
    "Raised by sending to a closed channel, and by receiving from one that is
closed and empty.

``for value in channel`` ends quietly instead, so a loop that receives until
the end needs no ``except``. Raising costs O(1).

>>> from aloy.concurrency import Channel, ChannelClosed
>>> channel: Channel[str] = Channel()
>>> channel.close()
>>> try:
...     channel.send(\"late\")
... except ChannelClosed:
...     print(\"nobody is listening\")
nobody is listening
"
);

/// Reads a count of at least 1. One larger than any channel is no limit.
fn count_from(name: &str, object: &Bound<'_, PyAny>, fix: &str) -> PyResult<NonZeroUsize> {
    let py = object.py();
    let not_an_int = || {
        PyTypeError::new_err(format!(
            "{name} must be an int of at least 1, but got {}; {fix}",
            describe(object)
        ))
    };
    if object.is_instance_of::<PyBool>() {
        return Err(not_an_int());
    }
    // This takes all that Python counts with, such as NumPy's integers.
    let count = match object.extract::<i64>() {
        Ok(count) => usize::try_from(count).ok().and_then(NonZeroUsize::new),
        Err(error) if error.is_instance_of::<PyTypeError>(py) => return Err(not_an_int()),
        Err(error) if error.is_instance_of::<PyOverflowError>(py) && object.gt(0)? => {
            Some(NonZeroUsize::MAX)
        }
        Err(_) => None,
    };
    count.ok_or_else(|| {
        PyValueError::new_err(format!(
            "{name} must be at least 1, but got {}; {fix}",
            describe(object)
        ))
    })
}

/// Reads the `limit` of `receive_many`.
pub(crate) fn limit_from(object: &Bound<'_, PyAny>) -> PyResult<NonZeroUsize> {
    let fix = "it is the most values to take at once, as in receive_many(100)";
    count_from("limit", object, fix)
}

fn overflow_from(object: &Bound<'_, PyAny>) -> PyResult<Overflow> {
    let invalid = || {
        format!(
            "overflow must be 'wait' or 'drop_oldest', but got {}; pass \
             overflow='drop_oldest' to drop the oldest value when the channel is full, or \
             leave it out to have the sender wait",
            describe(object)
        )
    };
    let Ok(text) = object.cast::<PyString>() else {
        return Err(PyTypeError::new_err(invalid()));
    };
    match &*text.to_cow()? {
        "wait" => Ok(Overflow::Wait),
        "drop_oldest" => Ok(Overflow::DropOldest),
        _ => Err(PyValueError::new_err(invalid())),
    }
}

/// Makes the channel's reference to a value.
#[cfg(not(all(Py_GIL_DISABLED, not(Py_LIMITED_API))))]
fn hold(value: &Bound<'_, PyAny>) -> Py<PyAny> {
    value.clone().unbind()
}

/// Makes the channel's reference to a value.
///
/// Without the GIL, Python counts the references of the thread that made an
/// object apart from those of all others. The receiver drops this one, so it
/// is counted among the others from the start. Counted as the sender's, it
/// would have to go back: the receiver would queue the value for the sender
/// under a lock that both then fight over, which on some processors takes
/// longer than all else that a channel does.
///
/// Only a build for one version of Python sees the counts, so tools/wheels.py
/// builds one for each free-threaded version. A later one needs its own, and
/// a look at whether `Py_INCREF` there still does what this does.
#[cfg(all(Py_GIL_DISABLED, not(Py_LIMITED_API)))]
#[allow(unsafe_code)]
fn hold(value: &Bound<'_, PyAny>) -> Py<PyAny> {
    use std::sync::atomic::Ordering::Relaxed;

    /// One reference in `ob_ref_shared`, whose low two bits are flags.
    const ONE: isize = 1 << 2;

    let object = value.as_ptr();
    // SAFETY: `value` keeps the object alive. This is what `Py_INCREF` does
    // on a thread that did not make the object, and Python allows that on any
    // thread. An immortal object, whose local count is the largest, is left
    // alone, as there. The new reference is then owned by what is returned.
    unsafe {
        if (*object).ob_ref_local.load(Relaxed) != u32::MAX {
            (*object).ob_ref_shared.fetch_add(ONE, Relaxed);
        }
        Bound::from_owned_ptr(value.py(), object).unbind()
    }
}

/// A queue between threads. The private compiled class behind
/// `aloy.concurrency.Channel`.
#[pyclass(frozen, subclass, weakref, module = "aloy.concurrency._core")]
pub struct Channel {
    pub(crate) core: core::Channel<Py<PyAny>>,
}

impl Channel {
    pub(crate) fn with(capacity: Option<NonZeroUsize>, overflow: Overflow) -> Self {
        Self {
            core: core::Channel::new(capacity, overflow),
        }
    }

    /// Passes on what was received. If a signal's handler has raised while a
    /// sender was woken, the values go back instead, so that none is lost.
    #[inline]
    pub(crate) fn keep<R>(&self, received: R) -> PyResult<R>
    where
        R: IntoIterator<Item = Py<PyAny>, IntoIter: DoubleEndedIterator>,
    {
        let Err(error) = raised() else {
            return Ok(received);
        };
        self.core.give_back(received.into_iter());
        // Another signal, if there was one, is no more to be told than this.
        let _ = raised();
        Err(error)
    }

    /// Whether a receive is sure not to wait.
    fn may_receive(&self) -> bool {
        self.core.has_value() != Some(false)
    }

    fn no_room(&self, timeout: Duration) -> PyErr {
        PyTimeoutError::new_err(format!(
            "the channel had no room within timeout={} seconds, since its capacity of {} is \
             taken up; catch TimeoutError to drop the value, or give a longer timeout",
            timeout.as_secs_f64(),
            self.core.capacity().map_or(0, NonZeroUsize::get)
        ))
    }
}

fn takes_no_more() -> PyErr {
    ChannelClosed::new_err(
        "the channel is closed, so it takes no more values; call close() only after the \
         last send, or catch ChannelClosed",
    )
}

fn has_ended() -> PyErr {
    ChannelClosed::new_err(
        "the channel is closed and empty, so no value will come; loop over the \
         channel, which ends here, or catch ChannelClosed",
    )
}

fn no_value(timeout: Duration) -> PyErr {
    PyTimeoutError::new_err(format!(
        "the channel had no value within timeout={} seconds; catch TimeoutError, or give a \
         longer timeout",
        timeout.as_secs_f64()
    ))
}

/// The error of a receive that found nothing.
fn nothing(error: WaitError<Stop>, timeout: Option<Duration>) -> PyErr {
    if let Err(error) = raised() {
        return error;
    }
    match error {
        WaitError::GaveUp(Stop::Raised(error)) => error,
        WaitError::GaveUp(Stop::TimedOut) => no_value(timeout.unwrap_or_default()),
        WaitError::Closed => has_ended(),
    }
}

/// A task that receives.
struct Receiving {
    channel: Py<Channel>,
    place: Place,
    /// The most values to take, for `receive_many_async`.
    limit: Option<NonZeroUsize>,
}

impl Call for Receiving {
    fn look(
        &mut self,
        py: Python<'_>,
        waker: Option<&dyn Fn() -> Arc<dyn Wake>>,
    ) -> PyResult<Look> {
        let channel = self.channel.get();
        let place = &mut self.place;
        let waiter = waker.map(|waker| Waiter { place, waker });
        let received = if let Some(limit) = self.limit {
            let received = channel.core.receive_many_or_wait(limit, waiter);
            received.map(|values| channel.keep(values)?.into_py_any(py))
        } else {
            let received = channel.core.receive_or_wait(waiter);
            received.map(|value| channel.keep([value]).map(|[value]| value))
        };
        match received {
            Ok(value) => Ok(Look::Found(value?)),
            Err(ReceiveError::Empty) => Ok(Look::Nothing(None)),
            Err(ReceiveError::Closed) => Err(has_ended()),
        }
    }

    fn leave(&mut self, _py: Python<'_>) {
        self.channel.get().core.leave_receivers(&mut self.place);
    }

    fn time_out(&self, _py: Python<'_>, timeout: Duration) -> PyResult<Py<PyAny>> {
        Err(no_value(timeout))
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.channel)
    }
}

/// A task that sends.
struct Sending {
    channel: Py<Channel>,
    place: Place,
    /// Gone once it is sent.
    value: Option<Py<PyAny>>,
}

impl Call for Sending {
    fn look(
        &mut self,
        py: Python<'_>,
        waker: Option<&dyn Fn() -> Arc<dyn Wake>>,
    ) -> PyResult<Look> {
        let place = &mut self.place;
        let waiter = waker.map(|waker| Waiter { place, waker });
        let value = self
            .value
            .take()
            .expect("a value that is refused comes back");
        match self.channel.get().core.send_or_wait(value, waiter) {
            Ok(_dropped) => raised().map(|()| Look::Found(py.None())),
            Err(SendError::Closed(_)) => Err(takes_no_more()),
            Err(SendError::Full(value)) => {
                self.value = Some(value);
                Ok(Look::Nothing(None))
            }
        }
    }

    fn leave(&mut self, _py: Python<'_>) {
        self.channel.get().core.leave_senders(&mut self.place);
    }

    fn time_out(&self, _py: Python<'_>, timeout: Duration) -> PyResult<Py<PyAny>> {
        Err(self.channel.get().no_room(timeout))
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.channel)?;
        visit.call(&self.value)
    }
}

#[pymethods]
impl Channel {
    #[new]
    #[pyo3(
        signature = (capacity = None, *, overflow = None),
        text_signature = "(capacity=None, *, overflow='wait')"
    )]
    fn new(
        capacity: Option<&Bound<'_, PyAny>>,
        overflow: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let fix = "leave it out for a channel with no limit, or use capacity=1 to hold one \
                   value at a time";
        let capacity = capacity
            .map(|capacity| count_from("capacity", capacity, fix))
            .transpose()?;
        let overflow = overflow.map_or(Ok(Overflow::Wait), overflow_from)?;
        if capacity.is_none() && overflow == Overflow::DropOldest {
            return Err(PyValueError::new_err(
                "overflow='drop_oldest' needs a capacity, since a channel without one is \
                 never full; pass capacity=1 to keep only the newest value",
            ));
        }
        Ok(Self::with(capacity, overflow))
    }

    /// Add a value, waiting while the channel is full.
    ///
    /// timeout is in seconds. Raises TimeoutError once it has passed, and
    /// ChannelClosed if the channel is closed. The value is then not sent.
    ///
    /// Cost: O(1).
    #[pyo3(signature = (value, *, timeout = None))]
    fn send(
        &self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let timeout = timeout_from(timeout)?;
        let can_wait = self.core.capacity().is_some() && self.core.overflow() == Overflow::Wait;
        let limit = if can_wait {
            timeout
        } else {
            Some(Duration::ZERO)
        };
        let sleep = sleep(py, Caller::Call("send"), limit, self.core.has_room())?;
        let sent = self.core.send_with(hold(value), sleep);
        raised()?;
        match sent {
            Ok(_dropped) => Ok(()),
            Err(WaitError::GaveUp(Stop::Raised(error))) => Err(error),
            Err(WaitError::GaveUp(Stop::TimedOut)) => {
                Err(self.no_room(timeout.unwrap_or_default()))
            }
            Err(WaitError::Closed) => Err(takes_no_more()),
        }
    }

    /// Take the oldest value, waiting while the channel is empty.
    ///
    /// timeout is in seconds. Raises TimeoutError once it has passed, and
    /// ChannelClosed if the channel is closed and empty.
    ///
    /// Cost: O(1).
    #[pyo3(signature = (*, timeout = None))]
    fn receive(&self, py: Python<'_>, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let timeout = timeout_from(timeout)?;
        let sleep = sleep(py, Caller::Call("receive"), timeout, self.may_receive())?;
        let received = self.core.receive_with(sleep);
        match received {
            Ok(value) => self.keep([value]).map(|[value]| value),
            Err(error) => Err(nothing(error, timeout)),
        }
    }

    /// Take up to limit values as a list, waiting only for the first.
    ///
    /// It takes whatever is there, so the list is never empty, and makes room at
    /// once for as many more. timeout is in seconds. Raises TimeoutError once it
    /// has passed, and ChannelClosed if the channel is closed and empty.
    ///
    /// Cost: O(k) for k values.
    #[pyo3(signature = (limit, *, timeout = None))]
    fn receive_many(
        &self,
        py: Python<'_>,
        limit: &Bound<'_, PyAny>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let limit = limit_from(limit)?;
        let timeout = timeout_from(timeout)?;
        let sleep = sleep(
            py,
            Caller::Call("receive_many"),
            timeout,
            self.may_receive(),
        )?;
        let received = self.core.receive_many_with(limit, sleep);
        match received {
            Ok(values) => self.keep(values),
            Err(error) => Err(nothing(error, timeout)),
        }
    }

    // The calls below are for asyncio. Each returns its result, or a `Pending`
    // to await if it has to wait.

    #[pyo3(signature = (value, timeout))]
    fn _begin_send(
        slf: &Bound<'_, Self>,
        value: &Bound<'_, PyAny>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let timeout = timeout_from(timeout)?;
        let call = Sending {
            channel: slf.clone().unbind(),
            place: Place::default(),
            value: Some(hold(value)),
        };
        begin(slf.py(), "send_async", call, timeout)
    }

    #[pyo3(signature = (timeout))]
    fn _begin_receive(
        slf: &Bound<'_, Self>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let timeout = timeout_from(timeout)?;
        let call = Receiving {
            channel: slf.clone().unbind(),
            place: Place::default(),
            limit: None,
        };
        begin(slf.py(), "receive_async", call, timeout)
    }

    #[pyo3(signature = (limit, timeout))]
    fn _begin_receive_many(
        slf: &Bound<'_, Self>,
        limit: &Bound<'_, PyAny>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let limit = Some(limit_from(limit)?);
        let timeout = timeout_from(timeout)?;
        let call = Receiving {
            channel: slf.clone().unbind(),
            place: Place::default(),
            limit,
        };
        begin(slf.py(), "receive_many_async", call, timeout)
    }

    /// End the channel. Closing twice does no harm.
    ///
    /// What was sent before can still be received. A sender that waits for
    /// room raises ChannelClosed.
    ///
    /// Cost: O(k) for k threads and tasks that wait.
    fn close(&self) -> PyResult<()> {
        self.core.close();
        raised()
    }

    /// Whether the channel has been closed. Values may be left in it.
    ///
    /// Cost: O(1).
    #[getter]
    fn closed(&self) -> bool {
        self.core.is_closed()
    }

    fn __len__(&self) -> usize {
        self.core.len()
    }

    /// Without it an empty channel would be false, and `if channel:` a trap.
    fn __bool__(&self) -> bool {
        true
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        // A loop in C, such as that of `list(channel)`, never looks itself.
        py.check_signals()?;
        let sleep = sleep(py, Caller::For, None, self.may_receive())?;
        match self.core.receive_with(sleep) {
            Ok(value) => self.keep([value]).map(|[value]| Some(value)),
            Err(WaitError::Closed) => Ok(None),
            Err(error) => Err(nothing(error, None)),
        }
    }

    fn __repr__(&self) -> String {
        let mut text = format!("<Channel: {} waiting", self.core.len());
        if let Some(capacity) = self.core.capacity() {
            text += &format!(", capacity {capacity}");
        }
        if self.core.overflow() == Overflow::DropOldest {
            text += ", drops its oldest";
        }
        text + if self.core.is_closed() {
            ", closed>"
        } else {
            ">"
        }
    }

    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "a Channel cannot be copied or pickled, since it belongs to the threads that \
             share it; pass the channel itself to a thread, or use multiprocessing.Queue \
             between processes",
        ))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        let mut result = Ok(());
        self.core.for_each(|value| {
            if result.is_ok() {
                result = visit.call(value);
            }
        });
        result?;
        visit_tasks(&visit, |each| self.core.for_each_waker(each))
    }

    fn __clear__(&self) {
        drop(self.core.clear());
        drop(self.core.forget_waiters());
    }

    #[classmethod]
    #[pyo3(signature = (item, /))]
    fn __class_getitem__(cls: &Bound<'_, PyType>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        Ok(PyGenericAlias::new(cls.py(), cls.as_any(), item)?
            .into_any()
            .unbind())
    }
}
