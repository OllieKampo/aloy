//! The binding for `Channel`.
//!
//! A value enters or leaves the channel only while the thread holds the
//! interpreter, and a thread lets go of it only to sleep. Python's garbage
//! collector relies on that: it counts the references that a channel holds,
//! and a value taken out in the middle of its count would look like garbage.

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use aloy_concurrency_core::channel::{self as core, Overflow, WaitError};
use aloy_concurrency_core::wait::Rest;
use pyo3::PyTraverseError;
use pyo3::exceptions::{
    PyOverflowError, PyRuntimeError, PyTimeoutError, PyTypeError, PyValueError,
};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyGenericAlias, PyString, PyType};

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

/// The longest `timeout`, some 31 years, as in `aloy-polling`. A longer one
/// is more likely to be a mistake, such as nanoseconds, than a wait.
const LONGEST: f64 = 1e9;

/// Quotes a value in an error message, with its type.
fn describe(object: &Bound<'_, PyAny>) -> String {
    let text = object.repr().map_or_else(
        |_| String::from("a value whose repr fails"),
        |repr| repr.to_string_lossy().into_owned(),
    );
    let kind = object.get_type();
    match kind.qualname() {
        Ok(kind) => format!("{text} ({kind})"),
        Err(_) => text,
    }
}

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

/// Reads a `timeout` in seconds.
fn timeout_from(object: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Duration>> {
    let Some(object) = object else {
        return Ok(None);
    };
    let seconds = match object.extract::<f64>() {
        Ok(seconds) => seconds,
        // An int too large for a float is out of range whatever its sign.
        Err(error) if error.is_instance_of::<PyOverflowError>(object.py()) => f64::INFINITY,
        Err(_) => {
            let fix = if object.hasattr("total_seconds")? {
                "pass its total_seconds()"
            } else {
                "leave it out to wait without a limit"
            };
            return Err(PyTypeError::new_err(format!(
                "timeout must be a number of seconds, such as 2.5, but got {}; {fix}",
                describe(object)
            )));
        }
    };
    if !(0.0..=LONGEST).contains(&seconds) {
        return Err(PyValueError::new_err(format!(
            "timeout must be from 0 to 1e9 seconds, but got {}; clamp a computed one with \
             max(timeout, 0), or leave it out to wait without a limit",
            describe(object)
        )));
    }
    Ok(Some(Duration::from_secs_f64(seconds)))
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

/// Why a wait ended with nothing.
enum Stop {
    TimedOut,
    /// A signal's handler raised, as it does for Ctrl-C.
    Raised(PyErr),
}

/// Runs the handlers of any signals that have come, which Python leaves to
/// the main thread. Returns whether this is that thread.
fn run_signal_handlers() -> Result<bool, Stop> {
    // Once Python is exiting there are no more handlers to run.
    Python::try_attach(|py| {
        let threading = py.import("threading")?;
        let main = threading.call_method0("main_thread")?.getattr("ident")?;
        if !main.eq(threading.call_method0("get_ident")?)? {
            return Ok(false);
        }
        py.check_signals()?;
        Ok(true)
    })
    .unwrap_or(Ok(false))
    .map_err(Stop::Raised)
}

/// Sleeps without the interpreter whenever the core has to wait.
fn sleep(
    py: Python<'_>,
    timeout: Option<Duration>,
) -> impl FnMut(Rest<'_>) -> Result<(), Stop> + use<'_> {
    let mut until = None;
    move |rest| {
        // Letting go of the interpreter, even to look again, can mean a wait
        // of several ms to have it back.
        if timeout.is_some_and(|timeout| timeout.is_zero()) {
            return Err(Stop::TimedOut);
        }
        // A thread that is woken often, and each time finds the value taken,
        // never sleeps for long enough to be called on to look for these.
        py.check_signals().map_err(Stop::Raised)?;
        if until.is_none() {
            until = timeout.map(|timeout| Instant::now() + timeout);
        }
        match py.detach(|| rest.rest(until, run_signal_handlers))? {
            true => Ok(()),
            false => Err(Stop::TimedOut),
        }
    }
}

/// A queue between threads. The private compiled class behind
/// `aloy.concurrency.Channel`.
#[pyclass(frozen, subclass, weakref, module = "aloy.concurrency._core")]
pub struct Channel {
    core: core::Channel<Py<PyAny>>,
}

impl Channel {
    /// The error of a receive that found nothing.
    fn nothing(&self, error: WaitError<Stop>, timeout: Option<Duration>) -> PyErr {
        match error {
            WaitError::GaveUp(Stop::Raised(error)) => error,
            WaitError::GaveUp(Stop::TimedOut) => {
                let seconds = timeout.unwrap_or_default().as_secs_f64();
                PyTimeoutError::new_err(format!(
                    "the channel had no value within timeout={seconds} seconds; catch \
                     TimeoutError, or give a longer timeout"
                ))
            }
            WaitError::Closed => ChannelClosed::new_err(
                "the channel is closed and empty, so no value will come; receive with \
                 `for value in channel`, which ends here, or catch ChannelClosed",
            ),
        }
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
        Ok(Self {
            core: core::Channel::new(capacity, overflow),
        })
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
        match self.core.send_with(hold(value), sleep(py, timeout)) {
            Ok(_dropped) => Ok(()),
            Err(WaitError::GaveUp(Stop::Raised(error))) => Err(error),
            Err(WaitError::GaveUp(Stop::TimedOut)) => {
                let seconds = timeout.unwrap_or_default().as_secs_f64();
                let capacity = self.core.capacity().map_or(0, NonZeroUsize::get);
                Err(PyTimeoutError::new_err(format!(
                    "the channel had no room within timeout={seconds} seconds, since its \
                     capacity of {capacity} is taken up; catch TimeoutError to drop the \
                     value, or give a longer timeout"
                )))
            }
            Err(WaitError::Closed) => Err(ChannelClosed::new_err(
                "the channel is closed, so it takes no more values; call close() only \
                 after the last send, or catch ChannelClosed",
            )),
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
        self.core
            .receive_with(sleep(py, timeout))
            .map_err(|error| self.nothing(error, timeout))
    }

    /// Take up to limit values as a list, waiting only for the first.
    ///
    /// It takes whatever is there, so the list is never empty. timeout is in
    /// seconds. Raises TimeoutError once it has passed, and ChannelClosed if
    /// the channel is closed and empty.
    ///
    /// Cost: O(k) for k values.
    #[pyo3(signature = (limit, *, timeout = None))]
    fn receive_many(
        &self,
        py: Python<'_>,
        limit: &Bound<'_, PyAny>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let fix = "it is the most values to take at once, as in receive_many(100)";
        let limit = count_from("limit", limit, fix)?;
        let timeout = timeout_from(timeout)?;
        self.core
            .receive_many_with(limit, sleep(py, timeout))
            .map_err(|error| self.nothing(error, timeout))
    }

    /// End the channel. Closing twice does no harm.
    ///
    /// What was sent before can still be received. A sender that waits for
    /// room raises ChannelClosed.
    ///
    /// Cost: O(k) for k threads that wait.
    fn close(&self) {
        self.core.close();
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
        match self.core.receive_with(sleep(py, None)) {
            Ok(value) => Ok(Some(value)),
            Err(WaitError::Closed) => Ok(None),
            Err(error) => Err(self.nothing(error, None)),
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
        result
    }

    fn __clear__(&self) {
        drop(self.core.clear());
    }

    #[classmethod]
    #[pyo3(signature = (item, /))]
    fn __class_getitem__(cls: &Bound<'_, PyType>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        Ok(PyGenericAlias::new(cls.py(), cls.as_any(), item)?
            .into_any()
            .unbind())
    }
}
