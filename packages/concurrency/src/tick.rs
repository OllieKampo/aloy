//! The binding for the channel that `tick` makes.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use aloy_concurrency_core::channel::{Overflow, ReceiveError};
use aloy_concurrency_core::tick as core;
use aloy_concurrency_core::wait::{Place, WaitError, Waiter, Wake};
use pyo3::exceptions::{PyTimeoutError, PyTypeError, PyValueError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::{IntoPyObjectExt, PyTraverseError, intern};

use crate::channel::{Channel, ChannelClosed, limit_from};
use crate::task::{Call, Look, begin, raised, visit_tasks};
use crate::waiting::{Caller, LONGEST, Stop, describe, seconds_from, sleep, timeout_from};

/// Reads the `interval` of a tick, in seconds.
fn interval_from(object: &Bound<'_, PyAny>) -> PyResult<f64> {
    let fix = "it is the time from one tick to the next, as in tick(1.0)";
    let interval = seconds_from("interval", object, fix)?;
    if !(core::SHORTEST.as_secs_f64()..=LONGEST).contains(&interval) {
        return Err(PyValueError::new_err(format!(
            "interval must be from 1e-6 to 1e9 seconds, but got {}; {fix}",
            describe(object)
        )));
    }
    Ok(interval)
}

/// How far apart Python's clock and ours may be, in seconds, before the times
/// of the ticks follow Python's. Its clock on Windows can move in steps of 16
/// ms, so any less would have the times jump about.
const APART: f64 = 0.05;

/// Reads `time.monotonic()`.
fn monotonic(py: Python<'_>) -> PyResult<f64> {
    py.import(intern!(py, "time"))?
        .call_method0(intern!(py, "monotonic"))?
        .extract()
}

/// Reads Python's clock and then ours, with nearly no time in between. Returns
/// how long that was too, in seconds.
///
/// A thread that is paused in between would take the pause for a difference
/// between the clocks, so it reads them again.
fn both_clocks(py: Python<'_>) -> PyResult<(f64, Instant, f64)> {
    const CLOSE: f64 = 2e-5;
    const TRIES: usize = 5;
    let mut best: Option<(f64, Instant, f64)> = None;
    for _ in 0..TRIES {
        let before = Instant::now();
        let shown = monotonic(py)?;
        let ours = Instant::now();
        let between = (ours - before).as_secs_f64();
        if between < CLOSE {
            return Ok((shown, ours, between));
        }
        if best.is_none_or(|(_, _, shortest)| between < shortest) {
            best = Some((shown, ours, between));
        }
    }
    Ok(best.expect("it has tried at least once"))
}

/// A channel that receives on a timer. The private compiled class behind
/// `aloy.concurrency.tick`.
///
/// It overrides every call that has to do with values. The channel that it
/// extends stays empty.
#[pyclass(frozen, subclass, extends = Channel, module = "aloy.concurrency._core")]
pub struct Ticks {
    pub(crate) core: core::Ticks,
    start: Instant,
    /// What Python's clock showed at the start, as the bits of a float.
    began: AtomicU64,
}

impl Ticks {
    /// When a tick was due, by Python's clock.
    pub(crate) fn time(&self, py: Python<'_>, tick: u64) -> PyResult<f64> {
        let (shown, ours, between) = both_clocks(py)?;
        let began = shown - (ours - self.start).as_secs_f64();
        let mut known = f64::from_bits(self.began.load(Ordering::Relaxed));
        // On Windows, the clock of Python 3.12 is not the one that the ticks
        // go by. The two part by a second a day.
        if (began - known).abs() > APART + between {
            self.began.store(began.to_bits(), Ordering::Relaxed);
            known = began;
        }
        Ok(known + self.core.offset(tick))
    }

    fn receive_within(
        &self,
        py: Python<'_>,
        name: &'static str,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let timeout = timeout_from(timeout)?;
        let sleep = sleep(py, Caller::Call(name), timeout, true)?;
        match self.core.receive_with(sleep) {
            Ok(tick) => self.time(py, tick),
            Err(WaitError::GaveUp(Stop::Raised(error))) => Err(error),
            Err(WaitError::GaveUp(Stop::TimedOut)) => {
                Err(self.not_yet(timeout.unwrap_or_default()))
            }
            Err(WaitError::Closed) => Err(has_ended()),
        }
    }

    fn not_yet(&self, timeout: Duration) -> PyErr {
        PyTimeoutError::new_err(format!(
            "no tick was due within timeout={} seconds; catch TimeoutError, or give a \
             timeout longer than the interval of {} seconds",
            timeout.as_secs_f64(),
            self.core.interval()
        ))
    }

    fn refuse(value: &Bound<'_, PyAny>) -> PyErr {
        PyTypeError::new_err(format!(
            "a tick cannot be sent to, but got {}; it receives from the clock alone, so make \
             a Channel() for values of your own, also to stand in for a tick in a test",
            describe(value)
        ))
    }
}

fn has_ended() -> PyErr {
    ChannelClosed::new_err(
        "the tick is closed, so no more will come; loop over the tick, which ends here, or \
         catch ChannelClosed",
    )
}

/// A task that receives a tick.
struct Receiving {
    ticks: Py<Ticks>,
    place: Place,
    /// Whether it gives a list, as `receive_many_async` does.
    many: bool,
}

impl Call for Receiving {
    fn look(
        &mut self,
        py: Python<'_>,
        waker: Option<&dyn Fn() -> Arc<dyn Wake>>,
    ) -> PyResult<Look> {
        let ticks = self.ticks.get();
        let place = &mut self.place;
        let waiter = waker.map(|waker| Waiter { place, waker });
        match ticks.core.receive_or_wait(waiter) {
            Ok(tick) => {
                let time = ticks.time(py, tick)?;
                let received = if self.many {
                    [time].into_py_any(py)
                } else {
                    time.into_py_any(py)
                };
                received.map(Look::Found)
            }
            Err(ReceiveError::Empty) => Ok(Look::Nothing(Some(ticks.core.next_due()))),
            Err(ReceiveError::Closed) => Err(has_ended()),
        }
    }

    fn leave(&mut self, _py: Python<'_>) {
        self.ticks.get().core.leave(&mut self.place);
    }

    fn time_out(&self, _py: Python<'_>, timeout: Duration) -> PyResult<Py<PyAny>> {
        Err(self.ticks.get().not_yet(timeout))
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.ticks)
    }
}

#[pymethods]
impl Ticks {
    #[new]
    fn new(py: Python<'_>, interval: &Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
        let interval = interval_from(interval)?;
        let (began, start, _) = both_clocks(py)?;
        let ticks = Self {
            core: core::Ticks::new(start, interval),
            start,
            began: AtomicU64::new(began.to_bits()),
        };
        let empty = Channel::with(None, Overflow::Wait);
        Ok(PyClassInitializer::from(empty).add_subclass(ticks))
    }

    /// Refuse the value: a tick receives from the clock alone.
    #[pyo3(signature = (value, *, timeout = None))]
    fn send(&self, value: &Bound<'_, PyAny>, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let _ = timeout;
        Err(Self::refuse(value))
    }

    /// Take the latest tick, waiting until one is due.
    ///
    /// timeout is in seconds. Raises TimeoutError once it has passed, and
    /// ChannelClosed if the tick is closed.
    ///
    /// Cost: O(1).
    #[pyo3(signature = (*, timeout = None))]
    fn receive(&self, py: Python<'_>, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<f64> {
        self.receive_within(py, "receive", timeout)
    }

    /// Take the latest tick as a list of one, waiting until one is due.
    ///
    /// timeout is in seconds. Raises TimeoutError once it has passed, and
    /// ChannelClosed if the tick is closed.
    ///
    /// Cost: O(1).
    #[pyo3(signature = (limit, *, timeout = None))]
    fn receive_many(
        &self,
        py: Python<'_>,
        limit: &Bound<'_, PyAny>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f64>> {
        limit_from(limit)?;
        Ok(vec![self.receive_within(py, "receive_many", timeout)?])
    }

    // The calls for asyncio, as those of the channel.

    #[pyo3(signature = (value, timeout))]
    fn _begin_send(
        &self,
        value: &Bound<'_, PyAny>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let _ = timeout;
        Err(Self::refuse(value))
    }

    #[pyo3(signature = (timeout))]
    fn _begin_receive(
        slf: &Bound<'_, Self>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let timeout = timeout_from(timeout)?;
        let call = Receiving {
            ticks: slf.clone().unbind(),
            place: Place::default(),
            many: false,
        };
        begin(slf.py(), "receive_async", call, timeout)
    }

    #[pyo3(signature = (limit, timeout))]
    fn _begin_receive_many(
        slf: &Bound<'_, Self>,
        limit: &Bound<'_, PyAny>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        limit_from(limit)?;
        let timeout = timeout_from(timeout)?;
        let call = Receiving {
            ticks: slf.clone().unbind(),
            place: Place::default(),
            many: true,
        };
        begin(slf.py(), "receive_many_async", call, timeout)
    }

    /// End the tick. Closing twice does no harm.
    ///
    /// Cost: O(k) for k threads and tasks that wait.
    fn close(&self) -> PyResult<()> {
        self.core.close();
        raised()
    }

    /// Whether the tick has been closed.
    ///
    /// Cost: O(1).
    #[getter]
    fn closed(&self) -> bool {
        self.core.is_closed()
    }

    fn __len__(&self) -> usize {
        self.core.is_due(Instant::now()).into()
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        // A loop in C, such as that of `list(tick)`, never looks itself.
        py.check_signals()?;
        let sleep = sleep(py, Caller::For, None, true)?;
        match self.core.receive_with(sleep) {
            Ok(tick) => self.time(py, tick).map(Some),
            Err(WaitError::GaveUp(Stop::Raised(error))) => Err(error),
            Err(_) => Ok(None),
        }
    }

    fn __repr__(&self) -> String {
        let closed = if self.core.is_closed() {
            ", closed"
        } else {
            ""
        };
        format!("<Channel: a tick every {} s{closed}>", self.core.interval())
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit_tasks(&visit, |each| self.core.for_each_waker(each))
    }

    fn __clear__(&self) {
        drop(self.core.forget_waiters());
    }
}
