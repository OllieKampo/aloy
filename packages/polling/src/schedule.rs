//! The schedule as Python sees it. Times are seconds by a clock of the
//! caller's choice, as floats.

use std::io::{self, Read, Write};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use aloy_polling_core::runner::{Clock, Runner};
use aloy_polling_core::schedule::{Poll, SourceId};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::socket::{Socket, handle, socket_pair};

/// Checks a time or a length of time from Python.
fn seconds(name: &str, value: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(value).map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a finite number of seconds, 0 or more, but was {value}"
        ))
    })
}

/// The same moment as a float, and never an earlier one. Past 104 days a float
/// cannot hold every nanosecond, and a poll must be due by the time it says.
fn float(time: Duration) -> f64 {
    let near = time.as_secs_f64();
    match Duration::try_from_secs_f64(near) {
        Ok(read) if read < time => near.next_up(),
        _ => near,
    }
}

/// Reads `time.perf_counter()`, which counts by the same clock as Rust.
fn clock(py: Python<'_>) -> PyResult<Clock> {
    let counter = py.import("time")?.getattr("perf_counter")?;
    // The interpreter runs nothing else between this read and Rust's own.
    let time: f64 = counter.call0()?.extract()?;
    Ok(Clock::new(seconds("time.perf_counter()", time)?))
}

/// The thread that watches the clock for an event loop.
struct Watch {
    /// Readable whenever a poll has fallen due.
    wakes: Socket,
    thread: JoinHandle<()>,
}

/// When each source is next polled. It may be shared between threads.
///
/// A test steps it with times of its own. In real time, either any number of
/// threads call `run`, or an event loop reads the socket from `watch` and
/// calls `take_due`. Both go by `time.perf_counter()`.
#[pyclass(frozen, module = "aloy.polling._core")]
pub struct Schedule {
    runner: Arc<Runner>,
    watch: Mutex<Option<Watch>>,
}

#[pymethods]
impl Schedule {
    #[new]
    fn new() -> PyResult<Self> {
        Ok(Self {
            runner: Arc::new(Runner::new()?),
            watch: Mutex::new(None),
        })
    }

    /// Adds a source whose first poll is due at `first`, then one every
    /// `interval` seconds. Returns the number that names it here.
    fn add(&self, interval: f64, first: f64) -> PyResult<SourceId> {
        let every = seconds("interval", interval)?;
        if every.is_zero() {
            return Err(PyValueError::new_err(format!(
                "interval must be more than 0 seconds, but was {interval}"
            )));
        }
        let first = seconds("first", first)?;
        Ok(self.runner.update(|schedule| schedule.add(every, first)))
    }

    /// Removes a source, and says whether it was there. A fetch that is
    /// running is left to end by itself.
    fn remove(&self, source: SourceId) -> bool {
        self.runner.update(|schedule| schedule.remove(source))
    }

    /// Starts a fetch on demand at `now`, and says whether the caller should
    /// run it. If so, the next poll is due one interval later. If not, the
    /// source is being fetched already, or has been removed.
    fn start(&self, source: SourceId, now: f64) -> PyResult<bool> {
        let now = seconds("now", now)?;
        Ok(self.runner.update(|schedule| schedule.start(source, now)))
    }

    /// Ends the source's fetch at `now`. Polls that fell due while it ran
    /// are skipped.
    fn finish(&self, source: SourceId, now: f64) -> PyResult<()> {
        let now = seconds("now", now)?;
        self.runner.update(|schedule| schedule.finish(source, now));
        Ok(())
    }

    /// When the next poll is due, or `None` if there is none to wait for.
    fn next_due(&self) -> Option<f64> {
        let due = self.runner.update(|schedule| schedule.next_due());
        due.map(float)
    }

    /// Takes every poll due by `now`, earliest first, as `(source, due)`.
    /// The caller runs each fetch, then calls `finish`.
    fn take_due(&self, now: f64) -> PyResult<Vec<(SourceId, f64)>> {
        let now = seconds("now", now)?;
        if let Some(watch) = &*self.watch.lock().unwrap_or_else(PoisonError::into_inner) {
            // Before the polls are taken, so that a wake-up for a later poll
            // stays. Python's own read would let go of the interpreter.
            let _ = (&watch.wakes).read(&mut [0; 64]);
        }
        let polls = self.runner.take_due(now);
        Ok(polls
            .iter()
            .map(|poll| (poll.source, float(poll.due)))
            .collect())
    }

    /// Runs polls on this thread until `stop`, by calling
    /// `on_poll(source, due)`. The fetch has finished when that returns.
    fn run(&self, py: Python<'_>, on_poll: Py<PyAny>) -> PyResult<()> {
        let clock = clock(py)?;
        // Lets go of the interpreter for good, and takes it for each poll.
        py.detach(|| {
            self.runner.run(clock, |polls| {
                Python::attach(|py| {
                    for Poll { source, due } in polls {
                        if let Err(error) = on_poll.call1(py, (source, float(due))) {
                            error.write_unraisable(py, Some(on_poll.bind(py)));
                        }
                    }
                });
            });
        });
        Ok(())
    }

    /// Starts to watch the clock for an event loop, and returns the handle of
    /// a socket, which the caller closes. The socket can be read whenever a
    /// poll has fallen due. The loop then calls `take_due`.
    fn watch(&self, py: Python<'_>) -> PyResult<u64> {
        let clock = clock(py)?;
        let mut watch = self.watch.lock().unwrap_or_else(PoisonError::into_inner);
        if watch.is_some() {
            return Err(PyRuntimeError::new_err(
                "this schedule is being watched already, and one event loop can run it. \
                 Make a new Schedule for another loop",
            ));
        }
        let (wakes, wake) = socket_pair()?;
        let socket = handle(&wakes)?;
        let runner = self.runner.clone();
        // It never takes the interpreter, so a busy one cannot delay it.
        let thread = thread::Builder::new()
            .name("aloy-polling".into())
            .spawn(move || {
                runner.watch(clock, || match (&wake).write(&[0]) {
                    Ok(_) => true,
                    // A full socket already holds a wake-up.
                    Err(error) => error.kind() == io::ErrorKind::WouldBlock,
                });
            })?;
        *watch = Some(Watch { wakes, thread });
        Ok(socket)
    }

    /// Stops the schedule for good. Each call to `run` returns once the poll
    /// it is running ends.
    fn stop(&self, py: Python<'_>) {
        self.runner.stop();
        let watch = self
            .watch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(Watch { thread, .. }) = watch {
            // A thread that panicked has said so already.
            let _ = py.detach(|| thread.join());
        }
    }
}

impl Drop for Schedule {
    fn drop(&mut self) {
        // Ends the watching thread, if there is one.
        self.runner.stop();
    }
}
