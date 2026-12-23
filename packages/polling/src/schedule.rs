//! The schedule as Python sees it. Times are seconds by a clock of the
//! caller's choice, as floats.

use std::io::{self, Read, Write};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use aloy_polling_core::runner::{Clock, Runner};
use aloy_polling_core::schedule::SourceId;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::socket::{Socket, handle, socket_pair};

/// Checks a time from Python.
fn seconds(name: &str, value: f64) -> PyResult<Duration> {
    seconds_from(0.0, name, value)
}

/// Checks a length of time from Python that must be `least` or more.
fn seconds_from(least: f64, name: &str, value: f64) -> PyResult<Duration> {
    match Duration::try_from_secs_f64(value) {
        Ok(time) if value >= least => Ok(time),
        _ => Err(PyValueError::new_err(format!(
            "{name} must be from {least:?} to 1.8e19 seconds, but was {value:?}"
        ))),
    }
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

/// What watches the clock for an event loop.
struct Watch {
    /// The first can be read whenever a poll has fallen due, and the thread
    /// writes to the second. Both stay open once it ends, because a socket
    /// whose other end has closed can always be read, and the loop would spin.
    sockets: Arc<(Socket, Socket)>,
    thread: Option<JoinHandle<()>>,
}

/// When each source is next polled. It may be shared between threads.
///
/// A test steps it with times of its own. In real time, either any number of
/// threads call `next_poll`, or an event loop reads the socket from `watch`
/// and calls `take_due`. Both go by `time.perf_counter()`. It cannot be copied
/// or pickled.
#[pyclass(frozen, module = "aloy.polling._core")]
pub struct Schedule {
    clock: Clock,
    runner: Arc<Runner>,
    watch: Mutex<Option<Watch>>,
}

#[pymethods]
impl Schedule {
    #[new]
    fn new(py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            clock: clock(py)?,
            runner: Arc::new(Runner::new()?),
            watch: Mutex::new(None),
        })
    }

    /// Adds a source whose first poll is due at `first`, then one every
    /// `interval` seconds. Returns the number that names it here.
    fn add(&self, interval: f64, first: f64) -> PyResult<SourceId> {
        let every = seconds_from(1e-9, "interval", interval)?;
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

    /// When the next poll is due, or `None` if there is none to wait for, as
    /// once the schedule has stopped.
    fn next_due(&self) -> Option<f64> {
        self.runner.next_due().map(float)
    }

    /// Takes every poll due by `now`, earliest first, as `(source, due)`.
    /// The caller runs each fetch, then calls `finish`. A stopped schedule
    /// has none.
    fn take_due(&self, now: f64) -> PyResult<Vec<(SourceId, f64)>> {
        let now = seconds("now", now)?;
        if let Some(watch) = &*self.watch.lock().unwrap_or_else(PoisonError::into_inner) {
            // Before the polls are taken, so that a wake-up for a later poll
            // stays. Python's own read would let go of the interpreter.
            let _ = (&watch.sockets.0).read(&mut [0; 64]);
        }
        let polls = self.runner.take_due(now);
        Ok(polls
            .iter()
            .map(|poll| (poll.source, float(poll.due)))
            .collect())
    }

    /// Waits for the next poll and takes it, as `(source, due)`, or returns
    /// `None` once the schedule has stopped. A thread calls this in a loop
    /// and runs each fetch itself. `finished` is the source whose fetch the
    /// thread has just run, if any.
    ///
    /// The fetch is not called from here, because CPython before 3.14 ends a
    /// thread that is still running when the program exits by unwinding its
    /// stack, and that aborts the process if it meets a frame of Rust.
    #[pyo3(signature = (finished = None))]
    fn next_poll(&self, py: Python<'_>, finished: Option<SourceId>) -> Option<(SourceId, f64)> {
        // The interpreter is let go only if there is nothing to run now.
        let mut poll = self.runner.take(self.clock, false, finished);
        while poll.is_none() {
            if !py.detach(|| self.runner.wait(self.clock)) {
                return None;
            }
            poll = self.runner.take(self.clock, true, None);
        }
        poll.map(|poll| (poll.source, float(poll.due)))
    }

    /// Starts to watch the clock for an event loop, and returns the handle of
    /// a socket, which the caller closes. The socket can be read whenever a
    /// poll has fallen due. The loop then calls `take_due`.
    fn watch(&self) -> PyResult<u64> {
        let clock = self.clock;
        let mut watch = self.watch.lock().unwrap_or_else(PoisonError::into_inner);
        if watch.is_some() {
            return Err(PyRuntimeError::new_err(
                "an event loop has watched this schedule already, and only one can. \
                 Make a new Schedule for another loop",
            ));
        }
        let sockets = Arc::new(socket_pair()?);
        let socket = handle(&sockets.0)?;
        let (runner, pair) = (self.runner.clone(), sockets.clone());
        // It never takes the interpreter, so a busy one cannot delay it.
        let thread = thread::Builder::new()
            .name("aloy-polling".into())
            .spawn(move || {
                runner.watch(clock, || match (&pair.1).write(&[0]) {
                    Ok(_) => true,
                    // A full socket already holds a wake-up.
                    Err(error) => error.kind() == io::ErrorKind::WouldBlock,
                });
            })?;
        *watch = Some(Watch {
            sockets,
            thread: Some(thread),
        });
        Ok(socket)
    }

    /// Stops the schedule for good, so that no more polls fall due. A thread
    /// that waits in `next_poll` is released.
    fn stop(&self, py: Python<'_>) {
        self.runner.stop();
        let mut watch = self.watch.lock().unwrap_or_else(PoisonError::into_inner);
        let thread = watch.as_mut().and_then(|watch| watch.thread.take());
        drop(watch);
        if let Some(thread) = thread {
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
