//! Python bindings for `aloy-polling-core`, imported as `aloy.polling._core`.
//!
//! This crate only translates: it converts arguments, maps Rust errors to
//! Python exceptions and releases the interpreter around long calls.
//! Algorithms belong in the core crate.

use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use aloy_polling_core::ticker;
use pyo3::prelude::*;

/// Turns a time by `time.monotonic()` into the same moment by Rust's clock.
fn instant(py: Python<'_>, time: f64) -> PyResult<Instant> {
    let monotonic = py.import("time")?.getattr("monotonic")?;
    // The interpreter runs nothing else between these two reads.
    let clock: f64 = monotonic.call0()?.extract()?;
    Ok(Instant::now() + Duration::from_secs_f64((time - clock).max(0.0)))
}

/// A ticker and the threads that run it.
struct Running {
    ticker: Arc<ticker::Ticker>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl Running {
    fn stop(&self) {
        self.ticker.stop();
        let mut threads = self.threads.lock().unwrap_or_else(PoisonError::into_inner);
        for thread in threads.drain(..) {
            // A thread that panicked has said so already.
            let _ = thread.join();
        }
    }
}

/// A prototype scheduler, raced by `benches/tick_jitter.py`.
#[pyclass(frozen, module = "aloy.polling._core")]
struct Ticker(Running);

#[pymethods]
impl Ticker {
    /// Calls `on_tick(source, due)` from `threads` threads. Each source is
    /// due at `start`, by `time.monotonic()`, then once every `interval`
    /// seconds.
    #[new]
    fn new(
        py: Python<'_>,
        on_tick: Py<PyAny>,
        sources: usize,
        start: f64,
        interval: f64,
        threads: usize,
    ) -> PyResult<Self> {
        let first = instant(py, start)?;
        let every = Duration::from_secs_f64(interval);
        let ticker = Arc::new(ticker::Ticker::new(sources, first, every));
        let on_tick = Arc::new(on_tick);
        let work = |ticker: Arc<ticker::Ticker>, on_tick: Arc<Py<PyAny>>| {
            move || {
                let tick = |source: usize, count: u32| {
                    let due = start + f64::from(count) * interval;
                    Python::attach(|py| {
                        if let Err(error) = on_tick.call1(py, (source, due)) {
                            error.write_unraisable(py, None);
                        }
                    });
                };
                // Attached once for the thread's life, so that a tick only
                // takes the interpreter and does not make a thread state.
                Python::attach(|py| py.detach(|| ticker.work(tick)));
            }
        };
        let threads = (0..threads)
            .map(|_| thread::spawn(work(ticker.clone(), on_tick.clone())))
            .collect();
        Ok(Self(Running {
            ticker,
            threads: Mutex::new(threads),
        }))
    }

    /// Stops the ticks and waits for those that are running.
    fn stop(&self, py: Python<'_>) {
        // The threads need the interpreter to finish.
        py.detach(|| self.0.stop());
    }
}

/// A prototype scheduler for an event loop, raced by
/// `benches/tick_jitter.py`. Its thread never waits for the interpreter: it
/// queues each tick and writes to a socket that the loop watches.
#[cfg(unix)]
#[pyclass(frozen, module = "aloy.polling._core")]
struct LoopTicker {
    running: Running,
    due: Arc<Mutex<Vec<(usize, f64)>>>,
    wakes: std::os::unix::net::UnixStream,
}

#[cfg(unix)]
#[pymethods]
impl LoopTicker {
    #[new]
    fn new(py: Python<'_>, sources: usize, start: f64, interval: f64) -> PyResult<Self> {
        use std::io::Write;

        let (wakes, wake) = std::os::unix::net::UnixStream::pair()?;
        wakes.set_nonblocking(true)?;
        wake.set_nonblocking(true)?;
        let first = instant(py, start)?;
        let every = Duration::from_secs_f64(interval);
        let ticker = Arc::new(ticker::Ticker::new(sources, first, every));
        let due = Arc::new(Mutex::new(Vec::new()));
        let (watched, queue) = (ticker.clone(), due.clone());
        let thread = thread::spawn(move || {
            watched.work(|source, count| {
                let mut queue = queue.lock().unwrap_or_else(PoisonError::into_inner);
                queue.push((source, start + f64::from(count) * interval));
                if queue.len() == 1 {
                    // A full socket already holds a wake-up.
                    let _ = (&wake).write(&[0]);
                }
            });
        });
        let running = Running {
            ticker,
            threads: Mutex::new(vec![thread]),
        };
        Ok(Self {
            running,
            due,
            wakes,
        })
    }

    /// The socket the loop watches.
    fn fileno(&self) -> i32 {
        std::os::fd::AsRawFd::as_raw_fd(&self.wakes)
    }

    /// Takes every `(source, due)` that has fallen due since the last call.
    fn take(&self) -> Vec<(usize, f64)> {
        use std::io::Read;

        let _ = (&self.wakes).read(&mut [0; 64]);
        std::mem::take(&mut *self.due.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Stops the ticks.
    fn stop(&self) {
        self.running.stop();
    }
}

/// The private extension module behind `aloy.polling`.
#[pymodule(name = "_core")]
fn core_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Ticker>()?;
    #[cfg(unix)]
    module.add_class::<LoopTicker>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("__core_version__", aloy_polling_core::VERSION)?;
    Ok(())
}
