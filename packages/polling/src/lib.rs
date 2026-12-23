//! Python bindings for `aloy-polling-core`, imported as `aloy.polling._core`.
//!
//! This crate only translates: it converts arguments, maps Rust errors to
//! Python exceptions and releases the interpreter around long calls.
//! Algorithms belong in the core crate.

use std::io::{Read, Write};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use aloy_polling_core::ticker;
use pyo3::prelude::*;

/// Turns a time by `time.perf_counter()` into the same moment by Rust's clock.
fn instant(py: Python<'_>, time: f64) -> PyResult<Instant> {
    let counter = py.import("time")?.getattr("perf_counter")?;
    // The interpreter runs nothing else between these two reads.
    let clock: f64 = counter.call0()?.extract()?;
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
    /// due at `start`, by `time.perf_counter()`, then once every `interval`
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

/// The socket that wakes an event loop. Windows has no Unix sockets.
#[cfg(unix)]
type Socket = std::os::unix::net::UnixStream;
#[cfg(windows)]
type Socket = std::net::TcpStream;

/// Makes two sockets, each of which reads what the other writes.
#[cfg(unix)]
fn socket_pair() -> std::io::Result<(Socket, Socket)> {
    Socket::pair()
}

#[cfg(windows)]
fn socket_pair() -> std::io::Result<(Socket, Socket)> {
    let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))?;
    let write = Socket::connect(listener.local_addr()?)?;
    let (read, peer) = listener.accept()?;
    if peer != write.local_addr()? {
        return Err(std::io::ErrorKind::ConnectionRefused.into());
    }
    write.set_nodelay(true)?;
    Ok((read, write))
}

/// A prototype scheduler for an event loop, raced by
/// `benches/tick_jitter.py`. Its thread never waits for the interpreter: it
/// queues each tick and writes to a socket that the loop reads.
#[pyclass(frozen, module = "aloy.polling._core")]
struct LoopTicker {
    running: Running,
    due: Arc<Mutex<Vec<(usize, f64)>>>,
    wakes: Socket,
}

#[pymethods]
impl LoopTicker {
    #[new]
    fn new(py: Python<'_>, sources: usize, start: f64, interval: f64) -> PyResult<Self> {
        let (wakes, wake) = socket_pair()?;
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

    /// Another handle to the socket the loop reads, which the caller closes.
    fn socket(&self) -> PyResult<u64> {
        let socket = self.wakes.try_clone()?;
        #[cfg(unix)]
        return Ok(std::os::fd::IntoRawFd::into_raw_fd(socket) as u64);
        #[cfg(windows)]
        return Ok(std::os::windows::io::IntoRawSocket::into_raw_socket(socket));
    }

    /// Takes every `(source, due)` that has fallen due since the last call.
    fn take(&self) -> Vec<(usize, f64)> {
        // First, so that a tick queued after this writes a wake-up that stays.
        // Python's own read would let go of the interpreter.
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
    module.add_class::<LoopTicker>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("__core_version__", aloy_polling_core::VERSION)?;
    Ok(())
}
