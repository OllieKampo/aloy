//! Lets a program exit while its daemon threads call this module.
//!
//! Before Python 3.14, a daemon thread that asks for the interpreter as the
//! program exits is ended on the spot, which unwinds its stack. When that
//! comes to Rust, the program aborts. PyO3 sees to the places where Rust asks
//! for the interpreter. But Python code asks for it too, and so may what is
//! called from here. So an exit waits for such calls to end, and no more begin.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, ThreadId};
use std::time::Duration;

use pyo3::prelude::*;

static EXITING: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicUsize = AtomicUsize::new(0);

/// The thread that the program exits on. It is never ended, so it can still
/// call: an exit handler may run an event loop.
static LAST: OnceLock<ThreadId> = OnceLock::new();

/// A call to Python code from Rust, for as long as this lives.
pub(crate) struct CallToPython(());

impl CallToPython {
    /// Says that a call begins, or returns `None` if the program is exiting
    /// and may end this thread.
    pub(crate) fn begin() -> Option<Self> {
        let call = Self(());
        CALLS.fetch_add(1, Ordering::SeqCst);
        // Dropping it takes the call back.
        let ends = EXITING.load(Ordering::SeqCst) && LAST.get() != Some(&thread::current().id());
        (!ends).then_some(call)
    }

    /// Says that a call begins. A thread that the program may end sleeps here
    /// for good instead, as Python 3.14 has such a thread do.
    pub(crate) fn begin_or_stop(py: Python<'_>) -> Self {
        Self::begin().unwrap_or_else(|| {
            py.detach(|| {
                loop {
                    thread::park();
                }
            })
        })
    }
}

impl Drop for CallToPython {
    fn drop(&mut self) {
        CALLS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Lets the calls that are under way end. Each takes some microseconds, or a
/// few milliseconds beside a busy thread.
#[pyfunction]
fn wait_for_calls(py: Python<'_>) {
    let _ = LAST.set(thread::current().id());
    EXITING.store(true, Ordering::SeqCst);
    for _ in 0..1000 {
        if CALLS.load(Ordering::SeqCst) == 0 {
            break;
        }
        py.detach(|| thread::sleep(Duration::from_millis(1)));
    }
}

/// Has Python wait for the calls when it exits, where it needs to. Handlers
/// that are registered later, as a program's own are, run before this one.
pub(crate) fn prepare(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    if py.version_info() < (3, 14) {
        let wait_for_calls = wrap_pyfunction!(wait_for_calls, module)?;
        py.import("atexit")?
            .call_method1("register", (wait_for_calls,))?;
    }
    Ok(())
}
