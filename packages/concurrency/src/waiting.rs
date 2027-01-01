//! What every call that waits shares: its `timeout`, and its sleep.

use std::time::{Duration, Instant};

use aloy_concurrency_core::wait::Rest;
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;

/// The longest `timeout` or `interval`, some 31 years, as in `aloy-polling`. A
/// longer one is more likely to be a mistake, such as nanoseconds, than a wait.
pub(crate) const LONGEST: f64 = 1e9;

/// Quotes a value in an error message, with its type.
pub(crate) fn describe(object: &Bound<'_, PyAny>) -> String {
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

/// Reads a number of seconds. The caller checks its range.
pub(crate) fn seconds_from(name: &str, object: &Bound<'_, PyAny>, fix: &str) -> PyResult<f64> {
    match object.extract::<f64>() {
        Ok(seconds) => Ok(seconds),
        // An int too large for a float is out of range whatever its sign.
        Err(error) if error.is_instance_of::<PyOverflowError>(object.py()) => Ok(f64::INFINITY),
        Err(_) => {
            let fix = if object.hasattr("total_seconds")? {
                "pass its total_seconds()"
            } else {
                fix
            };
            Err(PyTypeError::new_err(format!(
                "{name} must be a number of seconds, such as 2.5, but got {}; {fix}",
                describe(object)
            )))
        }
    }
}

/// Reads a `timeout` in seconds.
pub(crate) fn timeout_from(object: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Duration>> {
    let Some(object) = object else {
        return Ok(None);
    };
    let seconds = seconds_from("timeout", object, "leave it out to wait without a limit")?;
    if !(0.0..=LONGEST).contains(&seconds) {
        return Err(PyValueError::new_err(format!(
            "timeout must be from 0 to 1e9 seconds, but got {}; clamp a computed one with \
             max(timeout, 0), or leave it out to wait without a limit",
            describe(object)
        )));
    }
    Ok(Some(Duration::from_secs_f64(seconds)))
}

/// Why a wait ended with nothing.
pub(crate) enum Stop {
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

/// How a program made a call that can block, for the error that says what to
/// use on an event loop.
#[derive(Clone, Copy)]
pub(crate) enum Caller {
    /// By this name.
    Call(&'static str),
    /// By a turn of a `for` loop over a channel.
    For,
    /// By `with` and a lock's method of this name.
    With(&'static str),
}

/// Readies a call to wait on this thread. Returns what the core sleeps with,
/// which lets go of the interpreter. A call that can never wait has a timeout
/// of zero.
///
/// It fails if an event loop runs on this thread, since none of its tasks could
/// go on, also if the call would not have to wait this time. Else the mistake
/// would pass a test, and show only once the program is busy.
///
/// `ready` says whether the call is sure to end at once. If not, the event loop
/// is asked for only after the first short rest. With the GIL, another thread
/// may be about to answer the last call, and has to wait for this one to let go
/// of the interpreter. A call into Python before that costs it a sleep.
pub(crate) fn sleep<'py>(
    py: Python<'py>,
    caller: Caller,
    timeout: Option<Duration>,
    ready: bool,
) -> PyResult<impl FnMut(Rest<'_>) -> Result<(), Stop> + use<'py>> {
    // Letting go of the interpreter, even to look again, can mean a wait of
    // several ms to have it back.
    let never_waits = timeout.is_some_and(|timeout| timeout.is_zero());
    if ready && !never_waits {
        may_block(py, caller)?;
    }
    let mut asked = ready;
    let mut until = None;
    Ok(move |rest: Rest<'_>| {
        if never_waits {
            return Err(Stop::TimedOut);
        }
        // A thread that is woken often, and each time finds the value taken,
        // never sleeps for long enough to be called on to look for these.
        py.check_signals().map_err(Stop::Raised)?;
        if until.is_none() {
            until = timeout.map(|timeout| Instant::now() + timeout);
        }
        if !py.detach(|| rest.rest(until, run_signal_handlers))? {
            return Err(Stop::TimedOut);
        }
        if !asked {
            may_block(py, caller).map_err(Stop::Raised)?;
            asked = true;
        }
        Ok(())
    })
}

/// Fails if an event loop runs on this thread.
fn may_block(py: Python<'_>, caller: Caller) -> PyResult<()> {
    if running_loop(py)?.is_none() {
        return Ok(());
    }
    let blocks = "can block this thread, and with it the asyncio event loop that runs here";
    let too = "which a cell of a notebook can do too";
    let or = "or pass timeout=0, which never waits";
    Err(PyRuntimeError::new_err(match caller {
        Caller::Call(name) => {
            format!("{name}() {blocks}; await {name}_async() instead, {too}, {or}")
        }
        Caller::With(name) => format!(
            "`with lock.{name}()` {blocks}; use `async with lock.{name}_async()` instead, {too}, \
             {or}"
        ),
        Caller::For => format!(
            "a loop over a channel {blocks}; use `async for` instead, {too}, or \
             receive_many(100, timeout=0), which never waits"
        ),
    }))
}

/// The event loop that runs on this thread, if one does.
pub(crate) fn running_loop(py: Python<'_>) -> PyResult<Option<Bound<'_, PyAny>>> {
    static ASK: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    static MODULES: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
    let ask = match ASK.get(py) {
        Some(ask) => ask,
        None => {
            let modules = MODULES.get_or_try_init(py, || {
                let modules = py.import("sys")?.getattr("modules")?;
                Ok::<_, PyErr>(modules.cast_into::<PyDict>()?.unbind())
            })?;
            // It takes long to import, and until somebody has, no loop runs.
            let name = intern!(py, "asyncio.events");
            if !modules.bind(py).contains(name)? {
                return Ok(None);
            }
            // Another thread may be importing it, which this waits for.
            let module = py.import(name)?;
            ASK.get_or_try_init(py, || {
                Ok::<_, PyErr>(module.getattr("_get_running_loop")?.unbind())
            })?
        }
    };
    let running = ask.bind(py).call0()?;
    Ok((!running.is_none()).then_some(running))
}
