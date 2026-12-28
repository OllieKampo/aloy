//! The binding for `select`.

use aloy_concurrency_core::select::{self as core, Received, Source};
use aloy_concurrency_core::wait::WaitError;
use pyo3::exceptions::{PyTimeoutError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use pyo3::{Borrowed, IntoPyObjectExt};

use crate::cancel_token::CancelToken;
use crate::channel::{Channel, ChannelClosed};
use crate::tick::Ticks;
use crate::waiting::{Stop, describe, sleep, timeout_from};

/// Receive from whichever channel is ready first, waiting until one is.
///
/// Returns the source and what it gave, as ``(source, value)``. Use it where
/// one thread serves several queues, or has to notice a timer or a stop signal
/// while it waits for work. The sources are any number of channels, ticks and
/// tokens.
///
/// >>> from aloy.concurrency import CancelToken, Channel, select, tick
/// >>> commands: Channel[str] = Channel()
/// >>> heartbeat = tick(60.0)
/// >>> stop = CancelToken()
/// >>> commands.send("start")
/// >>> source, value = select(commands, heartbeat, stop)
/// >>> source is commands, value
/// (True, 'start')
/// >>> stop.cancel()
/// >>> source, value = select(commands, heartbeat, stop)
/// >>> source is stop, value
/// (True, None)
///
/// - A token that is set always comes first, before any value. Its value is
///   None. That of a tick is the time it was due, by ``time.monotonic()``.
/// - Among the channels that are ready, it takes from the one it has gone
///   longest without choosing. So a quiet channel is never starved by a busy
///   one, and is served within as many calls as there are channels.
/// - A channel that is closed and empty is skipped. Once every channel is,
///   select raises ChannelClosed, a RuntimeError, whatever ticks and tokens
///   there are. With no channel but ticks it goes on, so
///   ``select(heartbeat, stop)`` is a loop on a timer that stops at once.
///
/// timeout is in seconds, and applies to this one call. It raises TimeoutError
/// once that has passed. To limit many calls together, pass a
/// ``CancelToken(timeout=...)`` as one of the sources. A call that times out,
/// or that Ctrl-C ends, has taken nothing, so no value is lost.
///
/// Calling it with no source, or with anything else, raises TypeError. Unpack
/// a list of channels, as in ``select(*channels)``.
///
/// Any number of threads can select on the same channels, on free-threaded
/// builds too, and each value goes to one of them. It blocks its thread, so do
/// not call it from an asyncio task.
///
/// Cost: O(n) for n sources.
#[pyfunction]
#[pyo3(signature = (*sources, timeout = None))]
pub fn select<'py>(
    py: Python<'py>,
    sources: &Bound<'py, PyTuple>,
    timeout: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let timeout = timeout_from(timeout)?;
    let found: Vec<_> = sources
        .iter_borrowed()
        .map(source_from)
        .collect::<PyResult<_>>()?;
    if found.is_empty() {
        return Err(PyTypeError::new_err(
            "select() needs at least one channel, tick or token to wait on, as in \
             select(jobs, stop)",
        ));
    }
    let (index, received) =
        core::select_with(&found, sleep(py, timeout)).map_err(|error| match error {
            WaitError::GaveUp(Stop::Raised(error)) => error,
            WaitError::GaveUp(Stop::TimedOut) => PyTimeoutError::new_err(format!(
                "nothing was ready within timeout={} seconds; catch TimeoutError, or give a \
                 longer timeout",
                timeout.unwrap_or_default().as_secs_f64()
            )),
            WaitError::Closed => ChannelClosed::new_err(
                "every channel given to select() is closed and empty, so no value will come; \
                 catch ChannelClosed to end the loop",
            ),
        })?;
    let source = sources.get_item(index)?;
    let value = match received {
        Received::Value(value) => value.into_bound(py),
        Received::Tick(tick) => source
            .cast::<Ticks>()?
            .get()
            .time(py, tick)?
            .into_bound_py_any(py)?,
        Received::Set => py.None().into_bound(py),
    };
    Ok((source, value))
}

fn source_from<'a>(object: Borrowed<'a, '_, PyAny>) -> PyResult<Source<'a, Py<PyAny>>> {
    // A tick is a channel too, so it is looked for first.
    if let Ok(ticks) = object.cast::<Ticks>() {
        Ok(Source::Ticks(&ticks.get().core))
    } else if let Ok(channel) = object.cast::<Channel>() {
        Ok(Source::Channel(&channel.get().core))
    } else if let Ok(token) = object.cast::<CancelToken>() {
        Ok(Source::Token(&token.get().core))
    } else {
        let fix = if object.is_instance_of::<PyList>() || object.is_instance_of::<PyTuple>() {
            "unpack them, as in select(*channels)"
        } else {
            "have whatever produces the values send them to a Channel"
        };
        Err(PyTypeError::new_err(format!(
            "select() waits on channels, ticks and tokens, but got {}; {fix}",
            describe(&object)
        )))
    }
}
