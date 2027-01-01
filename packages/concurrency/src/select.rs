//! The binding for `select`.

use std::sync::Arc;
use std::time::Duration;

use aloy_concurrency_core::channel::ReceiveError;
use aloy_concurrency_core::select::{self as core, Received, Source};
use aloy_concurrency_core::wait::{Place, WaitError, Waiter, Wake};
use pyo3::exceptions::{PyTimeoutError, PyTypeError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use pyo3::{Borrowed, IntoPyObjectExt, PyTraverseError};

use crate::cancel_token::CancelToken;
use crate::channel::{Channel, ChannelClosed};
use crate::task::{Call, Look, begin, raised};
use crate::tick::Ticks;
use crate::waiting::{Caller, Stop, describe, sleep, timeout_from};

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
/// - Among the channels that are ready, ticks included, it takes from the one
///   it has gone longest without choosing. So a quiet channel is never starved by
///   a busy one, and is served within as many calls as there are channels.
/// - A channel that is closed and empty is skipped. Once every channel is,
///   select raises ChannelClosed, a RuntimeError, and waits for no tick and no
///   token. Only a token that is set by then still comes first. With no channel
///   but ticks it goes on, so ``select(heartbeat, stop)`` is a loop on a timer
///   that stops at once.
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
/// builds too, and each value goes to one of them. In an asyncio task await
/// ``select_async``, which can share the same channels. ``select`` would block
/// the event loop, so it raises RuntimeError there, unless timeout is 0.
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
    let found = sources_from("select", sources)?;
    let sleep = sleep(py, Caller::Call("select"), timeout, true)?;
    match core::select_with(&found, sleep) {
        Ok((index, received)) => result(sources, index, received),
        Err(error) => {
            raised()?;
            Err(match error {
                WaitError::GaveUp(Stop::Raised(error)) => error,
                WaitError::GaveUp(Stop::TimedOut) => nothing_ready(timeout.unwrap_or_default()),
                WaitError::Closed => all_ended("select"),
            })
        }
    }
}

/// `select` for asyncio. Returns the source and what it gave, or a `Pending` to
/// await if it has to wait.
#[pyfunction]
#[pyo3(signature = (sources, timeout))]
pub fn begin_select(
    sources: &Bound<'_, PyTuple>,
    timeout: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let timeout = timeout_from(timeout)?;
    sources_from(ASYNC, sources)?;
    let call = Selecting {
        sources: sources.clone().unbind(),
        places: Vec::new(),
    };
    begin(sources.py(), ASYNC, call, timeout)
}

/// What `select` is called in asyncio.
const ASYNC: &str = "select_async";

/// A task that waits on several sources.
struct Selecting {
    sources: Py<PyTuple>,
    /// One for each source, made when it first has to wait.
    places: Vec<Place>,
}

impl Call for Selecting {
    fn look(
        &mut self,
        py: Python<'_>,
        waker: Option<&dyn Fn() -> Arc<dyn Wake>>,
    ) -> PyResult<Look> {
        let sources = self.sources.bind(py);
        let found = sources_from(ASYNC, sources)?;
        if waker.is_some() && self.places.is_empty() {
            self.places = core::places(found.len());
        }
        let place = self.places.as_mut_slice();
        let waiter = waker.map(|waker| Waiter { place, waker });
        match core::select_or_wait(&found, waiter) {
            Ok((index, received)) => {
                let result = result(sources, index, received)?;
                result.into_py_any(py).map(Look::Found)
            }
            Err(ReceiveError::Empty) => Ok(Look::Nothing(core::due(&found))),
            Err(ReceiveError::Closed) => {
                raised()?;
                Err(all_ended(ASYNC))
            }
        }
    }

    fn leave(&mut self, py: Python<'_>) {
        // They were read when the call began, so they can be read again.
        if let Ok(found) = sources_from(ASYNC, self.sources.bind(py)) {
            core::leave(&found, &mut self.places);
        }
    }

    fn time_out(&self, _py: Python<'_>, timeout: Duration) -> PyResult<Py<PyAny>> {
        Err(nothing_ready(timeout))
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.sources)
    }
}

fn nothing_ready(timeout: Duration) -> PyErr {
    PyTimeoutError::new_err(format!(
        "nothing was ready within timeout={} seconds; catch TimeoutError, or give a longer \
         timeout",
        timeout.as_secs_f64()
    ))
}

fn all_ended(name: &str) -> PyErr {
    ChannelClosed::new_err(format!(
        "every channel given to {name}() is closed and empty, so no value will come; catch \
         ChannelClosed to end the loop"
    ))
}

/// Makes the pair that `select` returns. If a signal's handler has raised while
/// another waiter was woken, it fails with that.
fn result<'py>(
    sources: &Bound<'py, PyTuple>,
    index: usize,
    received: Received<Py<PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let py = sources.py();
    let source = sources.get_item(index)?;
    let value = match received {
        Received::Value(value) => {
            let [value] = source.cast::<Channel>()?.get().keep([value])?;
            value.into_bound(py)
        }
        Received::Tick(tick) => {
            raised()?;
            let time = source.cast::<Ticks>()?.get().time(py, tick)?;
            time.into_bound_py_any(py)?
        }
        Received::Set => {
            raised()?;
            py.None().into_bound(py)
        }
    };
    Ok((source, value))
}

fn sources_from<'a>(
    name: &str,
    sources: &'a Bound<'_, PyTuple>,
) -> PyResult<Vec<Source<'a, Py<PyAny>>>> {
    if sources.is_empty() {
        return Err(PyTypeError::new_err(format!(
            "{name}() needs at least one channel, tick or token to wait on, as in \
             {name}(jobs, stop)"
        )));
    }
    sources
        .iter_borrowed()
        .map(|source| source_from(name, source))
        .collect()
}

fn source_from<'a>(name: &str, object: Borrowed<'a, '_, PyAny>) -> PyResult<Source<'a, Py<PyAny>>> {
    // A tick is a channel too, so it is looked for first.
    if let Ok(ticks) = object.cast::<Ticks>() {
        Ok(Source::Ticks(&ticks.get().core))
    } else if let Ok(channel) = object.cast::<Channel>() {
        Ok(Source::Channel(&channel.get().core))
    } else if let Ok(token) = object.cast::<CancelToken>() {
        Ok(Source::Token(&token.get().core))
    } else {
        let fix = if object.is_instance_of::<PyList>() || object.is_instance_of::<PyTuple>() {
            format!("unpack them, as in {name}(*channels)")
        } else {
            String::from("have whatever produces the values send them to a Channel")
        };
        Err(PyTypeError::new_err(format!(
            "{name}() waits on channels, ticks and tokens, but got {}; {fix}",
            describe(&object)
        )))
    }
}
