//! How an asyncio task waits.
//!
//! A task sleeps on a `Pending`, which has what asyncio asks of a future. An
//! `asyncio.Future` would do, but takes two turns of the event loop to wake a
//! task from another thread: one to set its result, and one to run the task.
//! With the GIL each turn can wait 5 ms for a busy thread. A `Pending` runs
//! the task on the first.

use std::any::Any;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use aloy_concurrency_core::streak::Streak;
use aloy_concurrency_core::wait::Wake;
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyBaseException, PyRuntimeError, PyStopIteration};
use pyo3::gc::PyVisit;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;

use crate::exit::CallToPython;
use crate::waiting::running_loop;

/// What wakes a task that stands in line. It alone keeps the task alive, if
/// nobody else does, so the owner of the line shows it to the garbage
/// collector.
struct Bell(Py<Pending>);

impl Wake for Bell {
    fn wake(&self) -> bool {
        Python::try_attach(|py| Pending::wake(self.0.bind(py))).unwrap_or(false)
    }
}

/// Shows the garbage collector the tasks that stand in a line. `for_each`
/// calls what it is given with each waiter there.
pub(crate) fn visit_tasks(
    visit: &PyVisit<'_>,
    for_each: impl FnOnce(&mut dyn FnMut(&dyn Wake)),
) -> Result<(), PyTraverseError> {
    let mut result = Ok(());
    for_each(&mut |waiter| {
        let waiter: &dyn Any = waiter;
        if let (Ok(()), Some(bell)) = (&result, waiter.downcast_ref::<Bell>()) {
            result = visit.call(&bell.0);
        }
    });
    result
}

thread_local! {
    static RAISED: RefCell<Option<PyErr>> = const { RefCell::new(None) };
}

/// How many threads have something in `RAISED`. Every call asks whether it has,
/// so to find that nobody does is to cost next to nothing.
static THREADS_RAISED: AtomicUsize = AtomicUsize::new(0);

/// Keeps an error for [`raised`] to find, unless there is one already.
fn keep_raised(error: PyErr) {
    RAISED.with(|raised| {
        let mut raised = raised.borrow_mut();
        if raised.is_none() {
            *raised = Some(error);
            THREADS_RAISED.fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// Fails if a signal's handler has raised while this thread woke a task, as it
/// does for Ctrl-C. Waking a task runs asyncio's own Python code, and Python
/// can run a handler anywhere in that. The task is woken all the same.
///
/// So this follows each call that can wake a task.
#[inline]
pub(crate) fn raised() -> PyResult<()> {
    if THREADS_RAISED.load(Ordering::Relaxed) == 0 {
        return Ok(());
    }
    take_raised().map_or(Ok(()), Err)
}

#[cold]
fn take_raised() -> Option<PyErr> {
    let error = RAISED.take();
    if error.is_some() {
        THREADS_RAISED.fetch_sub(1, Ordering::Relaxed);
    }
    error
}

thread_local! {
    static STREAK: RefCell<Streak> = const { RefCell::new(Streak::new()) };
}

/// Whether a task should give way. A thread can send faster than a task
/// receives, and a task that never has to wait never lets another run.
fn should_give_way() -> bool {
    STREAK.with_borrow_mut(|streak| streak.go_on(Instant::now))
}

/// What one look for what a task wants has found.
pub(crate) enum Look {
    Found(Py<PyAny>),
    /// The task stands in line, if it was given a waker. It is to look again at
    /// the given time, even if nobody wakes it.
    Nothing(Option<Instant>),
}

/// A call that a task waits in.
pub(crate) trait Call: Send {
    /// Looks once, and stands in line if there is nothing. With an error it
    /// has left the line.
    fn look(&mut self, py: Python<'_>, waker: Option<&dyn Fn() -> Arc<dyn Wake>>)
    -> PyResult<Look>;

    /// Leaves the line, having given up.
    fn leave(&mut self, py: Python<'_>);

    /// What the call returns, or raises, once its timeout has passed.
    fn time_out(&self, py: Python<'_>, timeout: Duration) -> PyResult<Py<PyAny>>;

    /// Shows the garbage collector all that the call refers to.
    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError>;
}

/// Makes a call from a task. Returns its result, or a `Pending` to await if
/// it has to wait. `name` is that of the public call.
///
/// Most calls have no need to wait. For those, a `Pending` would take longer
/// than all the rest.
pub(crate) fn begin(
    py: Python<'_>,
    name: &'static str,
    mut call: impl Call + 'static,
    timeout: Option<Duration>,
) -> PyResult<Py<PyAny>> {
    // Asked each time, so that a mistake shows at once, and not only when a
    // call has to wait.
    let Some(event_loop) = running_loop(py)? else {
        return Err(PyRuntimeError::new_err(format!(
            "{name}() needs a running asyncio event loop, and this thread has none; await \
             it in an asyncio task, or call {}() on a plain thread",
            name.trim_end_matches("_async")
        )));
    };
    let gives_way = match timeout {
        Some(timeout) if timeout.is_zero() => {
            return match call.look(py, None)? {
                Look::Found(result) => Ok(result),
                Look::Nothing(_) => call.time_out(py, timeout),
            };
        }
        _ => should_give_way(),
    };
    if !gives_way && let Look::Found(result) = call.look(py, None)? {
        return Ok(result);
    }
    STREAK.replace(Streak::new());
    let pending = Pending {
        name,
        timeout: timeout.map(|timeout| (timeout, Instant::now() + timeout)),
        blocking: AtomicBool::new(false),
        state: Mutex::new(State {
            event_loop: Some(event_loop.unbind()),
            call: Some(Box::new(call)),
            gives_way,
            asleep: None,
            woken: false,
            cancelled: None,
            due: None,
            timer: None,
            failed: None,
        }),
    };
    Ok(Py::new(py, pending)?.into_any())
}

/// How to run a task again, as it told the future it sleeps on.
struct Asleep {
    callback: Py<PyAny>,
    context: Option<Py<PyAny>>,
}

/// No Python code runs while this is locked, since that can start the garbage
/// collector, which locks it too. So whatever is dropped or called is taken
/// out first.
struct State {
    /// Gone only once the garbage collector has cleared it.
    event_loop: Option<Py<PyAny>>,
    /// Gone while the call looks, and once it is over.
    call: Option<Box<dyn Call>>,
    /// The task lets others run before it looks.
    gives_way: bool,
    /// There from when the task falls asleep until it runs again.
    asleep: Option<Asleep>,
    /// Whether it has been woken since it last looked.
    woken: bool,
    /// The message of `Task.cancel()`, if it was called.
    cancelled: Option<Option<Py<PyAny>>>,
    /// When the task is to look again if nobody wakes it.
    due: Option<Instant>,
    /// The event loop's own timer for that.
    timer: Option<Py<PyAny>>,
    /// What went wrong as the task fell asleep, for the task to raise.
    failed: Option<Py<PyBaseException>>,
}

/// A wait of an asyncio task, for the task to await.
///
/// It is also the future that the task sleeps on, each time that it finds
/// nothing. `asyncio.isfuture` has the rule for what counts as one. Only an
/// event loop's own thread uses it, save to wake it.
#[pyclass(frozen, module = "aloy.concurrency._core")]
pub struct Pending {
    name: &'static str,
    /// The timeout, and when it has passed.
    timeout: Option<(Duration, Instant)>,
    /// Tells a task that this was yielded by an `await`.
    blocking: AtomicBool,
    state: Mutex<State>,
}

impl Pending {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wakes the task, from any thread. Returns whether it is sure to run, so
    /// that another waiter is woken if not.
    fn wake(slf: &Bound<'_, Self>) -> bool {
        let mut state = slf.get().lock();
        if state.woken || state.cancelled.is_some() {
            return false;
        }
        state.woken = true;
        let asleep = state.asleep.is_some();
        drop(state);
        // If it has only just looked, it will see this as it falls asleep.
        !asleep || Self::run_soon(slf)
    }

    /// Has the event loop run the task. Returns whether the loop is running.
    fn run_soon(slf: &Bound<'_, Self>) -> bool {
        let Some(_call) = CallToPython::begin() else {
            return false;
        };
        // A signal's handler can raise halfway through. Then it tries again,
        // since only the first of its calls has an effect.
        for _ in 0..3 {
            match Self::try_run_soon(slf) {
                Ok(running) => return running,
                Err(error) => keep_raised(error),
            }
        }
        false
    }

    fn try_run_soon(slf: &Bound<'_, Self>) -> PyResult<bool> {
        let py = slf.py();
        let (event_loop, context) = {
            let state = slf.get().lock();
            let Some(event_loop) = &state.event_loop else {
                return Ok(false);
            };
            let context = state.asleep.as_ref().and_then(|asleep| {
                let context = asleep.context.as_ref()?;
                Some(context.clone_ref(py))
            });
            (event_loop.clone_ref(py), context)
        };
        let event_loop = event_loop.bind(py);
        let here = running_loop(py)?.is_some_and(|running| running.is(event_loop));
        // A signal's handler runs on this thread too, while the loop sleeps,
        // and `call_soon` would not end that. No task runs then.
        let name = if here && current_task(event_loop)?.is_some() {
            intern!(py, "call_soon")
        } else {
            intern!(py, "call_soon_threadsafe")
        };
        let arguments = (run_task(py)?, slf);
        let scheduled = event_loop.call_method(name, arguments, in_context(py, context)?.as_ref());
        if let Err(error) = scheduled {
            let closed = event_loop.call_method0(intern!(py, "is_closed"))?;
            return if closed.is_truthy()? {
                Ok(false)
            } else {
                Err(error)
            };
        }
        // One that has stopped may run again or not, so it is told, and so is
        // the next waiter.
        Ok(here
            || event_loop
                .call_method0(intern!(py, "is_running"))?
                .is_truthy()?)
    }

    /// Ends the wait with nothing.
    ///
    /// It keeps what runs the task. That may be all that keeps a task which is
    /// thrown away, and to end one here, in the middle of its own coroutine, is
    /// an error.
    fn give_up(&self, py: Python<'_>) -> PyResult<()> {
        let call = self.lock().call.take();
        if let Some(mut call) = call {
            call.leave(py);
        }
        self.stop_timer(py)?;
        let failed = self.lock().failed.take();
        failed.map_or_else(raised, |error| {
            Err(PyErr::from_value(error.into_bound(py).into_any()))
        })
    }

    /// Has the event loop run the task when it is to look again.
    fn start_timer(slf: &Bound<'_, Self>, due: Instant) -> PyResult<()> {
        let py = slf.py();
        let Some(_call) = CallToPython::begin() else {
            return Ok(());
        };
        let state = slf.get().lock();
        let event_loop = state.event_loop.as_ref().map(|found| found.clone_ref(py));
        let context = state.asleep.as_ref().and_then(|asleep| {
            let context = asleep.context.as_ref()?;
            Some(context.clone_ref(py))
        });
        drop(state);
        if let Some(event_loop) = event_loop {
            let timer = event_loop.call_method(
                py,
                intern!(py, "call_later"),
                (delay(py, due)?, run_task(py)?, slf),
                in_context(py, context)?.as_ref(),
            )?;
            slf.get().lock().timer = Some(timer);
        }
        Ok(())
    }

    /// Has the task raise what a signal's handler has raised as it fell asleep.
    /// asyncio would only log it, and forget about the task.
    fn fail(slf: &Bound<'_, Self>, error: PyErr) {
        let error = error.into_value(slf.py());
        let mut state = slf.get().lock();
        state.failed = Some(error);
        let woken = std::mem::replace(&mut state.woken, true);
        drop(state);
        if !woken {
            Self::run_soon(slf);
        }
    }

    fn stop_timer(&self, py: Python<'_>) -> PyResult<()> {
        let timer = self.lock().timer.take();
        if let (Some(timer), Some(_call)) = (timer, CallToPython::begin()) {
            timer.bind(py).call_method0(intern!(py, "cancel"))?;
        }
        Ok(())
    }
}

/// The task that an event loop is in the middle of, if there is one. The loop
/// runs on this thread.
pub(crate) fn current_task<'py>(
    event_loop: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    static CURRENT: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let current = CURRENT.import(event_loop.py(), "asyncio.tasks", "current_task")?;
    let task = current.call1((event_loop,))?;
    Ok((!task.is_none()).then_some(task))
}

/// The function that an event loop calls to run a task.
fn run_task(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static RUN: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    RUN.import(py, "aloy.concurrency._task", "run")
}

/// The keyword arguments that make an event loop call something in a context.
fn in_context(py: Python<'_>, context: Option<Py<PyAny>>) -> PyResult<Option<Bound<'_, PyDict>>> {
    let Some(context) = context else {
        return Ok(None);
    };
    let arguments = PyDict::new(py);
    arguments.set_item(intern!(py, "context"), context)?;
    Ok(Some(arguments))
}

/// How long to set an event loop's timer for. A loop ends one early, by as
/// much as a step of its clock, which on Windows can be 16 ms. A timer for less
/// than a step would end at once, and the next again.
fn delay(py: Python<'_>, due: Instant) -> PyResult<f64> {
    static STEP: PyOnceLock<f64> = PyOnceLock::new();
    let step = STEP.get_or_try_init(py, || {
        let clock = py
            .import("time")?
            .call_method1("get_clock_info", ("monotonic",))?;
        clock.getattr("resolution")?.extract::<f64>()
    })?;
    let left = due.saturating_duration_since(Instant::now());
    Ok(left.as_secs_f64().max(*step))
}

#[pymethods]
impl Pending {
    fn __await__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Looks once. Yields itself for the task to sleep on, or ends with what
    /// it found.
    fn __next__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let mut state = this.lock();
        if state.gives_way {
            state.gives_way = false;
            // A task that is given None runs again on the next turn.
            return Ok(py.None());
        }
        if state.failed.is_some() {
            drop(state);
            this.give_up(py)?;
            state = this.lock();
        }
        // Before it looks, so that no later wake-up is missed.
        state.woken = false;
        let call = state.call.take();
        drop(state);
        let Some(mut call) = call else {
            return Err(PyRuntimeError::new_err(format!(
                "{}() has been awaited already",
                this.name
            )));
        };
        if let Err(error) = this.stop_timer(py) {
            // It may have been woken, and passes that on.
            call.leave(py);
            return Err(error);
        }
        let waker = || -> Arc<dyn Wake> { Arc::new(Bell(slf.clone().unbind())) };
        let due = match call.look(py, Some(&waker))? {
            Look::Found(result) => return Err(PyStopIteration::new_err((result,))),
            Look::Nothing(due) => due,
        };
        if let Some((timeout, until)) = this.timeout
            && until <= Instant::now()
        {
            call.leave(py);
            raised()?;
            let result = call.time_out(py, timeout)?;
            return Err(PyStopIteration::new_err((result,)));
        }
        let mut state = this.lock();
        state.call = Some(call);
        state.due = due
            .into_iter()
            .chain(this.timeout.map(|(_, until)| until))
            .min();
        drop(state);
        this.blocking.store(true, Ordering::Relaxed);
        Ok(slf.clone().into_any().unbind())
    }

    /// Ends the wait with an error, such as that of a cancelled task.
    #[pyo3(signature = (kind, value = None, traceback = None))]
    fn throw(
        &self,
        kind: Bound<'_, PyAny>,
        value: Option<Bound<'_, PyAny>>,
        traceback: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let _ = traceback;
        self.give_up(kind.py())?;
        Err(PyErr::from_value(value.unwrap_or(kind)))
    }

    /// Ends the wait of a task that is thrown away.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.give_up(py)
    }

    // What a task asks of the future it sleeps on.

    #[getter(_asyncio_future_blocking)]
    fn is_blocking(&self) -> bool {
        self.blocking.load(Ordering::Relaxed)
    }

    #[setter(_asyncio_future_blocking)]
    fn set_blocking(&self, value: bool) {
        self.blocking.store(value, Ordering::Relaxed);
    }

    fn get_loop(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        let state = self.lock();
        state.event_loop.as_ref().map(|found| found.clone_ref(py))
    }

    /// Puts the task to sleep, unless it has been woken since it looked.
    #[pyo3(signature = (callback, *, context = None))]
    fn add_done_callback(
        slf: &Bound<'_, Self>,
        callback: Py<PyAny>,
        context: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let mut state = slf.get().lock();
        let before = state.asleep.replace(Asleep { callback, context });
        let (woken, due) = (state.woken, state.due.take());
        drop(state);
        drop(before);
        let asleep = if woken {
            Self::run_soon(slf);
            raised()
        } else {
            due.map_or(Ok(()), |due| Self::start_timer(slf, due))
        };
        if let Err(error) = asleep {
            Self::fail(slf, error);
        }
        Ok(())
    }

    /// Hands over what runs the task, if it is still asleep.
    fn _take_callback(&self) -> Option<Py<PyAny>> {
        let mut state = self.lock();
        state.woken = true;
        let asleep = state.asleep.take();
        drop(state);
        asleep.map(|asleep| asleep.callback)
    }

    /// Has the task run with a `CancelledError`. Returns false if it has been
    /// woken already, as a future that is done does. The task then sees to it.
    #[pyo3(signature = (msg = None))]
    fn cancel(slf: &Bound<'_, Self>, msg: Option<Py<PyAny>>) -> PyResult<bool> {
        let mut state = slf.get().lock();
        if state.woken || state.cancelled.is_some() {
            return Ok(false);
        }
        state.cancelled = Some(msg);
        drop(state);
        Self::run_soon(slf);
        raised()?;
        Ok(true)
    }

    /// Raises `CancelledError` if the task was cancelled.
    fn result(&self, py: Python<'_>) -> PyResult<()> {
        let cancelled = match &self.lock().cancelled {
            Some(message) => message.as_ref().map(|message| message.clone_ref(py)),
            None => return Ok(()),
        };
        let kind = py.import("asyncio")?.getattr("CancelledError")?;
        let error = match cancelled {
            Some(message) => kind.call1((message,))?,
            None => kind.call0()?,
        };
        Err(PyErr::from_value(error))
    }

    /// What a task's own `repr` shows it to wait for.
    fn __repr__(&self) -> String {
        format!("<Pending: {}()>", self.name)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        let state = self.lock();
        visit.call(&state.event_loop)?;
        visit.call(&state.timer)?;
        if let Some(call) = &state.call {
            call.visit(&visit)?;
        }
        if let Some(Asleep { callback, context }) = &state.asleep {
            visit.call(callback)?;
            visit.call(context)?;
        }
        if let Some(message) = &state.cancelled {
            visit.call(message)?;
        }
        visit.call(&state.failed)
    }

    fn __clear__(&self) {
        let mut state = self.lock();
        let gone = (
            state.event_loop.take(),
            state.timer.take(),
            state.call.take(),
            state.asleep.take(),
            state.cancelled.take(),
            state.failed.take(),
        );
        drop(state);
        drop(gone);
    }
}
