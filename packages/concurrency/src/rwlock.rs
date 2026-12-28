//! The binding for `RWLock`, and for what `with` uses of it.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use aloy_concurrency_core::rwlock::{Access, EnterError, Holder, RwLock};
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyRuntimeError, PyTimeoutError, PyTypeError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;

use crate::task::{current_task, raised, visit_tasks};
use crate::waiting::{Caller, Stop, running_loop, sleep, timeout_from};

/// A read-write lock. The private compiled class behind
/// `aloy.concurrency.RWLock`.
#[pyclass(frozen, subclass, weakref, module = "aloy.concurrency._core")]
pub struct RWLock {
    core: RwLock,
}

#[pymethods]
impl RWLock {
    #[new]
    fn new() -> Self {
        Self {
            core: RwLock::new(),
        }
    }

    /// Hold the lock to read, for a with statement: `with lock.read():`. Any
    /// number of threads and tasks can at the same time, while nobody writes.
    ///
    /// The with statement waits for the lock. timeout is in seconds, and it
    /// raises TimeoutError once that has passed. It raises RuntimeError if this
    /// thread or task holds the lock already.
    ///
    /// Cost: O(r) for r readers at the time.
    #[pyo3(signature = (*, timeout = None))]
    fn read(slf: Py<Self>, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<Guard> {
        Ok(Guard(Hold::new(slf, Access::Read, timeout)?))
    }

    /// Hold the lock to write, for a with statement: `with lock.write():`.
    /// Nobody else holds it meanwhile, to read or to write.
    ///
    /// timeout and the errors are as for read().
    ///
    /// Cost: O(r) for r readers at the time.
    #[pyo3(signature = (*, timeout = None))]
    fn write(slf: Py<Self>, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<Guard> {
        Ok(Guard(Hold::new(slf, Access::Write, timeout)?))
    }

    fn __repr__(&self) -> String {
        let held = match self.core.holders() {
            (_, true) => String::from("held to write"),
            (0, _) => String::from("free"),
            (readers, _) => format!("held to read by {readers}"),
        };
        match self.core.waiting() {
            0 => format!("<RWLock: {held}>"),
            waiting => format!("<RWLock: {held}, {waiting} waiting>"),
        }
    }

    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "an RWLock cannot be copied or pickled, since the copy would not keep out those \
             who hold the first; pass the RWLock itself to a thread, or use \
             multiprocessing.Lock between processes",
        ))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit_tasks(&visit, |each| self.core.for_each_waker(each))
    }

    fn __clear__(&self) {
        drop(self.core.forget_waiters());
    }
}

/// Who has taken the lock, and what keeps the identity of a task its own.
struct Held {
    holder: Holder,
    task: Option<Py<PyAny>>,
}

impl Held {
    /// Whoever runs now: a task, if one does, or the thread.
    fn now(py: Python<'_>) -> PyResult<Self> {
        let task = match running_loop(py)? {
            Some(event_loop) => current_task(&event_loop)?,
            None => None,
        };
        Ok(Self {
            holder: task
                .as_ref()
                .map_or_else(Holder::thread, |task| Holder::task(task.as_ptr() as usize)),
            task: task.map(Bound::unbind),
        })
    }
}

/// One use of a lock, to read or to write.
struct Hold {
    lock: Py<RWLock>,
    access: Access,
    timeout: Option<Duration>,
    /// There from when it has the lock until it lets go. The end can come on
    /// another thread or task, as when a generator is thrown away.
    held: Mutex<Option<Held>>,
}

impl Hold {
    fn new(lock: Py<RWLock>, access: Access, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(Self {
            lock,
            access,
            timeout: timeout_from(timeout)?,
            held: Mutex::new(None),
        })
    }

    fn held(&self) -> MutexGuard<'_, Option<Held>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn name(&self) -> &'static str {
        match self.access {
            Access::Read => "read",
            Access::Write => "write",
        }
    }

    /// Waits for the lock on this thread.
    fn enter(&self, py: Python<'_>) -> PyResult<()> {
        let sleep = sleep(py, Caller::With(self.name()), self.timeout, true)?;
        // No event loop runs here, or that would have failed, unless the call
        // never waits.
        let held = match self.timeout {
            Some(timeout) if timeout.is_zero() => Held::now(py)?,
            _ => Held {
                holder: Holder::thread(),
                task: None,
            },
        };
        let core = &self.lock.get().core;
        match core.enter_with(self.access, held.holder, sleep) {
            Ok(()) => self.keep(held),
            Err(error) => {
                raised()?;
                Err(match error {
                    EnterError::Held => self.held_already(),
                    EnterError::GaveUp(Stop::Raised(error)) => error,
                    EnterError::GaveUp(Stop::TimedOut) => {
                        self.not_free(self.timeout.unwrap_or_default())
                    }
                })
            }
        }
    }

    /// Notes who has the lock now.
    fn keep(&self, held: Held) -> PyResult<()> {
        let mut slot = self.held();
        if slot.is_none() {
            *slot = Some(held);
            return Ok(());
        }
        drop(slot);
        self.lock.get().core.exit(self.access, held.holder);
        raised()?;
        let name = self.name();
        Err(PyRuntimeError::new_err(format!(
            "another `with` is using what this {name}() returned; call {name}() anew for each \
             with statement"
        )))
    }

    /// Lets go of the lock.
    fn exit(&self) -> PyResult<()> {
        let held = self.held().take();
        let Some(held) = held else {
            return Err(PyRuntimeError::new_err(format!(
                "this does not hold the RWLock, so it cannot let go of it; use it as \
                 `with lock.{}():`",
                self.name()
            )));
        };
        self.lock.get().core.exit(self.access, held.holder);
        raised()
    }

    fn held_already(&self) -> PyErr {
        PyRuntimeError::new_err(format!(
            "{}() would wait for ever, since this thread or task holds the RWLock already; take \
             it once, around everything that needs it",
            self.name()
        ))
    }

    fn not_free(&self, timeout: Duration) -> PyErr {
        PyTimeoutError::new_err(format!(
            "the RWLock was not free to {} within timeout={} seconds; catch TimeoutError, or \
             give a longer timeout",
            self.name(),
            timeout.as_secs_f64()
        ))
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.lock)?;
        self.held()
            .as_ref()
            .map_or(Ok(()), |held| visit.call(&held.task))
    }

    fn describe(&self, how: &str) -> String {
        let held = if self.held().is_some() { ", held" } else { "" };
        format!("<{how} lock.{}(){held}>", self.name())
    }
}

/// What `read()` and `write()` return, for a `with` statement.
#[pyclass(frozen, module = "aloy.concurrency._core")]
pub struct Guard(Hold);

#[pymethods]
impl Guard {
    fn __enter__(&self, py: Python<'_>) -> PyResult<()> {
        self.0.enter(py)
    }

    fn __exit__(
        &self,
        kind: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
        traceback: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let _ = (kind, value, traceback);
        self.0.exit()
    }

    fn __repr__(&self) -> String {
        self.0.describe("with")
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.0.visit(&visit)
    }
}
