//! The binding for `RWLock`, and for what `with` and `async with` use of it.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use aloy_concurrency_core::rwlock::{Access, EnterError, Held, Holder, RwLock};
use aloy_concurrency_core::wait::{Place, Waiter, Wake};
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyRuntimeError, PyTimeoutError, PyTypeError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;

use crate::task::{Call, Look, begin, current_task, raised, visit_tasks};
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
        Ok(Guard(Hold::new(slf, Access::Read, "read", timeout)?))
    }

    /// Hold the lock to write, for a with statement: `with lock.write():`.
    /// Nobody else holds it meanwhile, to read or to write.
    ///
    /// timeout and the errors are as for read().
    ///
    /// Cost: O(r) for r readers at the time.
    #[pyo3(signature = (*, timeout = None))]
    fn write(slf: Py<Self>, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<Guard> {
        Ok(Guard(Hold::new(slf, Access::Write, "write", timeout)?))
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

/// Who has a lock or asks for it, and what keeps the identity of a task its own.
struct Asker {
    holder: Holder,
    task: Option<Py<PyAny>>,
}

impl Asker {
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
    /// The name of the call that returned it.
    name: &'static str,
    timeout: Option<Duration>,
    /// There from when it has the lock until it lets go. The end can come on
    /// another thread or task, as when a generator is thrown away.
    held: Mutex<Option<Asker>>,
}

impl Hold {
    fn new(
        lock: Py<RWLock>,
        access: Access,
        name: &'static str,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            lock,
            access,
            name,
            timeout: timeout_from(timeout)?,
            held: Mutex::new(None),
        })
    }

    fn held(&self) -> MutexGuard<'_, Option<Asker>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for the lock on this thread.
    fn enter(&self, py: Python<'_>) -> PyResult<()> {
        let sleep = sleep(py, Caller::With(self.name), self.timeout, true)?;
        // No event loop runs here, or that would have failed, unless the call
        // never waits.
        let asker = match self.timeout {
            Some(timeout) if timeout.is_zero() => Asker::now(py)?,
            _ => Asker {
                holder: Holder::thread(),
                task: None,
            },
        };
        let core = &self.lock.get().core;
        match core.enter_with(self.access, asker.holder, sleep) {
            Ok(()) => self.keep(asker),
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
    fn keep(&self, asker: Asker) -> PyResult<()> {
        let mut slot = self.held();
        if slot.is_none() {
            *slot = Some(asker);
            return Ok(());
        }
        drop(slot);
        self.lock.get().core.exit(self.access, asker.holder);
        raised()?;
        let name = self.name;
        Err(PyRuntimeError::new_err(format!(
            "what this {name}() returned is in use already; call {name}() anew for each with \
             statement"
        )))
    }

    /// Lets go of the lock.
    fn exit(&self) -> PyResult<()> {
        let held = self.held().take();
        let Some(held) = held else {
            return Err(PyRuntimeError::new_err(format!(
                "this does not hold the RWLock, so it cannot let go of it; use it as `{}`",
                self.usage()
            )));
        };
        self.lock.get().core.exit(self.access, held.holder);
        raised()
    }

    fn held_already(&self) -> PyErr {
        // A writer holds the lock alone, so if there is one, it is this one.
        let (_, writes) = self.lock.get().core.holders();
        let instead = if self.access == Access::Write && !writes {
            "to go from reading to writing, let go, take it to write, and look again, since \
             another may have written in between"
        } else {
            "take it once, around everything that needs it"
        };
        PyRuntimeError::new_err(format!(
            "{}() would wait for ever, since this thread or task holds the RWLock already; \
             {instead}",
            self.name
        ))
    }

    fn not_free(&self, timeout: Duration) -> PyErr {
        let to = match self.access {
            Access::Read => "read",
            Access::Write => "write",
        };
        PyTimeoutError::new_err(format!(
            "the RWLock was not free to {to} within timeout={} seconds; catch TimeoutError, or \
             give a longer timeout",
            timeout.as_secs_f64()
        ))
    }

    fn usage(&self) -> String {
        let with = if self.name.ends_with("_async") {
            "async with"
        } else {
            "with"
        };
        format!("{with} lock.{}():", self.name)
    }

    fn describe(&self) -> String {
        let state = if self.held().is_some() {
            "held"
        } else {
            "not held"
        };
        format!("<`{}` {state}>", self.usage())
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.lock)?;
        self.held()
            .as_ref()
            .map_or(Ok(()), |held| visit.call(&held.task))
    }
}

/// Lets go of a lock that its `with` statement was kept from letting go of. A
/// signal's handler can raise just as the lock is taken, before the block has
/// begun, or as an `async with` ends. Then nobody else has this object.
impl Drop for Hold {
    fn drop(&mut self) {
        let Some(held) = self.held().take() else {
            return;
        };
        // Python does not attach a thread once it has begun to shut down, and
        // then no other thread runs that could want the lock.
        Python::try_attach(|py| {
            // Python can throw this away while it has an error to raise. To
            // wake a task runs Python code, which must not find that error.
            let on_its_way = PyErr::take(py);
            self.lock.get().core.exit(self.access, held.holder);
            if let Err(error) = raised() {
                error.write_unraisable(py, None);
            }
            if let Some(error) = on_its_way {
                error.restore(py);
            }
        });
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
        self.0.describe()
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.0.visit(&visit)
    }
}

/// What `read_async()` and `write_async()` return, for an `async with`
/// statement. The private compiled class behind it.
#[pyclass(frozen, subclass, module = "aloy.concurrency._core")]
pub struct AsyncGuard(Hold);

/// A task that waits for a lock.
struct Entering {
    guard: Py<AsyncGuard>,
    holder: Holder,
    /// There until it has the lock.
    asker: Option<Asker>,
    place: Place,
}

impl Call for Entering {
    fn look(
        &mut self,
        py: Python<'_>,
        waker: Option<&dyn Fn() -> Arc<dyn Wake>>,
    ) -> PyResult<Look> {
        let hold = &self.guard.get().0;
        let waiter = waker.map(|waker| Waiter {
            place: &mut self.place,
            waker,
        });
        let core = &hold.lock.get().core;
        match core.enter_or_wait(hold.access, self.holder, waiter) {
            Ok(false) => Ok(Look::Nothing(None)),
            Ok(true) => {
                if let Some(asker) = self.asker.take() {
                    hold.keep(asker)?;
                }
                Ok(Look::Found(py.None()))
            }
            Err(Held) => {
                raised()?;
                Err(hold.held_already())
            }
        }
    }

    fn leave(&mut self, _py: Python<'_>) {
        let hold = &self.guard.get().0;
        hold.lock.get().core.leave(hold.access, &mut self.place);
    }

    fn time_out(&self, _py: Python<'_>, timeout: Duration) -> PyResult<Py<PyAny>> {
        Err(self.guard.get().0.not_free(timeout))
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.guard)?;
        self.asker
            .as_ref()
            .map_or(Ok(()), |asker| visit.call(&asker.task))
    }
}

#[pymethods]
impl AsyncGuard {
    #[new]
    #[pyo3(signature = (lock, writes, timeout, /))]
    fn new(lock: Py<RWLock>, writes: bool, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let (access, name) = if writes {
            (Access::Write, "write_async")
        } else {
            (Access::Read, "read_async")
        };
        Ok(Self(Hold::new(lock, access, name, timeout)?))
    }

    /// Returns None once it has the lock, or a `Pending` to await if it has to
    /// wait.
    fn _begin_enter(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let hold = &slf.get().0;
        let asker = Asker::now(slf.py())?;
        let call = Entering {
            guard: slf.clone().unbind(),
            holder: asker.holder,
            asker: Some(asker),
            place: Place::default(),
        };
        begin(slf.py(), hold.name, call, hold.timeout)
    }

    fn _exit(&self) -> PyResult<()> {
        self.0.exit()
    }

    fn __repr__(&self) -> String {
        self.0.describe()
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.0.visit(&visit)
    }
}
