//! The binding for `CancelToken`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use aloy_concurrency_core::token::Token;
use aloy_concurrency_core::wait::{Place, Waiter, Wake};
use pyo3::exceptions::PyTypeError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::{IntoPyObjectExt, PyTraverseError};

use crate::task::{Call, Look, begin, raised, visit_tasks};
use crate::waiting::{Caller, Stop, sleep, timeout_from};

/// A stop signal. The private compiled class behind
/// `aloy.concurrency.CancelToken`.
#[pyclass(frozen, subclass, weakref, module = "aloy.concurrency._core")]
pub struct CancelToken {
    pub(crate) core: Token,
}

/// A task that waits for a token.
struct Waiting {
    token: Py<CancelToken>,
    place: Place,
}

impl Call for Waiting {
    fn look(
        &mut self,
        py: Python<'_>,
        waker: Option<&dyn Fn() -> Arc<dyn Wake>>,
    ) -> PyResult<Look> {
        let token = &self.token.get().core;
        let place = &mut self.place;
        let set = match waker {
            None => token.is_set(),
            Some(waker) => token.is_set_or_wait(Waiter { place, waker }),
        };
        if set {
            true.into_py_any(py).map(Look::Found)
        } else {
            Ok(Look::Nothing(token.deadline()))
        }
    }

    fn leave(&mut self, _py: Python<'_>) {
        self.token.get().core.leave(&mut self.place);
    }

    fn time_out(&self, py: Python<'_>, _timeout: Duration) -> PyResult<Py<PyAny>> {
        false.into_py_any(py)
    }

    fn visit(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.token)
    }
}

#[pymethods]
impl CancelToken {
    #[new]
    #[pyo3(signature = (*, timeout = None))]
    fn new(timeout: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let timeout = timeout_from(timeout)?;
        Ok(Self {
            core: Token::new(timeout.map(|timeout| Instant::now() + timeout)),
        })
    }

    /// Set the token, which wakes every thread and task that waits on it.
    ///
    /// It stays set. Setting it again does no harm.
    ///
    /// Cost: O(k) for k threads and tasks that wait.
    fn cancel(&self) -> PyResult<()> {
        self.core.set();
        raised()
    }

    /// Whether the token is set, by cancel() or by its timeout.
    ///
    /// Cost: O(1).
    #[getter]
    fn cancelled(&self) -> bool {
        self.core.is_set()
    }

    /// The seconds left until the token's timeout sets it. It is 0.0 once the
    /// token is set, and None while it is not and has no timeout.
    ///
    /// Cost: O(1).
    #[getter]
    fn remaining(&self) -> Option<f64> {
        self.core.remaining().map(|left| left.as_secs_f64())
    }

    /// Wait until the token is set, and return whether it is.
    ///
    /// timeout is in seconds. Once it has passed the answer is False.
    ///
    /// Cost: O(1).
    #[pyo3(signature = (timeout = None))]
    fn wait(&self, py: Python<'_>, timeout: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
        let timeout = timeout_from(timeout)?;
        let sleep = sleep(py, Caller::Call("wait"), timeout, self.core.is_set())?;
        match self.core.wait_with(sleep) {
            Ok(()) => Ok(true),
            Err(Stop::TimedOut) => Ok(false),
            Err(Stop::Raised(error)) => Err(error),
        }
    }

    /// For asyncio. Returns the answer, or a `Pending` to await if it has to
    /// wait.
    #[pyo3(signature = (timeout))]
    fn _begin_wait(
        slf: &Bound<'_, Self>,
        timeout: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let timeout = timeout_from(timeout)?;
        let call = Waiting {
            token: slf.clone().unbind(),
            place: Place::default(),
        };
        begin(slf.py(), "wait_async", call, timeout)
    }

    fn __repr__(&self) -> String {
        match self.core.remaining() {
            Some(left) if left.is_zero() => String::from("<CancelToken: cancelled>"),
            Some(left) => format!("<CancelToken: {:.3} s left>", left.as_secs_f64()),
            None => String::from("<CancelToken: not cancelled>"),
        }
    }

    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "a CancelToken cannot be copied or pickled, since it belongs to the threads \
             that share it; pass the token itself to a thread, or use multiprocessing.Event \
             between processes",
        ))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit_tasks(&visit, |each| self.core.for_each_waker(each))
    }

    fn __clear__(&self) {
        drop(self.core.forget_waiters());
    }
}
