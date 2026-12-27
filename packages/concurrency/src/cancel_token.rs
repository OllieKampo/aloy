//! The binding for `CancelToken`.

use std::time::Instant;

use aloy_concurrency_core::token::Token;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::waiting::{Stop, sleep, timeout_from};

/// A stop signal. The private compiled class behind
/// `aloy.concurrency.CancelToken`.
#[pyclass(frozen, subclass, weakref, module = "aloy.concurrency._core")]
pub struct CancelToken {
    pub(crate) core: Token,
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

    /// Set the token, which wakes every thread that waits on it.
    ///
    /// It stays set. Setting it again does no harm.
    ///
    /// Cost: O(k) for k threads that wait.
    fn cancel(&self) {
        self.core.set();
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
        match self.core.wait_with(sleep(py, timeout)) {
            Ok(()) => Ok(true),
            Err(Stop::TimedOut) => Ok(false),
            Err(Stop::Raised(error)) => Err(error),
        }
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
}
