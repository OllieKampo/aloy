//! The bindings for `AtomicInt` and `AtomicRef`.

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use pyo3::PyTraverseError;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyAttributeError, PyOverflowError, PyTypeError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyGenericAlias, PyInt, PyType};

use crate::waiting::describe;

/// Reads a number that has to fit in 64 bits.
fn int_from(name: &str, object: &Bound<'_, PyAny>) -> PyResult<i64> {
    object.extract::<i64>().map_err(|error| {
        let py = object.py();
        if error.is_instance_of::<PyOverflowError>(py) {
            PyOverflowError::new_err(format!(
                "{name} must fit in 64 bits, from -2**63 to 2**63 - 1, but got {}; keep a larger \
                 number in an AtomicRef",
                describe(object)
            ))
        } else if error.is_instance_of::<PyTypeError>(py) {
            PyTypeError::new_err(format!(
                "{name} must be an int, such as 5, but got {}",
                describe(object)
            ))
        } else {
            error
        }
    })
}

/// A counter. The private compiled class behind `aloy.concurrency.AtomicInt`.
#[pyclass(frozen, subclass, weakref, module = "aloy.concurrency._core")]
pub struct AtomicInt {
    /// Every access is in one order that all threads agree on, so that a
    /// program can use a counter to say that something else has been done.
    value: AtomicI64,
}

#[pymethods]
impl AtomicInt {
    #[new]
    #[pyo3(signature = (value = None), text_signature = "(value=0)")]
    fn new(value: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let value = value.map_or(Ok(0), |value| int_from("value", value))?;
        Ok(Self {
            value: AtomicI64::new(value),
        })
    }

    /// The number it holds. To change it, call add(), set() or update().
    ///
    /// Cost: O(1).
    #[getter]
    fn value(&self) -> i64 {
        self.value.load(Ordering::SeqCst)
    }

    #[setter(value)]
    fn refuse_value(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let _ = value;
        Err(PyAttributeError::new_err(
            "the value of an AtomicInt is read-only, since `count.value += 1` would lose what \
             other threads add in between; call count.add(1), or count.set(0) to replace it",
        ))
    }

    /// Add a number, which may be negative. Returns the new value.
    ///
    /// It raises OverflowError, and changes nothing, if the sum does not fit
    /// in 64 bits.
    ///
    /// Cost: O(1).
    fn add(&self, delta: &Bound<'_, PyAny>) -> PyResult<i64> {
        let delta = int_from("delta", delta)?;
        let sum = |value: i64| value.checked_add(delta);
        self.value
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, sum)
            .map(|before| before.wrapping_add(delta))
            .map_err(|value| {
                PyOverflowError::new_err(format!(
                    "{value} + {delta} does not fit in 64 bits, so the AtomicInt still holds \
                     {value}; keep a larger number in an AtomicRef, and change it with update()"
                ))
            })
    }

    /// Replace the value. Returns the one it replaced.
    ///
    /// Cost: O(1).
    fn set(&self, value: &Bound<'_, PyAny>) -> PyResult<i64> {
        let value = int_from("value", value)?;
        Ok(self.value.swap(value, Ordering::SeqCst))
    }

    /// Set the value to new if it is expected now. Returns whether it was.
    ///
    /// Cost: O(1).
    fn compare_and_set(
        &self,
        expected: &Bound<'_, PyAny>,
        new: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let (expected, new) = (int_from("expected", expected)?, int_from("new", new)?);
        let set = self
            .value
            .compare_exchange(expected, new, Ordering::SeqCst, Ordering::SeqCst);
        Ok(set.is_ok())
    }

    /// Replace the value with fn(value), in one atomic step. Returns the new
    /// value.
    ///
    /// fn is called again if another thread has changed the value meanwhile,
    /// so it must do nothing but work out the new one.
    ///
    /// Cost: O(1), and a call of fn for each try.
    fn update(&self, r#fn: &Bound<'_, PyAny>) -> PyResult<i64> {
        let mut value = self.value();
        loop {
            let new = int_from("what fn returns", &r#fn.call1((value,))?)?;
            match self
                .value
                .compare_exchange(value, new, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return Ok(new),
                Err(now) => value = now,
            }
        }
    }

    fn __iadd__(&self, delta: &Bound<'_, PyAny>) -> PyResult<()> {
        let _ = delta;
        Err(PyTypeError::new_err(
            "an AtomicInt has no +=; call count.add(1), which also returns the new value",
        ))
    }

    fn __isub__(&self, delta: &Bound<'_, PyAny>) -> PyResult<()> {
        let _ = delta;
        Err(PyTypeError::new_err(
            "an AtomicInt has no -=; call count.add(-1), which also returns the new value",
        ))
    }

    /// It equals only itself, as the other types here do. A comparison with a
    /// number would always be false, so it is refused.
    fn __richcmp__(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let equal = match op {
            CompareOp::Eq => slf.is(other),
            CompareOp::Ne => !slf.is(other),
            _ => return Ok(py.NotImplemented()),
        };
        if other.is_instance_of::<PyInt>() || other.is_instance_of::<PyFloat>() {
            return Err(PyTypeError::new_err(format!(
                "an AtomicInt equals only itself, so it cannot be compared with {}; compare \
                 count.value",
                describe(other)
            )));
        }
        Ok(equal.into_pyobject(py)?.to_owned().into_any().unbind())
    }

    fn __hash__(slf: &Bound<'_, Self>) -> usize {
        // The lowest bits of an address are all the same.
        slf.as_ptr() as usize >> 4
    }

    fn __repr__(&self) -> String {
        format!("AtomicInt({})", self.value())
    }

    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "an AtomicInt cannot be copied or pickled, since the copy would count apart from \
             it; pass the AtomicInt itself to a thread, or send count.value",
        ))
    }
}

/// A reference. The private compiled class behind
/// `aloy.concurrency.AtomicRef`.
#[pyclass(frozen, subclass, weakref, module = "aloy.concurrency._core")]
pub struct AtomicRef {
    /// It is gone only once the garbage collector has cleared it.
    ///
    /// No Python code runs while this is locked, since that could use it too.
    /// So whatever comes out of it is dropped later.
    value: Mutex<Option<Py<PyAny>>>,
}

impl AtomicRef {
    fn lock(&self) -> MutexGuard<'_, Option<Py<PyAny>>> {
        self.value.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Replaces the value if it is the expected object, and says whether it
    /// was.
    fn replace(&self, expected: &Bound<'_, PyAny>, new: Py<PyAny>) -> bool {
        let mut value = self.lock();
        let same = value.as_ref().is_some_and(|value| value.is(expected));
        let gone = if same { value.replace(new) } else { Some(new) };
        drop(value);
        drop(gone);
        same
    }
}

#[pymethods]
impl AtomicRef {
    #[new]
    fn new(value: Py<PyAny>) -> Self {
        Self {
            value: Mutex::new(Some(value)),
        }
    }

    /// The object it holds. To replace it, call set() or update().
    ///
    /// Cost: O(1).
    #[getter]
    fn value(&self, py: Python<'_>) -> Py<PyAny> {
        let value = self.lock();
        value
            .as_ref()
            .map_or_else(|| py.None(), |value| value.clone_ref(py))
    }

    #[setter(value)]
    fn refuse_value(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let _ = value;
        Err(PyAttributeError::new_err(
            "the value of an AtomicRef is read-only; call ref.set(new) to replace it, or \
             ref.update(fn) to make the new value from the old one in one atomic step",
        ))
    }

    /// Replace the object. Returns the one it replaced.
    ///
    /// Cost: O(1).
    fn set(&self, py: Python<'_>, value: Py<PyAny>) -> Py<PyAny> {
        let before = self.lock().replace(value);
        before.unwrap_or_else(|| py.None())
    }

    /// Replace the object with new if it is expected, the very same object and
    /// not an equal one. Returns whether it was.
    ///
    /// Cost: O(1).
    fn compare_and_set(&self, expected: &Bound<'_, PyAny>, new: Py<PyAny>) -> bool {
        self.replace(expected, new)
    }

    /// Replace the object with fn(object), in one atomic step. Returns the new
    /// object.
    ///
    /// fn is called again if another thread has replaced the object meanwhile,
    /// so it must do nothing but make the new one, and leave the old as it is.
    ///
    /// Cost: O(1), and a call of fn for each try.
    fn update(&self, py: Python<'_>, r#fn: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        loop {
            let value = self.value(py);
            let new = r#fn.call1((&value,))?.unbind();
            if self.replace(value.bind(py), new.clone_ref(py)) {
                return Ok(new);
            }
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let value = self.value(py);
        Ok(format!("AtomicRef({})", value.bind(py).repr()?))
    }

    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "an AtomicRef cannot be copied or pickled, since a change to one would not reach \
             the other; pass the AtomicRef itself to a thread, or send ref.value",
        ))
    }

    #[classmethod]
    #[pyo3(signature = (item, /))]
    fn __class_getitem__(cls: &Bound<'_, PyType>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        Ok(PyGenericAlias::new(cls.py(), cls.as_any(), item)?
            .into_any()
            .unbind())
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&*self.lock())
    }

    fn __clear__(&self) {
        let value = self.lock().take();
        drop(value);
    }
}
