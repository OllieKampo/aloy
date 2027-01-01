//! The bindings for `AtomicInt` and `AtomicRef`.

use std::ffi::CString;
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, Ordering};

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyAttributeError, PyOverflowError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::{MutexExt, PyOnceLock};
use pyo3::types::{PyFloat, PyGenericAlias, PyInt, PyType};

use crate::exit::CallToPython;
use crate::waiting::describe;

/// Reads a number that has to fit in 64 bits.
#[inline]
fn int_from(name: &str, object: &Bound<'_, PyAny>) -> PyResult<i64> {
    // Anything but an int may have an `__index__` in Python.
    let _call =
        (!object.is_exact_instance_of::<PyInt>()).then(|| CallToPython::begin_or_stop(object.py()));
    int_from_within(name, object)
}

/// As `int_from`, within a `CallToPython`.
#[inline]
fn int_from_within(name: &str, object: &Bound<'_, PyAny>) -> PyResult<i64> {
    object
        .extract::<i64>()
        .map_err(|error| not_an_int(name, object, error))
}

/// Says what is wrong with a number that `int_from` could not read.
#[cold]
fn not_an_int(name: &str, object: &Bound<'_, PyAny>, error: PyErr) -> PyErr {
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
}

/// Refuses what an `async def` function returns: it is not yet the value that
/// the caller means to keep, and only one reader could await it.
fn refuse_coroutine(new: &Bound<'_, PyAny>) -> PyResult<()> {
    static COROUTINE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    // The type has no subclasses, and `is_instance` is slower.
    if !new.is_exact_instance(COROUTINE.import(new.py(), "types", "CoroutineType")?) {
        return Ok(());
    }
    // Or Python warns that nobody awaited it.
    new.call_method0("close")?;
    Err(PyTypeError::new_err(
        "the function returned a coroutine, and not the value to keep; await what it needs \
         before update(), and pass a function that only makes the new value from the old one",
    ))
}

/// A counter. Python makes this class public as it is, and adds the docstring.
#[pyclass(frozen, subclass, weakref, module = "aloy.concurrency")]
pub struct AtomicInt {
    /// Every access is in one order that all threads agree on, so that a
    /// program can use a counter to say that something else has been done.
    value: AtomicI64,
}

impl AtomicInt {
    /// Adds a number. Returns the sum, or the value it left alone, if the sum
    /// does not fit.
    #[inline]
    fn sum(count: Borrowed<'_, '_, Self>, delta: i64) -> Result<i64, i64> {
        let value = &count.get().value;
        let mut before = value.load(Ordering::SeqCst);
        let mut fought = false;
        loop {
            let sum = before.checked_add(delta).ok_or(before)?;
            match value.compare_exchange(before, sum, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => {
                    // Only now, since others get in while it runs.
                    if fought {
                        share(count);
                    }
                    return Ok(sum);
                }
                Err(now) => (before, fought) = (now, true),
            }
        }
    }
}

/// Tells Python that threads fight over a counter.
#[cfg(not(all(Py_GIL_DISABLED, not(Py_LIMITED_API))))]
fn share(_: Borrowed<'_, '_, AtomicInt>) {}

/// Tells Python that threads fight over a counter.
///
/// Without the GIL, each `self.count.add(1)` also adds to Python's count of
/// references to the counter and takes it away again. Threads fight over that
/// count more than over the number. Python can leave it alone, as it does for
/// a function that many threads call. It then frees the counter at a garbage
/// collection, and no longer as soon as nothing refers to it. So this is for
/// a counter that another thread has changed in the midst of a sum, and no
/// other.
///
/// It works only on an object that the garbage collector knows, as every
/// object of a PyO3 class is.
///
/// Only a build for one version of Python has this call, as for `hold` of a
/// channel. A later version needs its name in here for Windows.
#[cfg(all(Py_GIL_DISABLED, not(Py_LIMITED_API)))]
#[cold]
#[allow(unsafe_code)]
fn share(count: Borrowed<'_, '_, AtomicInt>) {
    // PyO3 does not have it yet.
    #[cfg_attr(
        all(windows, not(Py_3_15)),
        link(name = "python314t", kind = "raw-dylib")
    )]
    #[cfg_attr(all(windows, Py_3_15), link(name = "python315t", kind = "raw-dylib"))]
    unsafe extern "C" {
        fn PyUnstable_Object_EnableDeferredRefcount(object: *mut ffi::PyObject) -> std::ffi::c_int;
    }
    // SAFETY: `count` keeps the object alive, and shows that the thread holds
    // the interpreter. Python allows the call on any thread and at any time,
    // and does nothing the second time. It cannot fail.
    unsafe { PyUnstable_Object_EnableDeferredRefcount(count.as_ptr()) };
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
    // `quicken_add` puts a quicker one in front of this.
    #[pyo3(signature = (delta, /))]
    fn add(slf: &Bound<'_, Self>, delta: &Bound<'_, PyAny>) -> PyResult<i64> {
        let delta = int_from("delta", delta)?;
        Self::sum(slf.as_borrowed(), delta).map_err(|value| {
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
        let _call = CallToPython::begin_or_stop(r#fn.py());
        let mut value = self.value();
        loop {
            let returned = r#fn.call1((value,))?;
            let new = match int_from_within("what fn returns", &returned) {
                Ok(new) => new,
                Err(error) => {
                    refuse_coroutine(&returned)?;
                    return Err(error);
                }
            };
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
    /// number would always be false, or have no meaning, so it is refused.
    fn __richcmp__(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        _op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        static NUMBER: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        let py = slf.py();
        if other.is_instance_of::<PyInt>()
            || other.is_instance_of::<PyFloat>()
            || other.is_instance(NUMBER.import(py, "numbers", "Number")?)?
        {
            return Err(PyTypeError::new_err(format!(
                "an AtomicInt holds a number and is not one, so it cannot be compared with {}; \
                 compare count.value",
                describe(other)
            )));
        }
        // The other object may have an answer of its own. If not, Python
        // compares by identity.
        Ok(py.NotImplemented())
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

/// The `add` that PyO3 made, which takes any object and raises the errors.
static ADD: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Puts a quicker `add` in front of the one that PyO3 made.
///
/// To unpack the one argument, PyO3 takes longer than the sum does. Python can
/// hand a method its argument as it is (`METH_O`), but PyO3 has no way to ask
/// for that, so the quicker one is written by hand.
#[allow(unsafe_code)]
pub fn quicken_add(py: Python<'_>) -> PyResult<()> {
    ADD.get_or_try_init(py, || {
        let class = py.get_type::<AtomicInt>();
        let add = class.getattr("add")?;
        let signature = add.getattr("__text_signature__")?;
        let doc = format!("add{signature}\n--\n\n{}", add.getattr("__doc__")?);
        let method = ffi::PyMethodDef {
            ml_name: c"add".as_ptr(),
            ml_meth: ffi::PyMethodDefPointer {
                PyCFunction: quick_add,
            },
            ml_flags: ffi::METH_O,
            ml_doc: CString::new(doc)?.into_raw(),
        };
        // SAFETY: the class is a type. Python keeps the pointer to `method`,
        // which is never freed, like its texts, and names a function of the
        // kind that its flags say. What comes back is a new reference, or null
        // with an exception set.
        let quick = unsafe {
            let method = Box::into_raw(Box::new(method));
            let quick = ffi::PyDescr_NewMethod(class.as_type_ptr(), method);
            Bound::from_owned_ptr_or_err(py, quick)?
        };
        class.setattr("add", quick)?;
        Ok(add.unbind())
    })
    .map(drop)
}

/// Adds an `int`, if the sum fits. Any other call goes on to `ADD`.
///
/// PyO3 has no guard around this function, and a panic in here would end the
/// program. PyO3 panics when Python has no memory left for an object, and when
/// an error that it takes from Python was a panic before. So what Python gives
/// goes back as it is: an object, or null when Python has set an error.
#[allow(unsafe_code)]
unsafe extern "C" fn quick_add(
    count: *mut ffi::PyObject,
    delta: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    // SAFETY: only Python calls this, so the thread holds the interpreter, and
    // the caller keeps both objects until this returns. Python looks at the
    // type of `count` before it calls, as for a method of any class in C. The
    // functions of Python's take live objects, and `delta` where it has to be
    // an int is one. Each returns a new reference, or null with an error set.
    unsafe {
        let py = Python::assume_attached();
        if ffi::PyLong_CheckExact(delta) != 0 {
            let mut too_large = 0;
            let number = ffi::PyLong_AsLongLongAndOverflow(delta, &mut too_large);
            let count = Borrowed::from_ptr(py, count).cast_unchecked::<AtomicInt>();
            if too_large == 0
                && let Ok(sum) = AtomicInt::sum(count, number)
            {
                return ffi::PyLong_FromLongLong(sum);
            }
        }
        // It is there before anything can call this.
        let Some(add) = ADD.get(py) else {
            return ptr::null_mut();
        };
        let arguments = [count, delta];
        ffi::PyObject_Vectorcall(add.as_ptr(), arguments.as_ptr(), 2, ptr::null_mut())
    }
}

/// What changes a reference. The private compiled base of
/// `aloy.concurrency.AtomicRef`.
///
/// The object is in the slot `value` of that Python class, and not in here.
/// Python reads a slot faster than it can call Rust, and with no lock, so
/// threads that read do not hold each other up.
#[pyclass(frozen, subclass, weakref, module = "aloy.concurrency._core")]
pub struct AtomicRef {
    /// Held to replace the object. No Python code runs meanwhile, since that
    /// could want to replace it too.
    replacing: Mutex<()>,
}

/// How to read and write the slot, whatever a subclass makes of `value`.
struct Slot {
    get: Py<PyAny>,
    set: Py<PyAny>,
}

impl Slot {
    fn get(py: Python<'_>) -> PyResult<&'static Self> {
        static SLOT: PyOnceLock<Slot> = PyOnceLock::new();
        SLOT.get_or_try_init(py, || {
            let class = py
                .import("aloy.concurrency._atomic")?
                .getattr("AtomicRef")?;
            let slot = class.getattr("value")?;
            Ok(Self {
                get: slot.getattr("__get__")?.unbind(),
                set: slot.getattr("__set__")?.unbind(),
            })
        })
    }
}

impl AtomicRef {
    fn read<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        Slot::get(py)?.get.bind(py).call1((slf,))
    }

    /// Replaces the object, but only if it is the expected one, where one is
    /// given. Returns the object from before, and whether it was replaced.
    fn replace<'py>(
        slf: &Bound<'py, Self>,
        expected: Option<&Bound<'py, PyAny>>,
        new: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyAny>, bool)> {
        let py = slf.py();
        let slot = Slot::get(py)?;
        // To write to the slot can take a moment without the interpreter, so
        // a thread that waits for this lock has to let go of it as well.
        let replacing = slf.get().replacing.lock_py_attached(py);
        // The caller drops this, after the lock, and so may run a finaliser.
        let before = Self::read(slf)?;
        let replace = expected.is_none_or(|expected| before.is(expected));
        if replace {
            slot.set.bind(py).call1((slf, new))?;
        }
        drop(replacing);
        Ok((before, replace))
    }
}

#[pymethods]
impl AtomicRef {
    /// The Python class puts the first object into the slot.
    #[new]
    fn new(value: &Bound<'_, PyAny>) -> Self {
        let _ = value;
        Self {
            replacing: Mutex::new(()),
        }
    }

    /// Replace the object. Returns the one it replaced.
    ///
    /// Cost: O(1).
    fn set<'py>(slf: &Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Self::replace(slf, None, value)?.0)
    }

    /// Replace the object with new if it is expected, the very same object and
    /// not an equal one. Returns whether it was.
    ///
    /// Cost: O(1).
    fn compare_and_set<'py>(
        slf: &Bound<'py, Self>,
        expected: &Bound<'py, PyAny>,
        new: &Bound<'py, PyAny>,
    ) -> PyResult<bool> {
        Ok(Self::replace(slf, Some(expected), new)?.1)
    }

    /// Replace the object with fn(object), in one atomic step. Returns the new
    /// object.
    ///
    /// fn is called again if another thread has replaced the object meanwhile,
    /// so it must do nothing but make the new one, and leave the old as it is.
    /// Raises TypeError if fn is an async def function.
    ///
    /// Cost: O(1), and a call of fn for each try.
    fn update<'py>(
        slf: &Bound<'py, Self>,
        r#fn: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _call = CallToPython::begin_or_stop(slf.py());
        let mut value = Self::read(slf)?;
        loop {
            let new = r#fn.call1((&value,))?;
            refuse_coroutine(&new)?;
            match Self::replace(slf, Some(&value), &new)? {
                (_, true) => return Ok(new),
                (now, false) => value = now,
            }
        }
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(format!("AtomicRef({})", Self::read(slf)?.repr()?))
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
}
