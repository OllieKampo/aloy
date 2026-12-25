//! The binding for `RunningStats`: Python numbers in, floats to the core.
//!
//! The summary holds no Python objects, so no code of the caller's runs
//! under its lock: every value is converted before the lock is taken, and
//! a call never holds two summaries' locks at once.

use std::sync::{Mutex, MutexGuard, PoisonError};

use std::num::NonZeroUsize;

use aloy_structures_core::running_stats::{
    self as core, BadState, Mode, NotFinite, QuantileError, State,
};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType,
};

use crate::shared::{DETACH_AT, describe, repr_of};

/// What to do about a value that is not finite, for every message that
/// refuses one.
const NOT_FINITE_FIX: &str = "skip a missing reading, or replace it with a real value \
     before pushing";

/// Converts one value for `call`, or explains why it cannot be one.
fn value_from(object: &Bound<'_, PyAny>, call: &str) -> PyResult<f64> {
    if object.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "{call} takes a number, but got {}; convert text first, as in float(text)",
            describe(object)
        )));
    }
    object.extract::<f64>().map_err(|error| {
        let py = object.py();
        if error.is_instance_of::<PyTypeError>(py) {
            let ours = PyTypeError::new_err(format!(
                "{call} takes a number, such as an int or a float, but got {}",
                describe(object)
            ));
            ours.set_cause(py, Some(error));
            ours
        } else if error.is_instance_of::<PyOverflowError>(py) {
            let ours = PyOverflowError::new_err(format!(
                "{call} takes a number that fits in a float, at most about 1.8e308, \
                 but got {}; scale it down first",
                describe(object)
            ));
            ours.set_cause(py, Some(error));
            ours
        } else {
            error
        }
    })
}

/// The error for a value that is not finite: `index` is shown for a bulk
/// call only.
fn not_finite(call: &str, refused: NotFinite, bulk: bool) -> PyErr {
    let place = if bulk {
        format!(" at index {}", refused.index)
    } else {
        String::new()
    };
    let nothing = if bulk { "; nothing was pushed" } else { "" };
    PyValueError::new_err(format!(
        "{call} cannot take {}{place}, because one value that is not finite would \
         poison every later result{nothing}; {NOT_FINITE_FIX}",
        float_source(refused.value)
    ))
}

/// A value that is not finite, as Python source.
fn float_source(value: f64) -> &'static str {
    if value.is_nan() {
        "float('nan')"
    } else if value > 0.0 {
        "float('inf')"
    } else {
        "float('-inf')"
    }
}

/// A buffer of numbers of type `T`, if the object exposes one in a single
/// dimension and in this machine's byte order. PyO3 takes a format of
/// either byte order as `T`, which would read a big-endian array as
/// garbage, so those, and arrays of more dimensions, are left to be read
/// one element at a time.
fn native_buffer<T: Element>(object: &Bound<'_, PyAny>) -> Option<PyBuffer<T>> {
    let buffer = PyBuffer::<T>::get(object).ok()?;
    let foreign: &[u8] = if cfg!(target_endian = "little") {
        b">!"
    } else {
        b"<"
    };
    let order = buffer.format().to_bytes().first().copied();
    let native = !order.is_some_and(|order| foreign.contains(&order));
    (native && buffer.dimensions() == 1).then_some(buffer)
}

/// Reads a block of numbers in one copy, without converting each element,
/// if the object exposes one of 32- or 64-bit floats or ints.
fn values_from_buffer(object: &Bound<'_, PyAny>) -> Option<Vec<f64>> {
    let py = object.py();
    if let Some(buffer) = native_buffer::<f64>(object) {
        return buffer.to_vec(py).ok();
    }
    if let Some(buffer) = native_buffer::<f32>(object) {
        return buffer
            .to_vec(py)
            .ok()
            .map(|values| values.into_iter().map(f64::from).collect());
    }
    if let Some(buffer) = native_buffer::<i64>(object) {
        return buffer
            .to_vec(py)
            .ok()
            .map(|values| values.into_iter().map(|value| value as f64).collect());
    }
    if let Some(buffer) = native_buffer::<i32>(object) {
        return buffer
            .to_vec(py)
            .ok()
            .map(|values| values.into_iter().map(f64::from).collect());
    }
    None
}

/// What a bulk call does with its numbers, which its errors name.
#[derive(Clone, Copy)]
enum Bulk {
    /// Adds them. A window may be the source of the values.
    Push,
    /// Asks about each, as the single call it names asks about one.
    Ask(&'static str),
}

/// Reads the values a bulk call was given: a buffer of numbers, a window's
/// stored values when it pushes them, or any iterable of numbers.
fn values_from(object: &Bound<'_, PyAny>, call: &str, bulk: Bulk) -> PyResult<Vec<f64>> {
    if object.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "{call} takes an iterable of numbers, but got one str, {}; convert the \
             text to numbers first",
            describe(object)
        )));
    }
    // Iterating bytes gives the codes of its characters, so text read in
    // binary mode would be summarised as numbers without complaint.
    if object.is_instance_of::<PyBytes>() || object.is_instance_of::<PyByteArray>() {
        return Err(PyTypeError::new_err(format!(
            "{call} takes an iterable of numbers, but got {}, whose elements are \
             character codes; decode and convert the text to numbers first, or pass \
             list(data) if the codes are the numbers you mean",
            describe(object)
        )));
    }
    if let (Bulk::Push, Ok(other)) = (bulk, object.cast::<RunningStats>()) {
        let (values, mode) = other
            .get()
            .with(object.py(), |stats| (stats.values(), stats.mode()));
        if let Some(values) = values {
            return Ok(values);
        }
        return Err(PyTypeError::new_err(format!(
            "{call} takes numbers, but got a summary made with {}, which keeps no \
             values to push; only a window can be a source of values, and \
             whole-stream summaries combine with merge, as in total.merge(other)",
            mode_source(mode)
        )));
    }
    if let Some(values) = values_from_buffer(object) {
        return Ok(values);
    }
    let iterator = object.try_iter().map_err(|_| {
        let hint = match (bulk, value_from(object, call)) {
            (Bulk::Push, Ok(_)) => format!("; to add one number, call push({})", repr_of(object)),
            (Bulk::Ask(single), Ok(_)) => {
                format!("; for one number, call {single}({})", repr_of(object))
            }
            (_, Err(_)) => String::new(),
        };
        PyTypeError::new_err(format!(
            "{call} takes an iterable of numbers, but got {}{hint}",
            describe(object)
        ))
    })?;
    let outcome = match bulk {
        Bulk::Push => "; nothing was pushed",
        Bulk::Ask(_) => "",
    };
    let mut values = Vec::with_capacity(object.len().unwrap_or(0));
    for (index, element) in iterator.enumerate() {
        let element = element?;
        let value = value_from(&element, call).map_err(|error| {
            let py = object.py();
            if error.is_instance_of::<PyTypeError>(py) {
                PyTypeError::new_err(format!(
                    "{call} takes numbers, but element {index} is {}{outcome}",
                    describe(&element)
                ))
            } else if error.is_instance_of::<PyOverflowError>(py) {
                PyOverflowError::new_err(format!(
                    "{call} takes numbers that fit in a float, at most about 1.8e308, \
                     but element {index} is {}{outcome}",
                    describe(&element)
                ))
            } else {
                error
            }
        })?;
        values.push(value);
    }
    Ok(values)
}

/// The Python dict of a summary's state. An empty summary gives only its
/// settings and its count, since its other numbers mean nothing.
fn state_to_dict<'py>(py: Python<'py>, state: &State) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    match *state {
        State::Whole {
            count,
            mean,
            m2,
            m3,
            m4,
            min,
            max,
        } => {
            dict.set_item("count", count)?;
            if count > 0 {
                dict.set_item("mean", mean)?;
                dict.set_item("m2", m2)?;
                dict.set_item("m3", m3)?;
                dict.set_item("m4", m4)?;
                dict.set_item("min", min)?;
                dict.set_item("max", max)?;
            }
        }
        State::Window {
            size,
            ref values,
            all_time_min,
            all_time_max,
        } => {
            dict.set_item("window", size.get())?;
            dict.set_item("values", PyList::new(py, values)?)?;
            if !values.is_empty() {
                dict.set_item("all_time_min", all_time_min)?;
                dict.set_item("all_time_max", all_time_max)?;
            }
        }
        State::HalfLife {
            halflife,
            count,
            weight,
            weight_sq,
            mean,
            m2,
            min,
            max,
        } => {
            dict.set_item("halflife", halflife)?;
            dict.set_item("count", count)?;
            if count > 0 {
                dict.set_item("weight", weight)?;
                dict.set_item("weight_sq", weight_sq)?;
                dict.set_item("mean", mean)?;
                dict.set_item("m2", m2)?;
                dict.set_item("min", min)?;
                dict.set_item("max", max)?;
            }
        }
        State::Duration {
            duration,
            ref times,
            ref values,
            all_time,
        } => {
            dict.set_item("duration", duration)?;
            if let Some((min, max)) = all_time {
                dict.set_item("times", PyList::new(py, times)?)?;
                dict.set_item("values", PyList::new(py, values)?)?;
                dict.set_item("all_time_min", min)?;
                dict.set_item("all_time_max", max)?;
            }
        }
    }
    Ok(dict)
}

/// The keys of a whole stream's state, in the order `state()` gives them.
const WHOLE_KEYS: [&str; 7] = ["count", "mean", "m2", "m3", "m4", "min", "max"];

/// The keys of a window's state, in the order `state()` gives them.
const WINDOW_KEYS: [&str; 4] = ["window", "values", "all_time_min", "all_time_max"];

/// The keys of a half-life summary's state, in the order `state()` gives
/// them.
const HALFLIFE_KEYS: [&str; 8] = [
    "halflife",
    "count",
    "weight",
    "weight_sq",
    "mean",
    "m2",
    "min",
    "max",
];

/// How to get a state that `from_state` accepts, for its messages.
const STATE_FIX: &str = "pass a dict that state() returned";

/// A float in a state, which may be written as an int, as JSON may.
fn state_number(dict: &Bound<'_, PyDict>, key: &str, when: &str) -> PyResult<f64> {
    let value = dict.get_item(key)?.ok_or_else(|| {
        PyValueError::new_err(format!(
            "from_state needs the key '{key}'{when}; {STATE_FIX}"
        ))
    })?;
    if value.is_instance_of::<PyBool>()
        || !(value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>())
    {
        return Err(PyTypeError::new_err(format!(
            "from_state needs '{key}' to be a float, but got {}; {STATE_FIX}",
            describe(&value)
        )));
    }
    state_float(&value, &format!("'{key}'"))
}

/// A number of a state as a float, or an error naming what it is, such as
/// `'mean'`, when it is too large for one.
fn state_float(value: &Bound<'_, PyAny>, what: &str) -> PyResult<f64> {
    value.extract().map_err(|error: PyErr| {
        let py = value.py();
        if !error.is_instance_of::<PyOverflowError>(py) {
            return error;
        }
        let ours = PyOverflowError::new_err(format!(
            "from_state needs {what} to fit in a float, at most about 1.8e308, but got \
             {}; {STATE_FIX}",
            describe(value)
        ));
        ours.set_cause(py, Some(error));
        ours
    })
}

/// Reads a state dict back, checking its keys and the type of each value.
/// The keys say the mode: a window's state has `window`.
fn state_from_dict(state: &Bound<'_, PyAny>) -> PyResult<State> {
    let dict = state.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(format!(
            "from_state takes a dict, but got {}; {STATE_FIX}",
            describe(state)
        ))
    })?;
    let (keys, mode): (&[&str], &str) = if dict.contains("window")? {
        (&WINDOW_KEYS, "a window's")
    } else if dict.contains("halflife")? {
        (&HALFLIFE_KEYS, "a half-life summary's")
    } else {
        (&WHOLE_KEYS, "a whole stream's")
    };
    for key in dict.keys() {
        let known = key
            .extract::<String>()
            .is_ok_and(|key| keys.contains(&key.as_str()));
        if !known {
            return Err(PyValueError::new_err(format!(
                "from_state got the key {}, but {mode} state has the keys {}; {STATE_FIX}",
                repr_of(&key),
                keys.join(", ")
            )));
        }
    }
    if dict.contains("window")? {
        return window_state_from_dict(dict);
    }
    let count = match dict.get_item("count")? {
        Some(count) => count_from(&count)?,
        None => {
            return Err(PyValueError::new_err(format!(
                "from_state needs the key 'count' in a whole stream's state, 'window' in \
                 a window's, or 'halflife' and 'count' in a half-life summary's; {STATE_FIX}"
            )));
        }
    };
    if let Some(halflife) = dict.get_item("halflife")? {
        let halflife = halflife_from(&halflife, "from_state", STATE_FIX)?;
        if count == 0 {
            return Ok(State::HalfLife {
                halflife,
                count: 0,
                weight: 0.0,
                weight_sq: 0.0,
                mean: 0.0,
                m2: 0.0,
                min: 0.0,
                max: 0.0,
            });
        }
        let when = " when count is above 0";
        return Ok(State::HalfLife {
            halflife,
            count,
            weight: state_number(dict, "weight", when)?,
            weight_sq: state_number(dict, "weight_sq", when)?,
            mean: state_number(dict, "mean", when)?,
            m2: state_number(dict, "m2", when)?,
            min: state_number(dict, "min", when)?,
            max: state_number(dict, "max", when)?,
        });
    }
    if count == 0 {
        return Ok(State::Whole {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            min: 0.0,
            max: 0.0,
        });
    }
    let when = " when count is above 0";
    Ok(State::Whole {
        count,
        mean: state_number(dict, "mean", when)?,
        m2: state_number(dict, "m2", when)?,
        m3: state_number(dict, "m3", when)?,
        m4: state_number(dict, "m4", when)?,
        min: state_number(dict, "min", when)?,
        max: state_number(dict, "max", when)?,
    })
}

fn window_state_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<State> {
    let size = dict
        .get_item("window")?
        .map(|size| window_from(&size, "from_state", STATE_FIX))
        .transpose()?
        .flatten()
        .ok_or_else(|| {
            PyTypeError::new_err(format!(
                "from_state needs 'window' to be an int of 1 or more, but got None; {STATE_FIX}"
            ))
        })?;
    let listed = dict.get_item("values")?.ok_or_else(|| {
        PyValueError::new_err(format!(
            "from_state needs the key 'values' in a window's state; {STATE_FIX}"
        ))
    })?;
    let list = listed.cast::<PyList>().map_err(|_| {
        PyTypeError::new_err(format!(
            "from_state needs 'values' to be a list of floats, but got {}; {STATE_FIX}",
            describe(&listed)
        ))
    })?;
    let mut values = Vec::with_capacity(list.len());
    for (index, value) in list.iter().enumerate() {
        if value.is_instance_of::<PyBool>()
            || !(value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>())
        {
            return Err(PyTypeError::new_err(format!(
                "from_state needs 'values' to hold floats, but element {index} is {}; \
                 {STATE_FIX}",
                describe(&value)
            )));
        }
        values.push(state_float(
            &value,
            &format!("element {index} of 'values'"),
        )?);
    }
    if values.is_empty() {
        return Ok(State::Window {
            size,
            values,
            all_time_min: 0.0,
            all_time_max: 0.0,
        });
    }
    let when = " when 'values' is not empty";
    Ok(State::Window {
        size,
        values,
        all_time_min: state_number(dict, "all_time_min", when)?,
        all_time_max: state_number(dict, "all_time_max", when)?,
    })
}

fn count_from(count: &Bound<'_, PyAny>) -> PyResult<u64> {
    if count.is_instance_of::<PyBool>() || !count.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(format!(
            "from_state needs 'count' to be an int, but got {}; {STATE_FIX}",
            describe(count)
        )));
    }
    if let Ok(number) = count.extract::<u64>() {
        return Ok(number);
    }
    let valid = if count.lt(0)? {
        "0 or more".to_string()
    } else {
        format!("at most {}", u64::MAX)
    };
    Err(PyValueError::new_err(format!(
        "from_state needs 'count' to be {valid}, but got {}; {STATE_FIX}",
        repr_of(count)
    )))
}

/// Reads a window size for `call`: an int of 1 or more, or None.
fn window_from(window: &Bound<'_, PyAny>, call: &str, fix: &str) -> PyResult<Option<NonZeroUsize>> {
    if window.is_none() {
        return Ok(None);
    }
    if window.is_instance_of::<PyBool>() || !window.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(format!(
            "{call} needs window to be an int, but got {}; {fix}",
            describe(window)
        )));
    }
    if let Some(size) = window.extract::<usize>().ok().and_then(NonZeroUsize::new) {
        return Ok(Some(size));
    }
    let valid = if window.lt(1)? {
        "1 or more".to_string()
    } else {
        format!("at most {}", usize::MAX)
    };
    Err(PyValueError::new_err(format!(
        "{call} needs window to be {valid}, but got {}; {fix}",
        repr_of(window)
    )))
}

/// Reads a half-life for `call`: a positive, finite number of pushes.
fn halflife_from(halflife: &Bound<'_, PyAny>, call: &str, fix: &str) -> PyResult<f64> {
    if halflife.is_instance_of::<PyBool>()
        || !(halflife.is_instance_of::<PyInt>() || halflife.is_instance_of::<PyFloat>())
    {
        return Err(PyTypeError::new_err(format!(
            "{call} needs halflife to be a number, but got {}; {fix}",
            describe(halflife)
        )));
    }
    // An int too large for a float is as unusable as an infinite one.
    let value = halflife.extract::<f64>().unwrap_or(f64::INFINITY);
    if value > 0.0 && value.is_finite() {
        Ok(value)
    } else {
        Err(PyValueError::new_err(format!(
            "{call} needs halflife to be positive and finite, but got {}; {fix}",
            repr_of(halflife)
        )))
    }
}

/// How a summary of this mode is made, as Python source.
fn mode_source(mode: Mode) -> String {
    match mode {
        Mode::Whole => String::from("RunningStats()"),
        Mode::Window(size) => format!("RunningStats(window={size})"),
        Mode::HalfLife(halflife) => format!("RunningStats(halflife={halflife:?})"),
        Mode::Duration(duration) => format!("RunningStats(duration={duration:?})"),
    }
}

/// The error for a read that the summary's mode cannot give.
fn unsupported(read: &str, mode: Mode, reason: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "{read} needs stored values, which a summary made with {} does not keep, \
         because {reason}; make it with RunningStats(window=n) to keep the last n values",
        mode_source(mode)
    ))
}

/// Wraps floats as an `array.array('d')`, which NumPy reads without
/// converting each element.
fn float_array<'py>(py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyAny>> {
    static ARRAY: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    let array = ARRAY.import(py, "array", "array")?.call1(("d",))?;
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    array.call_method1("frombytes", (PyBytes::new(py, &bytes),))?;
    Ok(array)
}

/// The error for a shape read that the half-life mode cannot give.
fn no_shape(read: &str, mode: Mode) -> PyErr {
    PyTypeError::new_err(format!(
        "{read} is not kept by a summary made with {}, because weighting by half-life \
         has no agreed definition of it; use RunningStats() for the whole stream, or \
         RunningStats(window=n) for the last n values",
        mode_source(mode)
    ))
}

/// The error for a quantile that cannot be read.
fn quantile_error(refused: QuantileError, q: f64, mode: Mode, call: &str) -> PyErr {
    match refused {
        QuantileError::NoValues => {
            unsupported(call, mode, "a quantile is read from the values themselves")
        }
        QuantileError::OutOfRange => {
            let hint = if (1.0..=100.0).contains(&q) {
                format!("; for the {q}th percentile, pass {}", q / 100.0)
            } else {
                String::new()
            };
            PyValueError::new_err(format!("{call} takes q from 0 to 1, but got {q}{hint}"))
        }
    }
}

fn bad_state(refused: BadState) -> PyErr {
    PyValueError::new_err(format!(
        "from_state cannot rebuild a summary, because {refused}; {STATE_FIX}"
    ))
}

/// A summary of a stream of numbers. The private compiled class behind
/// `aloy.structures.RunningStats`.
#[pyclass(frozen, subclass, module = "aloy.structures._core")]
pub struct RunningStats {
    stats: Mutex<core::RunningStats>,
}

impl RunningStats {
    fn wrap(stats: core::RunningStats) -> Self {
        Self {
            stats: Mutex::new(stats),
        }
    }

    /// The lock. No call panics while holding it, but a poisoned lock
    /// still holds a whole summary, since each change completes or fails
    /// before it starts.
    fn lock(&self, py: Python<'_>) -> MutexGuard<'_, core::RunningStats> {
        self.stats
            .lock_py_attached(py)
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `work` under the lock. Reads take the summary mutably too: a
    /// window keeps what it computes on reading until the next push.
    fn with<R>(&self, py: Python<'_>, work: impl FnOnce(&mut core::RunningStats) -> R) -> R {
        work(&mut self.lock(py))
    }

    /// A copy of the same class holding a copy of this summary.
    fn duplicate<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let copy = slf.get().snapshot(py);
        let made = slf.get_type().call0()?;
        *made.cast::<RunningStats>()?.get().lock(py) = copy;
        Ok(made)
    }

    /// A copy of the summary, taken under its lock and released at once.
    fn snapshot(&self, py: Python<'_>) -> core::RunningStats {
        self.lock(py).clone()
    }

    fn push_values(&self, py: Python<'_>, values: &[f64], call: &str) -> PyResult<()> {
        let mut stats = self.lock(py);
        let result = if values.len() >= DETACH_AT {
            let stats = &mut *stats;
            py.detach(|| stats.push_slice(values))
        } else {
            stats.push_slice(values)
        };
        result.map_err(|refused| not_finite(call, refused, true))
    }
}

#[pymethods]
impl RunningStats {
    #[new]
    #[pyo3(
        signature = (values=None, *, window=None, halflife=None),
        text_signature = "(values=None, *, window=None, halflife=None)"
    )]
    fn new(
        py: Python<'_>,
        values: Option<&Bound<'_, PyAny>>,
        window: Option<&Bound<'_, PyAny>>,
        halflife: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let window = window
            .map(|window| {
                window_from(
                    window,
                    "RunningStats",
                    "pass the number of values to keep, such as window=200",
                )
            })
            .transpose()?
            .flatten();
        let halflife = halflife
            .filter(|halflife| !halflife.is_none())
            .map(|halflife| {
                halflife_from(
                    halflife,
                    "RunningStats",
                    "pass the number of pushes after which a value counts half, such as \
                     halflife=10",
                )
            })
            .transpose()?;
        let mode = match (window, halflife) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "RunningStats takes one of window and halflife, not both, because a \
                     summary has one mode; keep the last n values with window=n, or weight \
                     recent values more with halflife=n",
                ));
            }
            (Some(size), None) => Some(Mode::Window(size)),
            (None, Some(halflife)) => Some(Mode::HalfLife(halflife)),
            (None, None) => None,
        };
        if let Some(other) = values.and_then(|values| values.cast::<RunningStats>().ok())
            && mode.is_none()
        {
            return Ok(Self::wrap(other.get().snapshot(py)));
        }
        let mode = mode.unwrap_or(Mode::Whole);
        let stats = Self::wrap(core::RunningStats::new(mode));
        if let Some(values) = values {
            let values = values_from(values, "RunningStats", Bulk::Push)?;
            stats.push_values(py, &values, "RunningStats")?;
        }
        Ok(stats)
    }

    /// The number of values a window keeps, or None in another mode.
    #[getter]
    fn window(&self, py: Python<'_>) -> Option<usize> {
        match self.with(py, |stats| stats.mode()) {
            Mode::Window(size) => Some(size.get()),
            Mode::Whole | Mode::HalfLife(_) | Mode::Duration(_) => None,
        }
    }

    /// The number of pushes that halves a value's weight, or None in
    /// another mode.
    #[getter]
    fn halflife(&self, py: Python<'_>) -> Option<f64> {
        match self.with(py, |stats| stats.mode()) {
            Mode::HalfLife(halflife) => Some(halflife),
            Mode::Whole | Mode::Window(_) | Mode::Duration(_) => None,
        }
    }

    /// Add a value. A value that is not finite raises ValueError and
    /// changes nothing.
    ///
    /// Cost: O(1).
    fn push(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let value = value_from(value, "push")?;
        self.lock(py)
            .push(value)
            .map_err(|refused| not_finite("push", refused, false))
    }

    /// Add many values in order, in one call: any iterable of numbers. A
    /// one-dimensional NumPy array or array.array of 32- or 64-bit floats
    /// or ints is read as one block, without converting each element. All
    /// or nothing.
    ///
    /// Cost: O(1) per value.
    fn push_many(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let values = values_from(values, "push_many", Bulk::Push)?;
        self.push_values(py, &values, "push_many")
    }

    /// The number of values summarised.
    #[getter]
    fn count(&self, py: Python<'_>) -> u64 {
        self.with(py, |stats| stats.count())
    }

    /// The sum of the values summarised: 0.0 when there are none.
    #[getter]
    fn sum(&self, py: Python<'_>) -> f64 {
        self.with(py, |stats| stats.sum())
    }

    /// The mean, or nan when there are no values.
    #[getter]
    fn mean(&self, py: Python<'_>) -> f64 {
        self.with(py, |stats| stats.mean())
    }

    /// The variance, dividing by n - 1 as statistics.variance does. nan
    /// below two values.
    #[getter]
    fn variance(&self, py: Python<'_>) -> f64 {
        self.with(py, |stats| stats.variance())
    }

    /// The standard deviation, the square root of the variance, as
    /// statistics.stdev gives it. nan below two values.
    #[getter]
    fn stdev(&self, py: Python<'_>) -> f64 {
        self.with(py, |stats| stats.stdev())
    }

    /// The smallest value summarised, or nan when there are none.
    #[getter]
    fn min(&self, py: Python<'_>) -> f64 {
        self.with(py, |stats| stats.min())
    }

    /// The largest value summarised, or nan when there are none.
    #[getter]
    fn max(&self, py: Python<'_>) -> f64 {
        self.with(py, |stats| stats.max())
    }

    /// The smallest value ever pushed, whatever the mode, or nan.
    #[getter]
    fn all_time_min(&self, py: Python<'_>) -> f64 {
        self.with(py, |stats| stats.all_time_min())
    }

    /// The largest value ever pushed, whatever the mode, or nan.
    #[getter]
    fn all_time_max(&self, py: Python<'_>) -> f64 {
        self.with(py, |stats| stats.all_time_max())
    }

    /// The standard deviation as a fraction of the mean's size:
    /// stdev / abs(mean).
    #[getter]
    fn coefficient_of_variation(&self, py: Python<'_>) -> f64 {
        self.with(py, |stats| stats.coefficient_of_variation())
    }

    /// The skewness, as scipy.stats.skew gives it by default. nan below two
    /// values and when every value is the same.
    ///
    /// Cost: O(1) for a whole stream; O(n) for a window of n values, then
    /// O(1) until the next push.
    #[getter]
    fn skewness(&self, py: Python<'_>) -> PyResult<f64> {
        let (skewness, mode) = self.with(py, |stats| (stats.skewness(), stats.mode()));
        skewness.ok_or_else(|| no_shape("skewness", mode))
    }

    /// The kurtosis, as scipy.stats.kurtosis gives it by default, so a
    /// normal distribution has 0. nan below two values and when every value
    /// is the same.
    ///
    /// Cost: as skewness.
    #[getter]
    fn kurtosis(&self, py: Python<'_>) -> PyResult<f64> {
        let (kurtosis, mode) = self.with(py, |stats| (stats.kurtosis(), stats.mode()));
        kurtosis.ok_or_else(|| no_shape("kurtosis", mode))
    }

    /// The least-squares trend of a window's values: the change per value,
    /// fitted through the whole window. nan below two values.
    ///
    /// Cost: O(n) for a window of n values, then O(1) until the next push.
    #[getter]
    fn slope(&self, py: Python<'_>) -> PyResult<f64> {
        let (slope, mode) = self.with(py, |stats| (stats.slope(), stats.mode()));
        slope
            .ok_or_else(|| unsupported("slope", mode, "a trend is fitted to the values themselves"))
    }

    /// The value below which a fraction q of a window's values lie, q
    /// running from 0 to 1, interpolated between neighbours as
    /// numpy.quantile does by default. nan for an empty window.
    ///
    /// Cost: O(n log n) for a window of n values, then O(1) until the next
    /// push.
    fn quantile(&self, py: Python<'_>, q: &Bound<'_, PyAny>) -> PyResult<f64> {
        let q = value_from(q, "quantile")?;
        let (result, mode) = self.with(py, |stats| (stats.quantile(q), stats.mode()));
        result.map_err(|refused| quantile_error(refused, q, mode, "quantile"))
    }

    /// The quantile for each fraction, in one call.
    ///
    /// Cost: as one quantile, then O(1) per fraction.
    fn quantile_many(&self, py: Python<'_>, qs: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let qs = values_from(qs, "quantile_many", Bulk::Ask("quantile"))?;
        let (results, mode) = self.with(py, |stats| {
            let results: Vec<_> = qs.iter().map(|&q| (q, stats.quantile(q))).collect();
            (results, stats.mode())
        });
        // Checked here too, so that an empty list is refused as one quantile is.
        if !matches!(mode, Mode::Window(_)) {
            return Err(quantile_error(
                QuantileError::NoValues,
                0.0,
                mode,
                "quantile_many",
            ));
        }
        results
            .into_iter()
            .map(|(q, result)| {
                result.map_err(|refused| quantile_error(refused, q, mode, "quantile_many"))
            })
            .collect()
    }

    /// The values a window holds, oldest first, as an array.array of
    /// floats, which NumPy wraps without converting each element. A copy:
    /// later pushes leave it unchanged.
    ///
    /// Cost: O(n) for a window of n values.
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (values, mode) = self.with(py, |stats| (stats.values(), stats.mode()));
        let values = values.ok_or_else(|| {
            unsupported(
                "values",
                mode,
                "it summarises its values without storing them",
            )
        })?;
        float_array(py, &values)
    }

    /// How many standard deviations value lies from the mean:
    /// (value - mean) / stdev. nan below two values. When the values
    /// summarised are all equal, stdev is 0 and that division has no
    /// answer, so it gives 0.0 for a value equal to them and inf or -inf
    /// for any other. A spike test such as abs(z) > 3 then flags the first
    /// change in a steady stream.
    ///
    /// Cost: O(1).
    fn zscore(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<f64> {
        let value = value_from(value, "zscore")?;
        Ok(self.with(py, |stats| stats.zscore(value)))
    }

    /// The z-score of each value, in one call.
    ///
    /// Cost: O(1) per value.
    fn zscore_many(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let values = values_from(values, "zscore_many", Bulk::Ask("zscore"))?;
        Ok(self.with(py, |stats| {
            values.iter().map(|&value| stats.zscore(value)).collect()
        }))
    }

    /// Add another whole-stream summary's values to this one, as if they
    /// had been pushed here, without revisiting them.
    ///
    /// Cost: O(1).
    fn merge(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        let other = other.cast::<RunningStats>().map_err(|_| {
            PyTypeError::new_err(format!(
                "merge takes another RunningStats, but got {}; to add values, use \
                 push_many",
                describe(other)
            ))
        })?;
        // Copied first, so that merging a summary into itself takes one lock.
        let theirs = other.get().snapshot(py);
        let merged = self.lock(py).merge(&theirs);
        merged.map_err(|mode| {
            // The core names the first summary that is not a whole stream,
            // the argument before this one.
            let which = if theirs.mode() == mode {
                "but got one"
            } else {
                "but was called on one"
            };
            PyTypeError::new_err(format!(
                "merge combines whole-stream summaries only, made with RunningStats(), \
                 {which} made with {}; summaries that let old values go cannot be \
                 combined meaningfully, so to summarise several streams together, push \
                 every value into one summary",
                mode_source(mode)
            ))
        })
    }

    /// Empty the summary, keeping its settings.
    ///
    /// Cost: O(1).
    fn clear(&self, py: Python<'_>) {
        self.lock(py).clear();
    }

    /// The summary as a dict of plain numbers, which JSON can store and
    /// RunningStats.from_state rebuilds.
    ///
    /// Cost: O(1), or O(n) for a window of n values.
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.with(py, |stats| stats.state());
        state_to_dict(py, &state)
    }

    /// Rebuild a summary from the dict that state() returned.
    ///
    /// Cost: O(1), or O(n) for a window of n values.
    #[classmethod]
    fn from_state<'py>(
        cls: &Bound<'py, PyType>,
        state: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        let rebuilt = core::RunningStats::from_state(state_from_dict(state)?).map_err(bad_state)?;
        let made = cls.call0()?;
        let summary = made.cast::<RunningStats>()?;
        *summary.get().lock(py) = rebuilt;
        Ok(made)
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> bool {
        if std::ptr::eq(self, other) {
            return true;
        }
        let mine = self.with(py, |stats| stats.state());
        other.with(py, |theirs| theirs.state() == mine)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let name = slf.get_type().name()?;
        let state = slf.get().with(py, |stats| stats.state());
        match &state {
            State::Whole { count: 0, .. } => return Ok(format!("{name}()")),
            State::Window { size, values, .. } if values.is_empty() => {
                return Ok(format!("{name}(window={size})"));
            }
            State::HalfLife {
                halflife, count: 0, ..
            } => {
                return Ok(format!(
                    "{name}(halflife={})",
                    PyFloat::new(py, *halflife).repr()?
                ));
            }
            _ => {}
        }
        let dict = state_to_dict(py, &state)?;
        Ok(format!("{name}.from_state({})", dict.repr()?))
    }

    /// An exact copy: a window's running sums too, which a state
    /// recomputes.
    fn __copy__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::duplicate(slf)
    }

    /// As `__copy__`: a summary holds only numbers.
    #[pyo3(signature = (memo, /))]
    fn __deepcopy__<'py>(
        slf: &Bound<'py, Self>,
        memo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = memo;
        Self::duplicate(slf)
    }

    /// How pickle rebuilds a summary: an empty one of the same class, then
    /// its state.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let state = slf.get().with(py, |stats| stats.state());
        let dict = state_to_dict(py, &state)?;
        (slf.get_type(), PyTuple::empty(py), dict).into_pyobject(py)
    }

    /// Loads the state that `__reduce__` saved into the summary it made.
    fn __setstate__(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let rebuilt = core::RunningStats::from_state(state_from_dict(state)?).map_err(bad_state)?;
        *self.lock(py) = rebuilt;
        Ok(())
    }
}
