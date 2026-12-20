//! The binding for `RunningStats`: Python numbers in, floats to the core.
//!
//! The summary holds no Python objects, so no code of the caller's runs
//! under its lock: every value is converted before the lock is taken, and
//! a call never holds two summaries' locks at once.

use std::sync::{Mutex, MutexGuard, PoisonError};

use aloy_structures_core::running_stats::{self as core, BadState, NotFinite, State};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString, PyTuple, PyType};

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

/// Reads a block of numbers in one copy, without converting each element,
/// if the object exposes one through the buffer protocol.
fn values_from_buffer(object: &Bound<'_, PyAny>) -> Option<Vec<f64>> {
    let py = object.py();
    if let Ok(buffer) = PyBuffer::<f64>::get(object) {
        return buffer.to_vec(py).ok();
    }
    if let Ok(buffer) = PyBuffer::<f32>::get(object) {
        return buffer
            .to_vec(py)
            .ok()
            .map(|values| values.into_iter().map(f64::from).collect());
    }
    if let Ok(buffer) = PyBuffer::<i64>::get(object) {
        return buffer
            .to_vec(py)
            .ok()
            .map(|values| values.into_iter().map(|value| value as f64).collect());
    }
    if let Ok(buffer) = PyBuffer::<i32>::get(object) {
        return buffer
            .to_vec(py)
            .ok()
            .map(|values| values.into_iter().map(f64::from).collect());
    }
    None
}

/// Reads the values a bulk call was given: a buffer of numbers, a window's
/// stored values, or any iterable of numbers.
fn values_from(object: &Bound<'_, PyAny>, call: &str) -> PyResult<Vec<f64>> {
    if object.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "{call} takes an iterable of numbers, but got one str, {}; convert the \
             text to numbers first",
            describe(object)
        )));
    }
    if let Ok(other) = object.cast::<RunningStats>() {
        return Err(PyTypeError::new_err(format!(
            "{call} takes numbers, but got a RunningStats, which keeps no values to \
             push; combine whole-stream summaries with merge, as in total.merge({})",
            other.repr()?
        )));
    }
    if let Some(values) = values_from_buffer(object) {
        return Ok(values);
    }
    let iterator = object.try_iter().map_err(|_| {
        let hint = if value_from(object, call).is_ok() {
            format!("; to add one number, call push({})", repr_of(object))
        } else {
            String::new()
        };
        PyTypeError::new_err(format!(
            "{call} takes an iterable of numbers, but got {}{hint}",
            describe(object)
        ))
    })?;
    let mut values = Vec::with_capacity(object.len().unwrap_or(0));
    for (index, element) in iterator.enumerate() {
        let element = element?;
        let value = value_from(&element, call).map_err(|error| {
            if error.is_instance_of::<PyTypeError>(object.py()) {
                PyTypeError::new_err(format!(
                    "{call} takes numbers, but element {index} is {}; nothing was pushed",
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
    }
    Ok(dict)
}

/// The keys of a whole stream's state, in the order `state()` gives them.
const WHOLE_KEYS: [&str; 7] = ["count", "mean", "m2", "m3", "m4", "min", "max"];

/// How to get a state that `from_state` accepts, for its messages.
const STATE_FIX: &str = "pass a dict that state() returned";

/// Reads a state dict back, checking its keys and the type of each value.
fn state_from_dict(state: &Bound<'_, PyAny>) -> PyResult<State> {
    let dict = state.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(format!(
            "from_state takes a dict, but got {}; {STATE_FIX}",
            describe(state)
        ))
    })?;
    for key in dict.keys() {
        let known = key
            .extract::<String>()
            .is_ok_and(|key| WHOLE_KEYS.contains(&key.as_str()));
        if !known {
            return Err(PyValueError::new_err(format!(
                "from_state got the key {}, but a state's keys are {}; {STATE_FIX}",
                repr_of(&key),
                WHOLE_KEYS.join(", ")
            )));
        }
    }
    let count = match dict.get_item("count")? {
        Some(count) => count_from(&count)?,
        None => {
            return Err(PyValueError::new_err(format!(
                "from_state needs the key 'count', which every state has; {STATE_FIX}"
            )));
        }
    };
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
    let number = |key: &str| -> PyResult<f64> {
        let value = dict.get_item(key)?.ok_or_else(|| {
            PyValueError::new_err(format!(
                "from_state needs the key '{key}' when count is above 0; {STATE_FIX}"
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
        value.extract()
    };
    Ok(State::Whole {
        count,
        mean: number("mean")?,
        m2: number("m2")?,
        m3: number("m3")?,
        m4: number("m4")?,
        min: number("min")?,
        max: number("max")?,
    })
}

fn count_from(count: &Bound<'_, PyAny>) -> PyResult<u64> {
    if count.is_instance_of::<PyBool>() || !count.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(format!(
            "from_state needs 'count' to be an int, but got {}; {STATE_FIX}",
            describe(count)
        )));
    }
    count.extract::<u64>().map_err(|_| {
        PyValueError::new_err(format!(
            "from_state needs 'count' to be 0 or more, but got {}; {STATE_FIX}",
            repr_of(count)
        ))
    })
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

    fn read<R>(&self, py: Python<'_>, read: impl FnOnce(&core::RunningStats) -> R) -> R {
        read(&self.lock(py))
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
    #[pyo3(signature = (values=None), text_signature = "(values=None)")]
    fn new(py: Python<'_>, values: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(values) = values else {
            return Ok(Self::wrap(core::RunningStats::whole()));
        };
        if let Ok(other) = values.cast::<RunningStats>() {
            return Ok(Self::wrap(other.get().snapshot(py)));
        }
        let values = values_from(values, "RunningStats")?;
        let stats = Self::wrap(core::RunningStats::whole());
        stats.push_values(py, &values, "RunningStats")?;
        Ok(stats)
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
    /// NumPy array or an array.array of numbers is read as one block,
    /// without converting each element. All or nothing.
    ///
    /// Cost: O(1) per value.
    fn push_many(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let values = values_from(values, "push_many")?;
        self.push_values(py, &values, "push_many")
    }

    /// The number of values summarised.
    #[getter]
    fn count(&self, py: Python<'_>) -> u64 {
        self.read(py, core::RunningStats::count)
    }

    /// The sum of the values summarised: 0.0 when there are none.
    #[getter]
    fn sum(&self, py: Python<'_>) -> f64 {
        self.read(py, core::RunningStats::sum)
    }

    /// The mean, or nan when there are no values.
    #[getter]
    fn mean(&self, py: Python<'_>) -> f64 {
        self.read(py, core::RunningStats::mean)
    }

    /// The variance, dividing by n - 1 as statistics.variance does. nan
    /// below two values.
    #[getter]
    fn variance(&self, py: Python<'_>) -> f64 {
        self.read(py, core::RunningStats::variance)
    }

    /// The standard deviation, the square root of the variance, as
    /// statistics.stdev gives it. nan below two values.
    #[getter]
    fn stdev(&self, py: Python<'_>) -> f64 {
        self.read(py, core::RunningStats::stdev)
    }

    /// The smallest value summarised, or nan when there are none.
    #[getter]
    fn min(&self, py: Python<'_>) -> f64 {
        self.read(py, core::RunningStats::min)
    }

    /// The largest value summarised, or nan when there are none.
    #[getter]
    fn max(&self, py: Python<'_>) -> f64 {
        self.read(py, core::RunningStats::max)
    }

    /// The smallest value ever pushed, whatever the mode, or nan.
    #[getter]
    fn all_time_min(&self, py: Python<'_>) -> f64 {
        self.read(py, core::RunningStats::all_time_min)
    }

    /// The largest value ever pushed, whatever the mode, or nan.
    #[getter]
    fn all_time_max(&self, py: Python<'_>) -> f64 {
        self.read(py, core::RunningStats::all_time_max)
    }

    /// The standard deviation as a fraction of the mean's size:
    /// stdev / abs(mean).
    #[getter]
    fn coefficient_of_variation(&self, py: Python<'_>) -> f64 {
        self.read(py, core::RunningStats::coefficient_of_variation)
    }

    /// The skewness, as scipy.stats.skew gives it by default. nan below two
    /// values and when every value is the same.
    #[getter]
    fn skewness(&self, py: Python<'_>) -> f64 {
        self.read(py, |stats| stats.skewness().unwrap_or(f64::NAN))
    }

    /// The kurtosis, as scipy.stats.kurtosis gives it by default, so a
    /// normal distribution has 0. nan below two values and when every value
    /// is the same.
    #[getter]
    fn kurtosis(&self, py: Python<'_>) -> f64 {
        self.read(py, |stats| stats.kurtosis().unwrap_or(f64::NAN))
    }

    /// How many standard deviations value lies from the mean. nan below two
    /// values. When every value so far is the same, 0.0 for that value and
    /// an infinity for any other, so abs(z) > 3 still catches a departure.
    ///
    /// Cost: O(1).
    fn zscore(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<f64> {
        let value = value_from(value, "zscore")?;
        Ok(self.read(py, |stats| stats.zscore(value)))
    }

    /// The z-score of each value, in one call.
    ///
    /// Cost: O(1) per value.
    fn zscore_many(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let values = values_from(values, "zscore_many")?;
        Ok(self.read(py, |stats| {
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
        merged.map_err(|_| {
            PyTypeError::new_err(
                "merge combines whole-stream summaries only, made with RunningStats(), \
                 because two windows cannot be combined meaningfully",
            )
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
    /// Cost: O(1).
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.read(py, core::RunningStats::state);
        state_to_dict(py, &state)
    }

    /// Rebuild a summary from the dict that state() returned.
    ///
    /// Cost: O(1).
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
        let mine = self.read(py, core::RunningStats::state);
        other.read(py, |theirs| theirs.state() == mine)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let name = slf.get_type().name()?;
        let state = slf.get().read(py, core::RunningStats::state);
        if matches!(state, State::Whole { count: 0, .. }) {
            return Ok(format!("{name}()"));
        }
        let dict = state_to_dict(py, &state)?;
        Ok(format!("{name}.from_state({})", dict.repr()?))
    }

    /// How pickle and copy rebuild a summary: an empty one of the same
    /// class, then its state.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let state = slf.get().read(py, core::RunningStats::state);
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
