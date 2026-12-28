//! The binding for `RunningStats`: Python numbers in, floats to the core.
//!
//! The summary holds no Python objects, so no code of the caller's runs
//! under its lock: every value is converted, and the clock is read, before
//! the lock is taken, and a call never holds two summaries' locks at once.
//!
//! The core's time window takes its times from its caller. Here that is
//! this binding, which reads `time.monotonic()` for a window timed by the
//! clock, and lets go what is too old before each of its reads.

use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, MutexGuard, PoisonError};

use std::num::NonZeroUsize;

use aloy_structures_core::running_stats::{
    self as core, BadState, Mode, NotFinite, QuantileError, State, TimeError,
};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PyModule, PyString, PyTuple,
    PyType,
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

/// How a time window's values are timed. Its first push decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Timing {
    /// Not a time window, so its values have no times.
    Untimed,
    /// A time window that has taken no value since it was made or cleared.
    Undecided,
    /// By `time.monotonic()`, read at each push.
    Clock,
    /// By the `time` given with each push.
    Caller,
}

impl Timing {
    /// The timing of a summary that has taken no value.
    fn of_empty(stats: &core::RunningStats) -> Self {
        match stats.mode() {
            Mode::Duration(_) => Self::Undecided,
            Mode::Whole | Mode::Window(_) | Mode::HalfLife(_) => Self::Untimed,
        }
    }

    /// How a state names it.
    fn name(self) -> Option<&'static str> {
        match self {
            Self::Clock => Some("clock"),
            Self::Caller => Some("caller"),
            Self::Untimed | Self::Undecided => None,
        }
    }
}

/// The error for a push that gives a time, or none, to a time window whose
/// values are timed the other way: the two scales share no zero. `given` is
/// the time as the caller wrote it, if there was one.
fn mixed(call: &str, given: Option<&str>) -> PyErr {
    let why = match given {
        Some(given) => format!(
            "{call} got {given}, but this summary's values are timed by the clock, since \
             the first came without a time; give every push a time or none"
        ),
        None => format!(
            "{call} needs a time for each value here, because the clock does not time this \
             summary: its values were pushed with times of their own, or it is a \
             snapshot(), whose times are readings of time.monotonic(); give every push a \
             time on the same scale"
        ),
    };
    PyValueError::new_err(format!("{why}, or clear() the summary to start again"))
}

/// Seconds on the clock: `time.monotonic()`, looked up at each call so that
/// a test can put its own clock in its place.
fn clock_now(py: Python<'_>) -> PyResult<f64> {
    static TIME: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
    let time = TIME.get_or_try_init(py, || py.import("time").map(Bound::unbind))?;
    let reading = time.bind(py).call_method0(pyo3::intern!(py, "monotonic"))?;
    match reading.extract::<f64>() {
        Ok(now) if now.is_finite() => Ok(now),
        _ => Err(PyTypeError::new_err(format!(
            "a time window timed by the clock needs time.monotonic() to return seconds \
             as a finite float, but it returned {}; a clock put in its place for a test \
             must do the same",
            describe(&reading)
        ))),
    }
}

/// What to pass for a date or a length of time, for every message that
/// refuses one as a time.
const TIME_FIX: &str = "for a datetime pass its timestamp(), for a timedelta its \
     total_seconds(), and for NumPy's dates subtract a start and divide by \
     np.timedelta64(1, 's')";

/// Whether this is a NumPy date or length of time. One counted in
/// nanoseconds, as pandas counts them, converts to a float of that many
/// nanoseconds without complaint, where every other unit is refused.
fn is_numpy_time(object: &Bound<'_, PyAny>) -> bool {
    if object.is_instance_of::<PyFloat>() || object.is_instance_of::<PyInt>() {
        return false;
    }
    let class = object.get_type();
    class
        .name()
        .is_ok_and(|name| name == "datetime64" || name == "timedelta64")
        && class.module().is_ok_and(|module| module == "numpy")
}

/// Converts a time to a float, if it is a number of seconds.
fn seconds_from(object: &Bound<'_, PyAny>) -> PyResult<f64> {
    if is_numpy_time(object) {
        return Err(PyTypeError::new_err("not a number of seconds"));
    }
    object.extract::<f64>()
}

/// Converts the `time` of one value for `call`, or explains why it cannot
/// be one.
fn time_from(object: &Bound<'_, PyAny>, call: &str) -> PyResult<f64> {
    seconds_from(object).map_err(|error| {
        if error.is_instance_of::<PyOverflowError>(object.py()) {
            PyOverflowError::new_err(format!(
                "{call} takes a time that fits in a float, at most about 1.8e308, but got \
                 {}; count the seconds from a later start",
                describe(object)
            ))
        } else {
            PyTypeError::new_err(format!(
                "{call} takes time as a number of seconds, as time.monotonic() gives, but \
                 got {}; {TIME_FIX}",
                describe(object)
            ))
        }
    })
}

/// The error for values pushed with times that the core refused. `mode` is
/// the summary's, and `bulk` says whether many were pushed.
fn time_error(call: &str, refused: TimeError, mode: Mode, bulk: bool) -> PyErr {
    let nothing = if bulk { "; nothing was pushed" } else { "" };
    match refused {
        TimeError::Value(refused) => not_finite(call, refused, bulk),
        TimeError::NoTimes(_) => PyTypeError::new_err(format!(
            "{call} takes {} only in a time window, but this summary was made with {}; \
             leave {} out, or make the summary with RunningStats(duration=s) to keep \
             the last s seconds",
            if bulk { "times" } else { "time" },
            mode_source(mode),
            if bulk { "them" } else { "it" }
        )),
        TimeError::Lengths(values, times) => PyValueError::new_err(format!(
            "{call} takes one time for each value, but values holds {values} and times \
             holds {times}{nothing}"
        )),
        TimeError::NotFinite(index, time) => {
            let place = if bulk {
                format!("the time {} at index {index}", float_source(time))
            } else {
                format!("time={}", float_source(time))
            };
            PyValueError::new_err(format!(
                "{call} cannot take {place}, because a time window lets values go by \
                 their times{nothing}; give the seconds at which the value was read"
            ))
        }
        TimeError::WentBack(index, time, after) if bulk => {
            let before = if index == 0 {
                "the newest value's"
            } else {
                "the time before it"
            };
            PyValueError::new_err(format!(
                "{call} takes times that never go backwards, but the time at index \
                 {index} is {time:?}, earlier than {before}, {after:?}{nothing}; sort the \
                 values by time first"
            ))
        }
        TimeError::WentBack(_, time, after) => PyValueError::new_err(format!(
            "{call} takes a time no earlier than the newest value's, {after:?}, but got \
             time={time:?}; push values in time order, sorting them first if they can \
             arrive late"
        )),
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
    /// Times the values that the call adds.
    Times,
}

/// The error for element `index` of a bulk call, which `value_from` refused
/// with `error`. Out of line, because it slowed the loop over the elements.
#[cold]
#[inline(never)]
fn element_error(
    element: &Bound<'_, PyAny>,
    call: &str,
    bulk: Bulk,
    index: usize,
    error: PyErr,
) -> PyErr {
    let py = element.py();
    let (each, one) = match bulk {
        Bulk::Push | Bulk::Ask(_) => ("numbers", "element"),
        Bulk::Times => ("times as numbers of seconds", "time"),
    };
    let outcome = match bulk {
        Bulk::Push | Bulk::Times => "; nothing was pushed",
        Bulk::Ask(_) => "",
    };
    if error.is_instance_of::<PyTypeError>(py) {
        let fix = match bulk {
            Bulk::Push | Bulk::Ask(_) => String::new(),
            Bulk::Times => format!("; {TIME_FIX}"),
        };
        PyTypeError::new_err(format!(
            "{call} takes {each}, but {one} {index} is {}{outcome}{fix}",
            describe(element)
        ))
    } else if error.is_instance_of::<PyOverflowError>(py) {
        PyOverflowError::new_err(format!(
            "{call} takes {each} that fit in a float, at most about 1.8e308, but {one} \
             {index} is {}{outcome}",
            describe(element)
        ))
    } else {
        error
    }
}

/// Reads the values a bulk call was given: a buffer of numbers, a window's
/// stored values when it pushes them, or any iterable of numbers.
fn values_from(object: &Bound<'_, PyAny>, call: &str, bulk: Bulk) -> PyResult<Vec<f64>> {
    let many = match bulk {
        Bulk::Push | Bulk::Ask(_) => "an iterable of numbers",
        Bulk::Times => "times as an iterable of numbers",
    };
    if object.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "{call} takes {many}, but got one str, {}; convert the \
             text to numbers first",
            describe(object)
        )));
    }
    // Iterating bytes gives the codes of its characters, so text read in
    // binary mode would be summarised as numbers without complaint.
    if object.is_instance_of::<PyBytes>() || object.is_instance_of::<PyByteArray>() {
        return Err(PyTypeError::new_err(format!(
            "{call} takes {many}, but got {}, whose elements are \
             character codes; decode and convert the text to numbers first, or pass \
             list(data) if the codes are the numbers you mean",
            describe(object)
        )));
    }
    if let (Bulk::Push, Ok(other)) = (bulk, object.cast::<RunningStats>()) {
        let (values, mode) = other
            .get()
            .with(object.py(), |stats| (stats.values(), stats.mode()))?;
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
            (Bulk::Times, Ok(_)) => format!(
                "; to add one value at that time, call push(value, time={})",
                repr_of(object)
            ),
            (_, Err(_)) => String::new(),
        };
        PyTypeError::new_err(format!(
            "{call} takes {many}, but got {}{hint}",
            describe(object)
        ))
    })?;
    let mut values = Vec::with_capacity(object.len().unwrap_or(0));
    for (index, element) in iterator.enumerate() {
        let element = element?;
        let value = match bulk {
            Bulk::Push | Bulk::Ask(_) => value_from(&element, call),
            Bulk::Times => seconds_from(&element),
        }
        .map_err(|error| element_error(&element, call, bulk, index, error))?;
        values.push(value);
    }
    Ok(values)
}

/// The Python dict of a summary's state. An empty summary gives only its
/// settings and its count, since its other numbers mean nothing. A time
/// window that has been pushed to says how it is timed.
fn state_to_dict<'py>(
    py: Python<'py>,
    state: &State,
    timing: Timing,
) -> PyResult<Bound<'py, PyDict>> {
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
            if let (Some((min, max)), Some(timed_by)) = (all_time, timing.name()) {
                dict.set_item("times", PyList::new(py, times)?)?;
                dict.set_item("values", PyList::new(py, values)?)?;
                dict.set_item("all_time_min", min)?;
                dict.set_item("all_time_max", max)?;
                dict.set_item("timed_by", timed_by)?;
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

/// The keys of a time window's state, in the order `state()` gives them.
const DURATION_KEYS: [&str; 6] = [
    "duration",
    "times",
    "values",
    "all_time_min",
    "all_time_max",
    "timed_by",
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
/// The keys say the mode: a window's state has `window`, and a time
/// window's has `duration`.
fn state_from_dict(state: &Bound<'_, PyAny>) -> PyResult<Held> {
    let dict = state.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(format!(
            "from_state takes a dict, but got {}; {STATE_FIX}",
            describe(state)
        ))
    })?;
    let (state, timing) = numbers_from_dict(dict)?;
    let stats = core::RunningStats::from_state(state).map_err(bad_state)?;
    let timing = timing.unwrap_or_else(|| Timing::of_empty(&stats));
    Ok(Held { stats, timing })
}

/// The numbers of a state dict, and how a time window that has been pushed
/// to is timed.
fn numbers_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<(State, Option<Timing>)> {
    let (keys, mode): (&[&str], &str) = if dict.contains("window")? {
        (&WINDOW_KEYS, "a window's")
    } else if dict.contains("duration")? {
        (&DURATION_KEYS, "a time window's")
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
        return Ok((window_state_from_dict(dict)?, None));
    }
    if dict.contains("duration")? {
        return duration_state_from_dict(dict);
    }
    let count = match dict.get_item("count")? {
        Some(count) => count_from(&count)?,
        None => {
            return Err(PyValueError::new_err(format!(
                "from_state needs the key 'count' in a whole stream's state, 'window' in \
                 a window's, 'duration' in a time window's, or 'halflife' and 'count' in a \
                 half-life summary's; {STATE_FIX}"
            )));
        }
    };
    if let Some(halflife) = dict.get_item("halflife")? {
        let halflife = halflife_from(&halflife, "from_state", STATE_FIX)?;
        if count == 0 {
            let state = State::HalfLife {
                halflife,
                count: 0,
                weight: 0.0,
                weight_sq: 0.0,
                mean: 0.0,
                m2: 0.0,
                min: 0.0,
                max: 0.0,
            };
            return Ok((state, None));
        }
        let when = " when count is above 0";
        let state = State::HalfLife {
            halflife,
            count,
            weight: state_number(dict, "weight", when)?,
            weight_sq: state_number(dict, "weight_sq", when)?,
            mean: state_number(dict, "mean", when)?,
            m2: state_number(dict, "m2", when)?,
            min: state_number(dict, "min", when)?,
            max: state_number(dict, "max", when)?,
        };
        return Ok((state, None));
    }
    if count == 0 {
        let state = State::Whole {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            min: 0.0,
            max: 0.0,
        };
        return Ok((state, None));
    }
    let when = " when count is above 0";
    let state = State::Whole {
        count,
        mean: state_number(dict, "mean", when)?,
        m2: state_number(dict, "m2", when)?,
        m3: state_number(dict, "m3", when)?,
        m4: state_number(dict, "m4", when)?,
        min: state_number(dict, "min", when)?,
        max: state_number(dict, "max", when)?,
    };
    Ok((state, None))
}

/// The floats under `key` of the state of `whose`, such as `a window's`.
fn state_list(dict: &Bound<'_, PyDict>, key: &str, whose: &str) -> PyResult<Vec<f64>> {
    let listed = dict.get_item(key)?.ok_or_else(|| {
        PyValueError::new_err(format!(
            "from_state needs the key '{key}' in {whose} state; {STATE_FIX}"
        ))
    })?;
    let list = listed.cast::<PyList>().map_err(|_| {
        PyTypeError::new_err(format!(
            "from_state needs '{key}' to be a list of floats, but got {}; {STATE_FIX}",
            describe(&listed)
        ))
    })?;
    let mut numbers = Vec::with_capacity(list.len());
    for (index, number) in list.iter().enumerate() {
        if number.is_instance_of::<PyBool>()
            || !(number.is_instance_of::<PyFloat>() || number.is_instance_of::<PyInt>())
        {
            return Err(PyTypeError::new_err(format!(
                "from_state needs '{key}' to hold floats, but element {index} is {}; \
                 {STATE_FIX}",
                describe(&number)
            )));
        }
        numbers.push(state_float(
            &number,
            &format!("element {index} of '{key}'"),
        )?);
    }
    Ok(numbers)
}

/// A time window's state. One that was never pushed to has only its
/// `duration`; any other has every key, `timed_by` among them.
fn duration_state_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<(State, Option<Timing>)> {
    let given = dict.get_item("duration")?.ok_or_else(|| {
        PyValueError::new_err(format!(
            "from_state needs the key 'duration' in a time window's state; {STATE_FIX}"
        ))
    })?;
    let duration = duration_from(&given, "from_state", STATE_FIX)?;
    if dict.len() == 1 {
        let state = State::Duration {
            duration,
            times: Vec::new(),
            values: Vec::new(),
            all_time: None,
        };
        return Ok((state, None));
    }
    let whose = "a time window's";
    let times = state_list(dict, "times", whose)?;
    let values = state_list(dict, "values", whose)?;
    let when = " in the state of a time window that has been pushed to";
    let all_time = (
        state_number(dict, "all_time_min", when)?,
        state_number(dict, "all_time_max", when)?,
    );
    let timed_by = dict.get_item("timed_by")?.ok_or_else(|| {
        PyValueError::new_err(format!(
            "from_state needs the key 'timed_by'{when}; {STATE_FIX}"
        ))
    })?;
    let timing = match timed_by.extract::<String>().as_deref() {
        Ok("clock") => Timing::Clock,
        Ok("caller") => Timing::Caller,
        _ => {
            return Err(PyValueError::new_err(format!(
                "from_state needs 'timed_by' to be 'clock' or 'caller', but got {}; {STATE_FIX}",
                describe(&timed_by)
            )));
        }
    };
    let state = State::Duration {
        duration,
        times,
        values,
        all_time: Some(all_time),
    };
    Ok((state, Some(timing)))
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
    let values = state_list(dict, "values", "a window's")?;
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

/// Reads a duration for `call`: a positive, finite number of seconds.
fn duration_from(duration: &Bound<'_, PyAny>, call: &str, fix: &str) -> PyResult<f64> {
    if duration.is_instance_of::<PyBool>()
        || !(duration.is_instance_of::<PyInt>() || duration.is_instance_of::<PyFloat>())
    {
        return Err(PyTypeError::new_err(format!(
            "{call} needs duration to be a number of seconds, but got {}; {fix}",
            describe(duration)
        )));
    }
    // An int too large for a float is as unusable as an infinite one.
    let value = duration.extract::<f64>().unwrap_or(f64::INFINITY);
    if value > 0.0 && value.is_finite() {
        Ok(value)
    } else {
        Err(PyValueError::new_err(format!(
            "{call} needs duration to be positive and finite, but got {}; {fix}",
            repr_of(duration)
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
         because {reason}; make it with RunningStats(window=n) to keep the last n values, \
         or RunningStats(duration=s) to keep those of the last s seconds",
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

/// What the lock guards: the summary, and how its values are timed.
#[derive(Clone)]
struct Held {
    stats: core::RunningStats,
    timing: Timing,
}

impl Held {
    fn new(stats: core::RunningStats) -> Self {
        let timing = Timing::of_empty(&stats);
        Self { stats, timing }
    }

    /// Whether this is a time window whose values are timed the other way.
    fn timed_otherwise(&self, timing: Timing) -> bool {
        matches!(self.timing, Timing::Clock | Timing::Caller) && self.timing != timing
    }

    /// The time of a value pushed when the clock read `now`. Two threads
    /// can read the clock out of order, so the later push takes the newest
    /// value's time.
    fn clock_time(&self, now: f64) -> f64 {
        self.stats
            .newest_time()
            .map_or(now, |newest| newest.max(now))
    }
}

impl Deref for Held {
    type Target = core::RunningStats;

    fn deref(&self) -> &core::RunningStats {
        &self.stats
    }
}

impl DerefMut for Held {
    fn deref_mut(&mut self) -> &mut core::RunningStats {
        &mut self.stats
    }
}

/// A summary of a stream of numbers. The private compiled class behind
/// `aloy.structures.RunningStats`.
#[pyclass(frozen, subclass, module = "aloy.structures._core")]
pub struct RunningStats {
    stats: Mutex<Held>,
}

impl RunningStats {
    fn wrap(held: Held) -> Self {
        Self {
            stats: Mutex::new(held),
        }
    }

    /// The lock. No call panics while holding it, but a poisoned lock
    /// still holds a whole summary, since each change completes or fails
    /// before it starts.
    fn lock(&self, py: Python<'_>) -> MutexGuard<'_, Held> {
        self.stats
            .lock_py_attached(py)
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `work` under the lock, on the summary as it stands now: a time
    /// window timed by the clock first lets go the values that are too
    /// old. Reads take the summary mutably too: a window keeps what it
    /// computes on reading until its values change.
    #[inline]
    fn with_held<R>(&self, py: Python<'_>, work: impl FnOnce(&mut Held) -> R) -> PyResult<R> {
        let mut held = self.lock(py);
        if held.timing != Timing::Clock {
            return Ok(work(&mut held));
        }
        drop(held);
        Ok(self.with_held_as_of(py, clock_now(py)?, work))
    }

    /// `with_held` for a time window timed by the clock, which read `now`.
    #[inline(never)]
    fn with_held_as_of<R>(&self, py: Python<'_>, now: f64, work: impl FnOnce(&mut Held) -> R) -> R {
        let mut held = self.lock(py);
        // Another thread can have changed how it is timed since.
        if held.timing == Timing::Clock {
            held.stats.expire(now);
        }
        work(&mut held)
    }

    /// As `with_held`, for work that needs only the summary.
    fn with<R>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&mut core::RunningStats) -> R,
    ) -> PyResult<R> {
        self.with_held(py, |held| work(&mut held.stats))
    }

    /// A summary of the same class as `slf`, holding `held`.
    fn alike<'py>(slf: &Bound<'py, Self>, held: Held) -> PyResult<Bound<'py, PyAny>> {
        let made = slf.get_type().call0()?;
        *made.cast::<RunningStats>()?.get().lock(slf.py()) = held;
        Ok(made)
    }

    /// A copy of the summary, taken under its lock and released at once.
    fn copied(&self, py: Python<'_>) -> Held {
        self.lock(py).clone()
    }

    /// Adds values, each at its time if `times` gives them, or all at the
    /// clock's reading in a time window that is timed by it.
    #[inline]
    fn push_values(
        &self,
        py: Python<'_>,
        values: &[f64],
        times: Option<&[f64]>,
        call: &str,
    ) -> PyResult<()> {
        // Without times, every mode but the time window ends here.
        if times.is_none() {
            let mut held = self.lock(py);
            if held.timing == Timing::Untimed {
                let stats = &mut held.stats;
                let result = if values.len() >= DETACH_AT {
                    py.detach(|| stats.push_slice(values))
                } else {
                    stats.push_slice(values)
                };
                return result.map_err(|refused| not_finite(call, refused, true));
            }
        }
        self.push_timed_values(py, values, times, call)
    }

    /// `push_values` for a time window, or for any summary given times.
    #[inline(never)]
    fn push_timed_values(
        &self,
        py: Python<'_>,
        values: &[f64],
        times: Option<&[f64]>,
        call: &str,
    ) -> PyResult<()> {
        let mut stamped = Vec::new();
        let timing = match times {
            Some(_) => Timing::Caller,
            None => {
                stamped = vec![clock_now(py)?; values.len()];
                Timing::Clock
            }
        };
        let mut held = self.lock(py);
        if held.timed_otherwise(timing) {
            return Err(mixed(call, times.map(|_| "times")));
        }
        let times = times.unwrap_or_else(|| {
            if let Some(&now) = stamped.first() {
                stamped.fill(held.clock_time(now));
            }
            &stamped
        });
        let mode = held.stats.mode();
        let stats = &mut held.stats;
        let result = if values.len() >= DETACH_AT {
            py.detach(|| stats.push_slice_at(values, times))
        } else {
            stats.push_slice_at(values, times)
        };
        result.map_err(|refused| time_error(call, refused, mode, true))?;
        if !values.is_empty() {
            held.timing = timing;
        }
        Ok(())
    }

    /// `push` for a time window, or for any summary given a time.
    #[inline(never)]
    fn push_timed(
        &self,
        py: Python<'_>,
        value: f64,
        given: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (time, timing) = match given {
            Some(given) => (time_from(given, "push")?, Timing::Caller),
            None => (clock_now(py)?, Timing::Clock),
        };
        let mut held = self.lock(py);
        if held.timed_otherwise(timing) {
            // Printing what was given can run the caller's code.
            drop(held);
            let given = given.map(|given| format!("time={}", repr_of(given)));
            return Err(mixed("push", given.as_deref()));
        }
        let time = match timing {
            Timing::Clock => held.clock_time(time),
            _ => time,
        };
        let mode = held.stats.mode();
        held.stats
            .push_at(value, time)
            .map_err(|refused| time_error("push", refused, mode, false))?;
        held.timing = timing;
        Ok(())
    }
}

#[pymethods]
impl RunningStats {
    #[new]
    #[pyo3(
        signature = (values=None, *, window=None, duration=None, halflife=None),
        text_signature = "(values=None, *, window=None, duration=None, halflife=None)"
    )]
    fn new(
        py: Python<'_>,
        values: Option<&Bound<'_, PyAny>>,
        window: Option<&Bound<'_, PyAny>>,
        duration: Option<&Bound<'_, PyAny>>,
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
        let duration = duration
            .filter(|duration| !duration.is_none())
            .map(|duration| {
                duration_from(
                    duration,
                    "RunningStats",
                    "pass the seconds a value stays, such as duration=60.0, and for a \
                     timedelta its total_seconds()",
                )
            })
            .transpose()?;
        let given: Vec<&str> = [
            window.map(|_| "window"),
            duration.map(|_| "duration"),
            halflife.map(|_| "halflife"),
        ]
        .into_iter()
        .flatten()
        .collect();
        if given.len() > 1 {
            return Err(PyValueError::new_err(format!(
                "RunningStats takes one of window, duration and halflife, but got {}, and \
                 a summary has one mode; keep the last n values with window=n, the last s \
                 seconds with duration=s, or weight recent values more with halflife=n",
                given.join(" and ")
            )));
        }
        let mode = match (window, duration, halflife) {
            (Some(size), _, _) => Some(Mode::Window(size)),
            (_, Some(duration), _) => Some(Mode::Duration(duration)),
            (_, _, Some(halflife)) => Some(Mode::HalfLife(halflife)),
            (None, None, None) => None,
        };
        if let Some(other) = values.and_then(|values| values.cast::<RunningStats>().ok())
            && mode.is_none()
        {
            return Ok(Self::wrap(other.get().copied(py)));
        }
        let mode = mode.unwrap_or(Mode::Whole);
        let stats = Self::wrap(Held::new(core::RunningStats::new(mode)));
        if let Some(values) = values {
            let values = values_from(values, "RunningStats", Bulk::Push)?;
            stats.push_values(py, &values, None, "RunningStats")?;
        }
        Ok(stats)
    }

    /// The number of values a window keeps, or None in another mode.
    #[getter]
    fn window(&self, py: Python<'_>) -> Option<usize> {
        match self.lock(py).mode() {
            Mode::Window(size) => Some(size.get()),
            Mode::Whole | Mode::HalfLife(_) | Mode::Duration(_) => None,
        }
    }

    /// The seconds a time window keeps a value, or None in another mode.
    #[getter]
    fn duration(&self, py: Python<'_>) -> Option<f64> {
        match self.lock(py).mode() {
            Mode::Duration(duration) => Some(duration),
            Mode::Whole | Mode::Window(_) | Mode::HalfLife(_) => None,
        }
    }

    /// The number of pushes that halves a value's weight, or None in
    /// another mode.
    #[getter]
    fn halflife(&self, py: Python<'_>) -> Option<f64> {
        match self.lock(py).mode() {
            Mode::HalfLife(halflife) => Some(halflife),
            Mode::Whole | Mode::Window(_) | Mode::Duration(_) => None,
        }
    }

    /// Add a value. A value that is not finite raises ValueError and
    /// changes nothing.
    ///
    /// A time window stamps the value with time.monotonic(), or with time,
    /// in seconds on any scale, if that is given. Its first push decides
    /// which, and a later push that does otherwise raises ValueError, as
    /// does a time earlier than the newest value's.
    ///
    /// Cost: O(1), amortised in a time window.
    #[pyo3(signature = (value, time=None))]
    fn push(
        &self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        time: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let value = value_from(value, "push")?;
        let given = time.filter(|time| !time.is_none());
        // Without a time, every mode but the time window ends here.
        if given.is_none() {
            let mut held = self.lock(py);
            if held.timing == Timing::Untimed {
                return held
                    .stats
                    .push(value)
                    .map_err(|refused| not_finite("push", refused, false));
            }
        }
        self.push_timed(py, value, given)
    }

    /// Add many values in order, in one call: any iterable of numbers. A
    /// one-dimensional NumPy array or array.array of 32- or 64-bit floats
    /// or ints is read as one block, without converting each element. All
    /// or nothing.
    ///
    /// A time window stamps them all with one reading of time.monotonic(),
    /// or each with its own of times, which are as many, in seconds on any
    /// scale, and never go backwards.
    ///
    /// Cost: O(1) per value.
    #[pyo3(signature = (values, times=None))]
    fn push_many(
        &self,
        py: Python<'_>,
        values: &Bound<'_, PyAny>,
        times: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let values = values_from(values, "push_many", Bulk::Push)?;
        let times = times
            .filter(|times| !times.is_none())
            .map(|times| values_from(times, "push_many", Bulk::Times))
            .transpose()?;
        self.push_values(py, &values, times.as_deref(), "push_many")
    }

    /// The number of values summarised.
    #[getter]
    fn count(&self, py: Python<'_>) -> PyResult<u64> {
        self.with(py, |stats| stats.count())
    }

    /// The sum of the values summarised: 0.0 when there are none.
    #[getter]
    fn sum(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |stats| stats.sum())
    }

    /// The mean, or nan when there are no values.
    #[getter]
    fn mean(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |stats| stats.mean())
    }

    /// The variance, dividing by n - 1 as statistics.variance does. nan
    /// below two values.
    #[getter]
    fn variance(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |stats| stats.variance())
    }

    /// The standard deviation, the square root of the variance, as
    /// statistics.stdev gives it. nan below two values.
    #[getter]
    fn stdev(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |stats| stats.stdev())
    }

    /// The smallest value summarised, or nan when there are none.
    #[getter]
    fn min(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |stats| stats.min())
    }

    /// The largest value summarised, or nan when there are none.
    #[getter]
    fn max(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |stats| stats.max())
    }

    /// The smallest value ever pushed, whatever the mode, or nan.
    #[getter]
    fn all_time_min(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |stats| stats.all_time_min())
    }

    /// The largest value ever pushed, whatever the mode, or nan.
    #[getter]
    fn all_time_max(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |stats| stats.all_time_max())
    }

    /// The standard deviation as a fraction of the mean's size:
    /// stdev / abs(mean).
    #[getter]
    fn coefficient_of_variation(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |stats| stats.coefficient_of_variation())
    }

    /// The skewness, as scipy.stats.skew gives it by default. nan below two
    /// values and when every value is the same.
    ///
    /// Cost: O(1) for a whole stream; O(n) for a window of n values, then
    /// O(1) until its values change.
    #[getter]
    fn skewness(&self, py: Python<'_>) -> PyResult<f64> {
        let (skewness, mode) = self.with(py, |stats| (stats.skewness(), stats.mode()))?;
        skewness.ok_or_else(|| no_shape("skewness", mode))
    }

    /// The kurtosis, as scipy.stats.kurtosis gives it by default, so a
    /// normal distribution has 0. nan below two values and when every value
    /// is the same.
    ///
    /// Cost: as skewness.
    #[getter]
    fn kurtosis(&self, py: Python<'_>) -> PyResult<f64> {
        let (kurtosis, mode) = self.with(py, |stats| (stats.kurtosis(), stats.mode()))?;
        kurtosis.ok_or_else(|| no_shape("kurtosis", mode))
    }

    /// The least-squares trend of a window's values, fitted through the
    /// whole window: the change per value, or per second in a time window.
    /// nan below two values, and in a time window while every value has
    /// the same time.
    ///
    /// Cost: O(n) for a window of n values, then O(1) until its values change.
    #[getter]
    fn slope(&self, py: Python<'_>) -> PyResult<f64> {
        let (slope, mode) = self.with(py, |stats| (stats.slope(), stats.mode()))?;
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
        let (result, mode) = self.with(py, |stats| (stats.quantile(q), stats.mode()))?;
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
        })?;
        // Checked here too, so that an empty list is refused as one quantile is.
        if !matches!(mode, Mode::Window(_) | Mode::Duration(_)) {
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
        let (values, mode) = self.with(py, |stats| (stats.values(), stats.mode()))?;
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
        self.with(py, |stats| stats.zscore(value))
    }

    /// The z-score of each value, in one call.
    ///
    /// Cost: O(1) per value.
    fn zscore_many(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let values = values_from(values, "zscore_many", Bulk::Ask("zscore"))?;
        self.with(py, |stats| {
            values.iter().map(|&value| stats.zscore(value)).collect()
        })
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
        let theirs = other.get().copied(py).stats;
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

    /// Empty the summary, keeping its settings. A time window's next push
    /// decides afresh how its values are timed.
    ///
    /// Cost: O(1).
    fn clear(&self, py: Python<'_>) {
        let mut held = self.lock(py);
        held.stats.clear();
        held.timing = Timing::of_empty(&held.stats);
    }

    /// A copy that holds still, so that its figures are all of one moment,
    /// whatever the clock or another thread does meanwhile.
    ///
    /// The snapshot of a time window timed by the clock is timed by its
    /// caller instead: it takes a push only with a time, on the scale of
    /// time.monotonic(), and is not equal to the original.
    ///
    /// Cost: O(1), or O(n) for a window of n values.
    fn snapshot<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let mut held = slf.get().with_held(slf.py(), |held| held.clone())?;
        // Nothing but a push moves a window timed by its caller.
        if held.timing == Timing::Clock {
            held.timing = Timing::Caller;
        }
        Self::alike(slf, held)
    }

    /// The summary as a dict of plain numbers, which JSON can store and
    /// RunningStats.from_state rebuilds. A window's holds its 'values', and
    /// a time window's their 'times' beside them, both oldest first. A time
    /// window that was never pushed to has only its 'duration'.
    ///
    /// Cost: O(1), or O(n) for a window of n values.
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (state, timing) = self.with_held(py, |held| (held.stats.state(), held.timing))?;
        state_to_dict(py, &state, timing)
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
        let rebuilt = state_from_dict(state)?;
        let made = cls.call0()?;
        let summary = made.cast::<RunningStats>()?;
        *summary.get().lock(py) = rebuilt;
        Ok(made)
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        if std::ptr::eq(self, other) {
            return Ok(true);
        }
        // Both are taken as of one reading of the clock: a value that went
        // between two would be in one and not in the other. Any reading
        // does for summaries that it does not time.
        let by_clock = |stats: &Self| stats.lock(py).timing == Timing::Clock;
        let now = if by_clock(self) || by_clock(other) {
            clock_now(py)?
        } else {
            f64::NEG_INFINITY
        };
        let mine = self.with_held_as_of(py, now, |held| (held.stats.state(), held.timing));
        Ok(other.with_held_as_of(py, now, |held| (held.stats.state(), held.timing) == mine))
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let name = slf.get_type().name()?;
        let (state, timing) = slf
            .get()
            .with_held(py, |held| (held.stats.state(), held.timing))?;
        match &state {
            State::Whole { count: 0, .. } => return Ok(format!("{name}()")),
            State::Window { size, values, .. } if values.is_empty() => {
                return Ok(format!("{name}(window={size})"));
            }
            State::Duration {
                duration,
                all_time: None,
                ..
            } => {
                return Ok(format!(
                    "{name}(duration={})",
                    PyFloat::new(py, *duration).repr()?
                ));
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
        let dict = state_to_dict(py, &state, timing)?;
        Ok(format!("{name}.from_state({})", dict.repr()?))
    }

    /// An exact copy: a window's running sums too, which a state
    /// recomputes.
    fn __copy__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::alike(slf, slf.get().copied(slf.py()))
    }

    /// As `__copy__`: a summary holds only numbers.
    #[pyo3(signature = (memo, /))]
    fn __deepcopy__<'py>(
        slf: &Bound<'py, Self>,
        memo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = memo;
        Self::__copy__(slf)
    }

    /// How pickle rebuilds a summary: an empty one of the same class, then
    /// its state.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let (state, timing) = slf
            .get()
            .with_held(py, |held| (held.stats.state(), held.timing))?;
        let dict = state_to_dict(py, &state, timing)?;
        (slf.get_type(), PyTuple::empty(py), dict).into_pyobject(py)
    }

    /// Loads the state that `__reduce__` saved into the summary it made.
    fn __setstate__(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let rebuilt = state_from_dict(state)?;
        *self.lock(py) = rebuilt;
        Ok(())
    }
}
