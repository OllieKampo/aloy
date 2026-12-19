//! The binding for `IntervalTree`: Python numbers become exact coordinates,
//! and values are stored as they are.
//!
//! Every call that touches the tree holds one lock, so each is atomic on
//! free-threaded builds too. Arguments are read before locking; lists are
//! built, objects dropped and errors formatted after unlocking. Values need
//! not be hashable, and only `remove`, `remove_many` and `in` compare them,
//! under the lock, which refuses a value whose `__eq__` uses the same tree.

use std::collections::HashSet;

use aloy_structures_core::interval_tree::{self as core, EntryId, Span};
use aloy_structures_core::number::Number;
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyGenericAlias, PyList, PyTuple, PyType};

use crate::shared::{
    self, DETACH_AT, Guarded, NumberRole, REPR_LIMIT, describe, number_from, number_source,
    number_to_python, one_pair, pair_of, repr_of,
};

type Tree = core::IntervalTree<Number, Py<PyAny>>;

/// Entries copied out of the tree, in order.
type Found = Vec<(Span<Number>, Py<PyAny>)>;

const COORDINATE: NumberRole = NumberRole {
    name: "coordinate",
    nan_fix: "use math.inf or -math.inf for a range with no end",
};

struct State {
    tree: Tree,
    garbage: Vec<Py<PyAny>>,
}

impl shared::State for State {
    const REENTERED: &'static str = "an IntervalTree was used from inside one of its own calls, \
         most likely from a value's __eq__; a value's __eq__ must not use the tree that holds it";

    type Failure = Failure;

    fn garbage(&mut self) -> &mut Vec<Py<PyAny>> {
        &mut self.garbage
    }
}

/// What went wrong under the lock, turned into an exception after it.
enum Failure {
    Python(PyErr),
    /// `remove` found no entry equal to the one it was given.
    Missing {
        start: Py<PyAny>,
        end: Py<PyAny>,
        value: Py<PyAny>,
    },
    /// `remove_many` found no entry for one of its elements.
    MissingOne {
        index: usize,
        entry: Py<PyAny>,
    },
}

impl From<PyErr> for Failure {
    fn from(error: PyErr) -> Self {
        Self::Python(error)
    }
}

impl shared::Failure for Failure {
    fn into_error(self, py: Python<'_>) -> PyErr {
        match self {
            Self::Python(error) => error,
            Self::Missing { start, end, value } => PyValueError::new_err(format!(
                "remove found no entry on ({}, {}) with value {}, and removes only an entry \
                 that is there; check `(start, end, value) in tree` first, or see what is on \
                 the range with tree.overlapping(start, end)",
                repr_of(start.bind(py)),
                repr_of(end.bind(py)),
                describe(value.bind(py))
            )),
            Self::MissingOne { index, entry } => PyValueError::new_err(format!(
                "remove_many found no entry for element {index}, {}, so it removed nothing; \
                 each element must match an entry still in the tree, and an entry listed \
                 twice must be there twice; check each with `entry in tree` first",
                describe(entry.bind(py))
            )),
        }
    }
}

/// Reads a coordinate, or explains why it cannot be one.
fn coordinate_from(object: &Bound<'_, PyAny>) -> PyResult<Number> {
    number_from(object, &COORDINATE)?.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "a coordinate must be an int or a float, but got {}; convert it to a number \
             first, such as a datetime to a timestamp with .timestamp()",
            describe(object)
        ))
    })
}

/// A coordinate the tree could hold, or `None` for anything it could not,
/// such as `nan`, an int beyond 64 bits or a string. `in` asks this, since
/// no entry of the tree can have such a coordinate.
fn held_coordinate(object: &Bound<'_, PyAny>) -> PyResult<Option<Number>> {
    let py = object.py();
    match number_from(object, &COORDINATE) {
        Err(error)
            if error.is_instance_of::<PyValueError>(py)
                || error.is_instance_of::<PyOverflowError>(py) =>
        {
            Ok(None)
        }
        result => result,
    }
}

/// Reads a range, refusing an empty or reversed one. `point_call` is the
/// call that asks about one point, offered when an empty range was most
/// likely meant as one: a query's, but not a write's, which no point serves.
fn span_from(
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
    point_call: Option<&str>,
) -> PyResult<Span<Number>> {
    let (low, high) = (coordinate_from(start)?, coordinate_from(end)?);
    Span::new(low, high).map_err(|_| {
        let (start, end) = (repr_of(start), repr_of(end));
        PyValueError::new_err(if low == high {
            let or_point = point_call.map_or_else(String::new, |call| {
                format!(", or call {call}({start}) to ask about one point")
            });
            format!(
                "range ({start}, {end}) is empty, because a range covers its start up to but \
                 not including its end; give an end above the start{or_point}"
            )
        } else {
            format!(
                "range ({start}, {end}) is reversed, but a range must start below its end; \
                 swap them, as ({end}, {start})"
            )
        })
    })
}

/// The same error, naming the element of a bulk call it is about, which a
/// long batch would otherwise leave the caller to search for.
fn in_element(py: Python<'_>, error: PyErr, call: &str, index: usize) -> PyErr {
    let message = format!("in element {index} of {call}, {}", error.value(py));
    PyErr::from_type(error.get_type(py), message)
}

/// An entry: a tuple, or a list of three, which is what JSON gives.
fn triple_of<'py>(element: &Bound<'py, PyAny>) -> Option<[Bound<'py, PyAny>; 3]> {
    let items = if let Ok(tuple) = element.cast::<PyTuple>() {
        (tuple.len() == 3).then(|| tuple.iter().collect::<Vec<_>>())?
    } else if let Ok(list) = element.cast::<PyList>() {
        (list.len() == 3).then(|| list.iter().collect::<Vec<_>>())?
    } else {
        return None;
    };
    items.try_into().ok()
}

/// The argument of a bulk call, quoted as arguments to the single call,
/// when it was most likely meant as one entry, as in
/// `add_many((540, 630, "planning"))`: it is itself an entry, and the bulk
/// call refused its first element, a coordinate.
fn one_entry(argument: &Bound<'_, PyAny>, refused: usize) -> Option<String> {
    if refused != 0 {
        return None;
    }
    let parts = triple_of(argument)?;
    if !matches!(held_coordinate(&parts[0]), Ok(Some(_))) {
        return None;
    }
    let shown: Vec<String> = parts.iter().map(repr_of).collect();
    let short = shown.iter().all(|text| text.chars().count() <= REPR_LIMIT);
    short.then(|| shown.join(", "))
}

/// The calls that read many entries, for their messages.
#[derive(Clone, Copy)]
enum Bulk {
    Construct,
    AddMany,
    RemoveMany,
    State,
}

impl Bulk {
    fn name(self) -> &'static str {
        match self {
            Self::Construct => "IntervalTree",
            Self::AddMany => "add_many",
            Self::RemoveMany => "remove_many",
            Self::State => "the pickled state",
        }
    }

    fn takes(self) -> &'static str {
        match self {
            Self::Construct => "IntervalTree takes",
            Self::AddMany => "add_many takes",
            Self::RemoveMany => "remove_many takes",
            Self::State => "an IntervalTree's pickled state is",
        }
    }

    /// The fix for one entry passed where many were expected.
    fn one(self, shown: &str) -> String {
        match self {
            Self::AddMany => format!("for one entry, call add({shown})"),
            Self::RemoveMany => format!("for one entry, call remove({shown})"),
            Self::Construct | Self::State => {
                format!("for one entry, wrap it in a list, as IntervalTree([({shown})])")
            }
        }
    }
}

/// An entry read before the lock is taken.
struct Given<'py> {
    span: Span<Number>,
    value: Bound<'py, PyAny>,
    /// The element as the caller gave it, which a refusal quotes. An entry
    /// copied from another tree has none, and a refusal rebuilds it.
    element: Option<Bound<'py, PyAny>>,
}

impl<'py> Given<'py> {
    fn shown(&self) -> PyResult<Py<PyAny>> {
        if let Some(element) = &self.element {
            return Ok(element.clone().unbind());
        }
        let py = self.value.py();
        Ok(entry_tuple(py, (self.span, self.value.clone().unbind()))?
            .into_any()
            .unbind())
    }
}

/// Reads entries for a bulk call: (start, end, value) triples, or another
/// tree, which gives its entries in order. Every entry is read before any
/// is used, so a bad one stops the call before it changes anything.
fn entries_from<'py>(
    py: Python<'py>,
    entries: &Bound<'py, PyAny>,
    bulk: Bulk,
) -> PyResult<Vec<Given<'py>>> {
    if let Ok(other) = entries.cast::<IntervalTree>() {
        return Ok(other
            .get()
            .snapshot(py)?
            .into_iter()
            .map(|(span, value)| Given {
                span,
                value: value.into_bound(py),
                element: None,
            })
            .collect());
    }
    let iterator = entries.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{} an iterable of (start, end, value) entries, or another IntervalTree, but got \
             {}; pass a list of entries, such as [(540, 630, 'planning')]",
            bulk.takes(),
            describe(entries)
        ))
    })?;
    let mut given = Vec::new();
    for (index, element) in iterator.enumerate() {
        let element = element?;
        let Some([start, end, value]) = triple_of(&element) else {
            let fix = match one_entry(entries, index) {
                Some(shown) => bulk.one(&shown),
                None => String::from("make each entry a tuple, or a list of three"),
            };
            return Err(PyTypeError::new_err(format!(
                "{} (start, end, value) entries, but element {index} is {}; {fix}",
                bulk.takes(),
                describe(&element)
            )));
        };
        given.push(Given {
            span: span_from(&start, &end, None)
                .map_err(|error| in_element(py, error, bulk.name(), index))?,
            value,
            element: Some(element),
        });
    }
    Ok(given)
}

/// Reads ranges for `call`, whose one-range form is `single`.
fn ranges_from(ranges: &Bound<'_, PyAny>, call: &str, single: &str) -> PyResult<Vec<Span<Number>>> {
    let iterator = ranges.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{call} takes an iterable of (start, end) ranges, but got {}; pass a list of \
             ranges, such as [(600, 660)]",
            describe(ranges)
        ))
    })?;
    let py = ranges.py();
    let mut spans = Vec::new();
    for (index, element) in iterator.enumerate() {
        let element = element?;
        let (start, end) = pair_of(&element).ok_or_else(|| {
            let is_coordinate = |b: &Bound<'_, PyAny>| matches!(held_coordinate(b), Ok(Some(_)));
            let fix = match one_pair(ranges, index, is_coordinate) {
                Some((a, b)) => format!("for one range, call {single}({a}, {b})"),
                None => String::from("make each range a tuple, or a list of two"),
            };
            PyTypeError::new_err(format!(
                "{call} takes (start, end) ranges, but element {index} is {}; {fix}",
                describe(&element)
            ))
        })?;
        spans.push(
            span_from(&start, &end, None).map_err(|error| in_element(py, error, call, index))?,
        );
    }
    Ok(spans)
}

/// Reads `at_many`'s points.
fn points_from(points: &Bound<'_, PyAny>) -> PyResult<Vec<Number>> {
    let iterator = points.try_iter().map_err(|_| {
        // Only a number was most likely meant as one point.
        let fix = if matches!(held_coordinate(points), Ok(Some(_))) {
            format!("for one point, call at({})", repr_of(points))
        } else {
            String::from("pass a list of points, such as [600, 660]")
        };
        PyTypeError::new_err(format!(
            "at_many takes an iterable of points, but got {}; {fix}",
            describe(points)
        ))
    })?;
    let py = points.py();
    iterator
        .enumerate()
        .map(|(index, point)| {
            let point = point?;
            if pair_of(&point).is_some() {
                return Err(PyTypeError::new_err(format!(
                    "at_many takes points, but element {index} is {}; a point is one number, \
                     and overlapping_many asks about ranges",
                    describe(&point)
                )));
            }
            coordinate_from(&point).map_err(|error| in_element(py, error, "at_many", index))
        })
        .collect::<PyResult<_>>()
}

/// The earliest added entry on `span` whose value equals `value`, skipping
/// those already `taken`. Calls the stored values' `__eq__`, as
/// `list.remove` does.
fn find_entry(
    tree: &Tree,
    py: Python<'_>,
    span: Span<Number>,
    value: &Bound<'_, PyAny>,
    taken: &HashSet<EntryId>,
) -> PyResult<Option<EntryId>> {
    for entry in tree.exactly(span) {
        if taken.contains(&entry.id) {
            continue;
        }
        let stored = entry.value.bind(py);
        if stored.is(value) || stored.eq(value)? {
            return Ok(Some(entry.id));
        }
    }
    Ok(None)
}

/// Results to copy out once the work is done, borrowed from the tree.
fn borrowed<'a>(
    entries: impl Iterator<Item = core::Entry<'a, Number, Py<PyAny>>>,
) -> Vec<(Span<Number>, &'a Py<PyAny>)> {
    entries.map(|entry| (entry.span, entry.value)).collect()
}

fn owned(py: Python<'_>, found: Vec<(Span<Number>, &Py<PyAny>)>) -> Found {
    found
        .into_iter()
        .map(|(span, value)| (span, value.clone_ref(py)))
        .collect()
}

/// Runs a bulk call's pure-Rust work, without the interpreter when the
/// call is large enough for that to pay.
fn maybe_detached<T: Send>(py: Python<'_>, count: usize, work: impl FnOnce() -> T + Send) -> T {
    if count >= DETACH_AT {
        py.detach(work)
    } else {
        work()
    }
}

fn entry_tuple<'py>(
    py: Python<'py>,
    (span, value): (Span<Number>, Py<PyAny>),
) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(
        py,
        [
            number_to_python(py, span.start()),
            number_to_python(py, span.end()),
            value,
        ],
    )
}

fn entries_list(py: Python<'_>, found: Found) -> PyResult<Bound<'_, PyList>> {
    let tuples = found
        .into_iter()
        .map(|entry| entry_tuple(py, entry))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, tuples)
}

fn nested_list(py: Python<'_>, lists: Vec<Found>) -> PyResult<Bound<'_, PyList>> {
    let lists = lists
        .into_iter()
        .map(|found| entries_list(py, found))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, lists)
}

/// Ranges, each with a value, that answer what overlaps a range or covers
/// a point. The private compiled class behind `aloy.structures.IntervalTree`.
#[pyclass(frozen, subclass, module = "aloy.structures._core")]
pub struct IntervalTree {
    state: Guarded<State>,
}

impl IntervalTree {
    fn empty() -> Self {
        Self {
            state: Guarded::new(State {
                tree: Tree::new(),
                garbage: Vec::new(),
            }),
        }
    }

    /// Adds entries that are already read, so nothing can fail partway.
    fn load(&self, py: Python<'_>, given: Vec<Given<'_>>) -> PyResult<()> {
        let count = given.len();
        let entries: Vec<_> = given
            .into_iter()
            .map(|entry| (entry.span, entry.value.unbind()))
            .collect();
        self.state.with(py, |state| {
            let tree = &mut state.tree;
            maybe_detached(py, count, move || {
                for (span, value) in entries {
                    tree.insert(span, value);
                }
            });
            Ok(())
        })
    }

    /// The entries in order, copied out so that they can be compared,
    /// printed or copied without the lock.
    fn snapshot(&self, py: Python<'_>) -> PyResult<Found> {
        self.state
            .with(py, |state| Ok(owned(py, borrowed(state.tree.iter()))))
    }
}

#[pymethods]
impl IntervalTree {
    #[new]
    #[pyo3(signature = (entries=None), text_signature = "(entries=None)")]
    fn new(py: Python<'_>, entries: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let tree = Self::empty();
        if let Some(entries) = entries {
            tree.load(py, entries_from(py, entries, Bulk::Construct)?)?;
        }
        Ok(tree)
    }

    /// Add an entry, after any already on the same range.
    ///
    /// Cost: O(log n).
    fn add(
        &self,
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let span = span_from(start, end, None)?;
        let value = value.clone().unbind();
        self.state.with(py, |state| {
            state.tree.insert(span, value);
            Ok(())
        })
    }

    /// Add the entry only if nothing overlaps it, and return whether it was
    /// added. One atomic call, so no other thread can add in between.
    ///
    /// Cost: O(log n).
    fn add_if_free(
        &self,
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let span = span_from(start, end, None)?;
        self.state.with(py, |state| {
            if state.tree.overlaps(span) {
                return Ok(false);
            }
            state.tree.insert(span, value.clone().unbind());
            Ok(true)
        })
    }

    /// Add many (start, end, value) entries, or another tree's, in one
    /// call. All or nothing.
    ///
    /// Cost: O(log n) per entry.
    fn add_many(&self, py: Python<'_>, entries: &Bound<'_, PyAny>) -> PyResult<()> {
        self.load(py, entries_from(py, entries, Bulk::AddMany)?)
    }

    /// Remove the earliest added entry with this range and an equal value.
    /// Raises ValueError if there is none.
    ///
    /// Cost: O(log n + m) for m entries on the same range.
    fn remove(
        &self,
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let span = span_from(start, end, None)?;
        self.state.with(py, |state| {
            let id =
                find_entry(&state.tree, py, span, value, &HashSet::new())?.ok_or_else(|| {
                    Failure::Missing {
                        start: start.clone().unbind(),
                        end: end.clone().unbind(),
                        value: value.clone().unbind(),
                    }
                })?;
            let removed = state.tree.remove(id);
            state.garbage.push(removed);
            Ok(())
        })
    }

    /// Remove many (start, end, value) entries in one call, as repeated
    /// remove calls would. All or nothing.
    ///
    /// Cost: O(log n + m) per entry, for m entries on its range.
    fn remove_many(&self, py: Python<'_>, entries: &Bound<'_, PyAny>) -> PyResult<()> {
        let given = entries_from(py, entries, Bulk::RemoveMany)?;
        self.state.with(py, |state| {
            // Find every entry before removing any, so a miss changes nothing.
            // The set only answers whether an entry is taken: removing in the
            // order given releases the values as repeated remove calls would.
            let mut taken = HashSet::with_capacity(given.len());
            let mut order = Vec::with_capacity(given.len());
            for (index, entry) in given.iter().enumerate() {
                match find_entry(&state.tree, py, entry.span, &entry.value, &taken)? {
                    Some(id) => {
                        taken.insert(id);
                        order.push(id);
                    }
                    None => {
                        return Err(Failure::MissingOne {
                            index,
                            entry: entry.shown()?,
                        });
                    }
                }
            }
            for id in order {
                let removed = state.tree.remove(id);
                state.garbage.push(removed);
            }
            Ok(())
        })
    }

    /// The entries that overlap a range, as (start, end, value) tuples in
    /// order.
    ///
    /// Cost: O(log n + k) for k results that are neighbours by start, and
    /// O(k log n) at worst.
    fn overlapping<'py>(
        &self,
        py: Python<'py>,
        start: &Bound<'py, PyAny>,
        end: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let span = span_from(start, end, Some("at"))?;
        let found = self.state.with(py, |state| {
            Ok(owned(py, borrowed(state.tree.overlapping(span))))
        })?;
        entries_list(py, found)
    }

    /// The entries that overlap each range, one list per range, in one call.
    ///
    /// Cost: as overlapping, per range.
    fn overlapping_many<'py>(
        &self,
        py: Python<'py>,
        ranges: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let spans = ranges_from(ranges, "overlapping_many", "overlapping")?;
        let lists = self.state.with(py, |state| {
            let tree = &state.tree;
            let found = maybe_detached(py, spans.len(), || {
                spans
                    .iter()
                    .map(|&span| borrowed(tree.overlapping(span)))
                    .collect::<Vec<_>>()
            });
            Ok(found.into_iter().map(|f| owned(py, f)).collect::<Vec<_>>())
        })?;
        nested_list(py, lists)
    }

    /// The entries that cover a point, as (start, end, value) tuples in
    /// order.
    ///
    /// Cost: as overlapping.
    fn at<'py>(&self, py: Python<'py>, point: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
        let point = coordinate_from(point)?;
        let found = self
            .state
            .with(py, |state| Ok(owned(py, borrowed(state.tree.at(point)))))?;
        entries_list(py, found)
    }

    /// The entries that cover each point, one list per point, in one call.
    ///
    /// Cost: as at, per point.
    fn at_many<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let points = points_from(points)?;
        let lists = self.state.with(py, |state| {
            let tree = &state.tree;
            let found = maybe_detached(py, points.len(), || {
                points
                    .iter()
                    .map(|&point| borrowed(tree.at(point)))
                    .collect::<Vec<_>>()
            });
            Ok(found.into_iter().map(|f| owned(py, f)).collect::<Vec<_>>())
        })?;
        nested_list(py, lists)
    }

    /// Whether any entry overlaps a range, without building a list.
    ///
    /// Cost: O(log n).
    fn overlaps(
        &self,
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let span = span_from(start, end, Some("at"))?;
        self.state.with(py, |state| Ok(state.tree.overlaps(span)))
    }

    /// Whether any entry overlaps each range, in one call.
    ///
    /// Cost: O(log n) per range.
    fn overlaps_many(&self, py: Python<'_>, ranges: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
        let spans = ranges_from(ranges, "overlaps_many", "overlaps")?;
        self.state.with(py, |state| {
            let tree = &state.tree;
            Ok(maybe_detached(py, spans.len(), || {
                spans.iter().map(|&span| tree.overlaps(span)).collect()
            }))
        })
    }

    /// The free ranges inside a window, as (start, end) tuples in order,
    /// each as wide as it can be.
    ///
    /// Cost: as overlapping over the window.
    fn gaps<'py>(
        &self,
        py: Python<'py>,
        start: &Bound<'py, PyAny>,
        end: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let window = span_from(start, end, None)?;
        let gaps = self.state.with(py, |state| Ok(state.tree.gaps(window)))?;
        PyList::new(
            py,
            gaps.into_iter().map(|gap| {
                (
                    number_to_python(py, gap.start()),
                    number_to_python(py, gap.end()),
                )
            }),
        )
    }

    /// Remove every entry.
    ///
    /// Cost: O(n).
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.state.with(py, |state| {
            let values = state.tree.clear();
            state.garbage.extend(values);
            Ok(())
        })
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.state.with(py, |state| Ok(state.tree.len()))
    }

    fn __contains__(&self, py: Python<'_>, entry: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Some([start, end, value]) = triple_of(entry) else {
            return Ok(false);
        };
        let (Some(low), Some(high)) = (held_coordinate(&start)?, held_coordinate(&end)?) else {
            return Ok(false);
        };
        let Ok(span) = Span::new(low, high) else {
            return Ok(false);
        };
        self.state.with(py, |state| {
            Ok(find_entry(&state.tree, py, span, &value, &HashSet::new())?.is_some())
        })
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let found = self.snapshot(py)?;
        Ok(entries_list(py, found)?.try_iter()?.into_any())
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        if std::ptr::eq(self, other) {
            return Ok(true);
        }
        let mine = self.snapshot(py)?;
        let theirs = other.snapshot(py)?;
        if mine.len() != theirs.len() {
            return Ok(false);
        }
        for ((s, a), (t, b)) in mine.iter().zip(&theirs) {
            if s != t {
                return Ok(false);
            }
            let (a, b) = (a.bind(py), b.bind(py));
            if !(a.is(b) || a.eq(b)?) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        shared::repr_once(slf.as_any(), || {
            let found = slf.get().snapshot(py)?;
            let name = slf.get_type().name()?;
            if found.is_empty() {
                return Ok(format!("{name}()"));
            }
            let mut shown = Vec::with_capacity(found.len());
            for (span, value) in &found {
                shown.push(format!(
                    "({}, {}, {})",
                    number_source(py, span.start())?,
                    number_source(py, span.end())?,
                    value.bind(py).repr()?
                ));
            }
            Ok(format!("{name}([{}])", shown.join(", ")))
        })
    }

    /// How pickle and copy rebuild this tree: an empty tree of the same
    /// class, then its entries in order as state.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        // Pickle and deepcopy record the empty tree before they copy the
        // state, so a value that refers back to its tree gets the new one.
        let py = slf.py();
        let entries = entries_list(py, slf.get().snapshot(py)?)?;
        (slf.get_type(), PyTuple::empty(py), entries).into_pyobject(py)
    }

    /// Loads the entries that `__reduce__` saved into the tree it made.
    fn __setstate__(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        self.load(py, entries_from(py, state, Bulk::State)?)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        let Some(state) = self.state.try_lock() else {
            return Ok(());
        };
        for value in state.tree.values() {
            visit.call(value)?;
        }
        for value in &state.garbage {
            visit.call(value)?;
        }
        Ok(())
    }

    fn __clear__(&self) {
        let values = {
            let Some(mut state) = self.state.try_lock() else {
                return;
            };
            let mut values = state.tree.clear();
            values.append(&mut state.garbage);
            values
        };
        // Dropped after unlocking, since dropping runs the values' own code.
        drop(values);
    }

    #[classmethod]
    #[pyo3(signature = (item, /))]
    fn __class_getitem__(cls: &Bound<'_, PyType>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        Ok(PyGenericAlias::new(cls.py(), cls.as_any(), item)?
            .into_any()
            .unbind())
    }
}
