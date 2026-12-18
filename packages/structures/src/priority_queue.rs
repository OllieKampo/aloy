//! The binding for `PriorityQueue`: Python items in, dense ids to the core.
//!
//! Every call that touches the queue holds one lock, so each is atomic on
//! free-threaded builds too. Hashes are taken before locking, objects are
//! dropped and errors formatted after unlocking.

use aloy_structures_core::priority::{Kind, NotNan, Number, Priority};
use aloy_structures_core::priority_queue::{self as core, Ties};
use pyo3::PyTraverseError;
use pyo3::exceptions::{
    PyIndexError, PyKeyError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyGenericAlias, PyInt, PyList, PyString, PyTuple, PyType};

use crate::shared::{self, DETACH_AT, Guarded, Interner, describe, hash_item, one_pair, pair_of};

struct State {
    queue: core::PriorityQueue,
    interner: Interner,
    garbage: Vec<Py<PyAny>>,
}

impl shared::State for State {
    type Failure = Failure;

    const REENTERED: &'static str = "a PriorityQueue was used from inside one of its own calls, \
         most likely from an item's __eq__; an item's __eq__ must not use the queue that holds it";

    fn garbage(&mut self) -> &mut Vec<Py<PyAny>> {
        &mut self.garbage
    }
}

/// What went wrong under the lock, turned into an exception after it.
enum Failure {
    Python(PyErr),
    Empty(&'static str),
    Missing(Py<PyAny>),
    WrongKind {
        queued: Kind,
        offered: Py<PyAny>,
    },
    /// Pairs for an empty queue whose priorities are not all of one kind.
    MixedKinds {
        first: Kind,
        offered: Py<PyAny>,
    },
}

impl From<PyErr> for Failure {
    fn from(error: PyErr) -> Self {
        Self::Python(error)
    }
}

fn kind_plural(kind: Kind) -> &'static str {
    match kind {
        Kind::Number => "numbers",
        Kind::Tuple => "tuples",
    }
}

fn kind_one(kind: Kind) -> &'static str {
    match kind {
        Kind::Number => "a number",
        Kind::Tuple => "a tuple",
    }
}

fn kind_other(kind: Kind) -> Kind {
    match kind {
        Kind::Number => Kind::Tuple,
        Kind::Tuple => Kind::Number,
    }
}

impl shared::Failure for Failure {
    fn into_error(self, py: Python<'_>) -> PyErr {
        match self {
            Self::Python(error) => error,
            Self::Empty(verb) => PyIndexError::new_err(format!(
                "{verb} from an empty PriorityQueue; check `if queue:` first"
            )),
            Self::Missing(item) => PyKeyError::new_err(format!(
                "{} is not in the queue; check `item in queue` first",
                describe(item.bind(py))
            )),
            Self::WrongKind { queued, offered } => PyTypeError::new_err(format!(
                "this queue holds {} as priorities, so it cannot compare them with {}, \
                 which is {}; use {} here too, or clear the queue first",
                kind_plural(queued),
                describe(offered.bind(py)),
                kind_one(kind_other(queued)),
                kind_plural(queued),
            )),
            Self::MixedKinds { first, offered } => PyTypeError::new_err(format!(
                "items mix numbers and tuples as priorities, but a queue holds one kind \
                 at a time: the first priority is {}, and {} is {}; use numbers for \
                 every item, or tuples for every item",
                kind_one(first),
                describe(offered.bind(py)),
                kind_one(kind_other(first)),
            )),
        }
    }
}

fn number_from(object: &Bound<'_, PyAny>) -> PyResult<Option<Number>> {
    let py = object.py();
    let nan = || {
        PyValueError::new_err(
            "a priority cannot be nan, because nan is neither less than, equal to \
             nor greater than any number; use math.inf or -math.inf to put an item \
             at one end",
        )
    };
    let overflow = || {
        PyOverflowError::new_err(format!(
            "priority {} is outside the 64-bit range {} to {}; use a float, or a smaller int",
            describe(object),
            i64::MIN,
            i64::MAX
        ))
    };
    if let Ok(float) = object.cast::<PyFloat>() {
        return NotNan::new(float.value())
            .map(|f| Some(Number::Float(f)))
            .map_err(|_| nan());
    }
    if object.is_instance_of::<PyInt>() {
        return object
            .extract::<i64>()
            .map(|i| Some(Number::Int(i)))
            .map_err(|_| overflow());
    }
    // NumPy integers and anything else with __index__.
    match object.extract::<i64>() {
        Ok(int) => return Ok(Some(Number::Int(int))),
        Err(error) if error.is_instance_of::<PyOverflowError>(py) => return Err(overflow()),
        Err(error) if !error.is_instance_of::<PyTypeError>(py) => return Err(error),
        Err(_) => {}
    }
    // NumPy floats of other widths. Fraction is exact and Decimal is not a
    // Real, so neither converts silently to a float.
    static REAL: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    static RATIONAL: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    let real = REAL.import(py, "numbers", "Real")?;
    let rational = RATIONAL.import(py, "numbers", "Rational")?;
    if object.is_instance(real)? && !object.is_instance(rational)? {
        let value: f64 = object.extract()?;
        return NotNan::new(value)
            .map(|f| Some(Number::Float(f)))
            .map_err(|_| nan());
    }
    Ok(None)
}

/// Converts a priority, or explains why it cannot be one.
fn priority_from(object: &Bound<'_, PyAny>) -> PyResult<Priority> {
    if let Ok(tuple) = object.cast::<PyTuple>() {
        let mut numbers = Vec::with_capacity(tuple.len());
        for (index, element) in tuple.iter().enumerate() {
            match number_from(&element)? {
                Some(number) => numbers.push(number),
                None => {
                    return Err(PyTypeError::new_err(format!(
                        "a tuple priority may hold only ints and floats, but element {index} \
                         is {}; flatten it, or map it to a number",
                        describe(&element)
                    )));
                }
            }
        }
        return Ok(Priority::Tuple(numbers.into()));
    }
    match number_from(object)? {
        Some(number) => Ok(Priority::Number(number)),
        None => Err(PyTypeError::new_err(format!(
            "a priority must be an int, a float or a tuple of them, but got {}; \
             map it to a number first, such as a rank or a timestamp",
            describe(object)
        ))),
    }
}

fn number_to_python(py: Python<'_>, number: Number) -> Py<PyAny> {
    match number {
        Number::Int(int) => int.into_pyobject(py).map(|i| i.into_any().unbind()),
        Number::Float(float) => float.get().into_pyobject(py).map(|f| f.into_any().unbind()),
    }
    .unwrap_or_else(|never| match never {})
}

fn priority_to_python(py: Python<'_>, priority: &Priority) -> PyResult<Py<PyAny>> {
    match priority {
        Priority::Number(number) => Ok(number_to_python(py, *number)),
        Priority::Tuple(numbers) => {
            let elements = numbers.iter().map(|&n| number_to_python(py, n));
            Ok(PyTuple::new(py, elements)?.into_any().unbind())
        }
    }
}

/// A pair to push, read and hashed before the lock is taken.
struct Pair<'py> {
    item: Bound<'py, PyAny>,
    hash: isize,
    priority: Priority,
    /// The priority as the caller gave it, which a refusal quotes, so that
    /// a named tuple keeps its name. A pair copied from another queue has
    /// none, and a refusal rebuilds its priority instead.
    given: Option<Bound<'py, PyAny>>,
}

/// The pairs a caller's `items` gives, and its reverse and ties settings if
/// it is a queue.
struct Source<'py> {
    pairs: Vec<Pair<'py>>,
    settings: Option<(bool, Ties)>,
}

/// Reads `items` as a mapping of items to priorities, or as pairs.
fn pairs_from<'py>(items: &Bound<'py, PyAny>) -> PyResult<Vec<Pair<'py>>> {
    let source = if let Ok(dict) = items.cast::<PyDict>() {
        dict.items().into_any()
    } else if items.hasattr("keys")? {
        items.call_method0("items")?
    } else {
        items.clone()
    };
    let not_pairs = |index: usize, element: &Bound<'py, PyAny>| {
        let fix = match one_pair(items, index, |b| priority_from(b).is_ok()) {
            Some((item, priority)) => {
                format!("for one pair, wrap it in a list, as [({item}, {priority})]")
            }
            None => String::from("make each pair a tuple, or a list of two"),
        };
        PyTypeError::new_err(format!(
            "items must be a mapping of items to priorities, an iterable of \
             (item, priority) pairs, or another PriorityQueue, but element {index} \
             is {}; {fix}",
            describe(element)
        ))
    };
    let iterator = source.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "items must be a mapping of items to priorities, an iterable of \
             (item, priority) pairs, or another PriorityQueue, but got {}; pass a \
             dict, such as {{'email': 2}}, or a list of pairs, such as [('email', 2)]",
            describe(items)
        ))
    })?;
    let mut raw = Vec::new();
    for (index, element) in iterator.enumerate() {
        let element = element?;
        raw.push(pair_of(&element).ok_or_else(|| not_pairs(index, &element))?);
    }
    let mut pairs = Vec::with_capacity(raw.len());
    for (item, given) in raw {
        let priority = priority_from(&given)?;
        let hash = hash_item(&item)?;
        pairs.push(Pair {
            item,
            hash,
            priority,
            given: Some(given),
        });
    }
    Ok(pairs)
}

/// Reads `reverse`. Any int is accepted, as `sorted` accepts one. None
/// leaves the setting to the queue being copied, or to the default.
fn reverse_from(object: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
    if object.is_none() {
        return Ok(None);
    }
    if object.is_instance_of::<PyInt>() {
        return object.is_truthy().map(Some);
    }
    Err(PyTypeError::new_err(format!(
        "reverse must be True or False, but got {}; pass reverse=True to pop the \
         largest priority first, or reverse=False for the smallest",
        describe(object)
    )))
}

/// Reads `ties`. None leaves the setting to the queue being copied, or to
/// the default.
fn ties_from(object: &Bound<'_, PyAny>) -> PyResult<Option<Ties>> {
    if object.is_none() {
        return Ok(None);
    }
    let invalid = || {
        format!(
            "ties must be 'fifo' or 'lifo', but got {}; pass ties='fifo' to pop the \
             earliest of equal priorities first, or ties='lifo' for the most recent",
            describe(object)
        )
    };
    let Ok(text) = object.cast::<PyString>() else {
        return Err(PyTypeError::new_err(invalid()));
    };
    match &*text.to_cow()? {
        "fifo" => Ok(Some(Ties::Fifo)),
        "lifo" => Ok(Some(Ties::Lifo)),
        _ => Err(PyValueError::new_err(invalid())),
    }
}

/// Reads `pop_many`'s count. A count larger than any queue takes everything.
fn count_from(n: &Bound<'_, PyAny>) -> PyResult<usize> {
    let negative = || {
        PyValueError::new_err(format!(
            "pop_many takes a count of 0 or more, but got {}; clamp a computed count \
             with max(n, 0), or pass len(queue) to pop every item",
            describe(n)
        ))
    };
    let py = n.py();
    match n.extract::<i64>() {
        Ok(count) => usize::try_from(count).map_err(|_| negative()),
        Err(error) if error.is_instance_of::<PyOverflowError>(py) => {
            if n.gt(0)? {
                Ok(usize::MAX)
            } else {
                Err(negative())
            }
        }
        Err(error) if error.is_instance_of::<PyTypeError>(py) => {
            Err(PyTypeError::new_err(format!(
                "pop_many takes a count, an int of 0 or more, but got {}; convert it \
                 with int(n), or to pop by priority rather than by count, call \
                 pop_through(limit)",
                describe(n)
            )))
        }
        Err(error) => Err(error),
    }
}

/// A queue that pops the smallest priority first and lets the priority of
/// any queued item change. The private compiled class behind
/// `aloy.structures.PriorityQueue`.
#[pyclass(frozen, subclass, module = "aloy.structures._core")]
pub struct PriorityQueue {
    state: Guarded<State>,
}

impl PriorityQueue {
    fn empty(reverse: bool, ties: Ties) -> Self {
        Self {
            state: Guarded::new(State {
                queue: core::PriorityQueue::new(reverse, ties),
                interner: Interner::default(),
                garbage: Vec::new(),
            }),
        }
    }

    /// Reads `items`: a mapping, pairs, or another queue. A queue gives its
    /// pairs in push order, which rebuilds the same pops under either tie
    /// rule, where pop order would reverse the ties of a lifo queue.
    fn source<'py>(py: Python<'py>, items: &Bound<'py, PyAny>) -> PyResult<Source<'py>> {
        if let Ok(other) = items.cast::<PriorityQueue>() {
            let snapshot = other.get().snapshot(py, false)?;
            let settings = Some((snapshot.reverse, snapshot.ties));
            return Ok(Source {
                pairs: snapshot.into_pairs(py),
                settings,
            });
        }
        Ok(Source {
            pairs: pairs_from(items)?,
            settings: None,
        })
    }

    fn load(&self, py: Python<'_>, pairs: &[Pair<'_>]) -> PyResult<()> {
        self.state.with(py, |state| {
            if let Some(first) = pairs.first() {
                let kind = state.queue.kind().unwrap_or(first.priority.kind());
                if let Some(odd) = pairs.iter().find(|pair| pair.priority.kind() != kind) {
                    let offered = match &odd.given {
                        Some(given) => given.clone().unbind(),
                        None => priority_to_python(py, &odd.priority)?,
                    };
                    return Err(match state.queue.kind() {
                        Some(queued) => Failure::WrongKind { queued, offered },
                        None => Failure::MixedKinds {
                            first: kind,
                            offered,
                        },
                    });
                }
            }
            // Intern every item before queueing any, undoing on failure, so
            // the call changes nothing unless it succeeds.
            let mut fresh = Vec::new();
            let mut queued = Vec::with_capacity(pairs.len());
            for pair in pairs {
                let id = match state.interner.find(&pair.item, pair.hash) {
                    Ok(Some(id)) => id,
                    Ok(None) => {
                        let id = state.interner.insert(&pair.item, pair.hash);
                        fresh.push(id);
                        id
                    }
                    Err(error) => {
                        for id in fresh {
                            let item = state.interner.release(py, id);
                            state.garbage.push(item);
                        }
                        return Err(error.into());
                    }
                };
                queued.push((id, pair.priority.clone()));
            }
            let queue = &mut state.queue;
            let pushed = if queued.len() >= DETACH_AT {
                py.detach(|| queue.push_many(queued))
            } else {
                queue.push_many(queued)
            };
            pushed.map_err(|e| PyRuntimeError::new_err(e.to_string()).into())
        })
    }

    /// The queued pairs, in pop order or in push order, copied out so that
    /// they can be compared or printed without the lock.
    fn snapshot(&self, py: Python<'_>, pop_order: bool) -> PyResult<Snapshot> {
        self.state.with(py, |state| {
            let queue = &state.queue;
            let order = || {
                if pop_order {
                    queue.sorted()
                } else {
                    queue.in_push_order()
                }
            };
            let entries = if queue.len() >= DETACH_AT {
                py.detach(order)
            } else {
                order()
            };
            let interner = &state.interner;
            let hashes = entries.iter().map(|&(id, _)| interner.hash(id)).collect();
            let pairs = entries
                .into_iter()
                .map(|(id, p)| (interner.item(id).clone_ref(py), p.clone()))
                .collect();
            Ok(Snapshot {
                pairs,
                hashes,
                reverse: state.queue.reverse(),
                ties: state.queue.ties(),
            })
        })
    }
}

struct Snapshot {
    pairs: Vec<(Py<PyAny>, Priority)>,
    /// The hash each item was stored under, so that a copy need not hash
    /// the items again.
    hashes: Vec<isize>,
    reverse: bool,
    ties: Ties,
}

impl Snapshot {
    fn into_pairs(self, py: Python<'_>) -> Vec<Pair<'_>> {
        self.pairs
            .into_iter()
            .zip(self.hashes)
            .map(|((item, priority), hash)| Pair {
                item: item.into_bound(py),
                hash,
                priority,
                given: None,
            })
            .collect()
    }
}

fn ties_name(ties: Ties) -> &'static str {
    match ties {
        Ties::Fifo => "fifo",
        Ties::Lifo => "lifo",
    }
}

/// A number as Python source. `repr(math.inf)` is `inf`, which does not
/// evaluate, so non-finite floats print as `float('inf')`.
fn number_source(py: Python<'_>, number: Number) -> PyResult<String> {
    Ok(match number {
        Number::Int(int) => int.to_string(),
        Number::Float(float) => match float.get() {
            f64::INFINITY => String::from("float('inf')"),
            f64::NEG_INFINITY => String::from("float('-inf')"),
            value => PyFloat::new(py, value).repr()?.to_string(),
        },
    })
}

fn priority_source(py: Python<'_>, priority: &Priority) -> PyResult<String> {
    match priority {
        Priority::Number(number) => number_source(py, *number),
        Priority::Tuple(numbers) => {
            let parts = numbers
                .iter()
                .map(|&n| number_source(py, n))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(match parts.as_slice() {
                [only] => format!("({only},)"),
                _ => format!("({})", parts.join(", ")),
            })
        }
    }
}

fn pairs_to_list<'py>(
    py: Python<'py>,
    pairs: &[(Py<PyAny>, Priority)],
) -> PyResult<Bound<'py, PyList>> {
    let mut tuples = Vec::with_capacity(pairs.len());
    for (item, priority) in pairs {
        let priority = priority_to_python(py, priority)?;
        tuples.push(PyTuple::new(py, [item.clone_ref(py), priority])?);
    }
    PyList::new(py, tuples)
}

#[pymethods]
impl PriorityQueue {
    #[new]
    #[pyo3(
        signature = (items=None, *, reverse=None, ties=None),
        text_signature = "(items=None, *, reverse=None, ties=None)"
    )]
    fn new(
        py: Python<'_>,
        items: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = reverse_from)] reverse: Option<bool>,
        #[pyo3(from_py_with = ties_from)] ties: Option<Ties>,
    ) -> PyResult<Self> {
        let source = match items {
            Some(items) => Self::source(py, items)?,
            None => Source {
                pairs: Vec::new(),
                settings: None,
            },
        };
        // A queue's own settings fill those not given, so that the
        // constructor copies as copy.copy does.
        let (own_reverse, own_ties) = source.settings.unwrap_or((false, Ties::Fifo));
        let queue = Self::empty(reverse.unwrap_or(own_reverse), ties.unwrap_or(own_ties));
        queue.load(py, &source.pairs)?;
        Ok(queue)
    }

    /// Queue an item, or change its priority if it is already queued.
    ///
    /// Cost: O(log n).
    fn push(
        &self,
        py: Python<'_>,
        item: &Bound<'_, PyAny>,
        priority: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let value = priority_from(priority)?;
        let hash = hash_item(item)?;
        self.state.with(py, |state| {
            if let Err(error) = state.queue.check(value.kind()) {
                return Err(Failure::WrongKind {
                    queued: error.queued,
                    offered: priority.clone().unbind(),
                });
            }
            let id = match state.interner.find(item, hash)? {
                Some(id) => id,
                None => state.interner.insert(item, hash),
            };
            state
                .queue
                .push(id, value)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()).into())
        })
    }

    /// Push many pairs in one call. All or nothing.
    ///
    /// items is a mapping of items to priorities, an iterable of
    /// (item, priority) pairs, or another queue, whose items come in the
    /// order they were pushed.
    ///
    /// Cost: O(log n) per pair.
    fn push_many(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<()> {
        // Another queue's settings stay its own: the pairs join this queue
        // under this queue's settings.
        self.load(py, &Self::source(py, items)?.pairs)
    }

    /// Remove and return the first item with its priority.
    ///
    /// Cost: O(log n).
    fn pop(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (item, priority) = self.state.with(py, |state| {
            let (id, priority) = state.queue.pop().ok_or(Failure::Empty("pop"))?;
            Ok((state.interner.release(py, id), priority))
        })?;
        Ok((item, priority_to_python(py, &priority)?))
    }

    /// Return the first item with its priority, leaving it queued.
    ///
    /// Cost: O(1).
    fn peek(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (item, priority) = self.state.with(py, |state| {
            let (id, priority) = state.queue.peek().ok_or(Failure::Empty("peek"))?;
            Ok((state.interner.item(id).clone_ref(py), priority.clone()))
        })?;
        Ok((item, priority_to_python(py, &priority)?))
    }

    /// Remove and return up to n items with their priorities, in pop order.
    ///
    /// Cost: O(log n) per item.
    fn pop_many<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = count_from)] n: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        let pairs = self.state.with(py, |state| {
            let queue = &mut state.queue;
            let popped = if n.min(queue.len()) >= DETACH_AT {
                py.detach(|| queue.pop_many(n))
            } else {
                queue.pop_many(n)
            };
            Ok(popped
                .into_iter()
                .map(|(id, p)| (state.interner.release(py, id), p))
                .collect::<Vec<_>>())
        })?;
        pairs_to_list(py, &pairs)
    }

    /// Remove and return every item due by limit: at or below it, or at or
    /// above it when the queue was made with reverse=True.
    ///
    /// Cost: O(log n) per item.
    fn pop_through<'py>(
        &self,
        py: Python<'py>,
        limit: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let value = priority_from(limit)?;
        let pairs = self.state.with(py, |state| {
            let popped = state
                .queue
                .pop_through(&value)
                .map_err(|error| Failure::WrongKind {
                    queued: error.queued,
                    offered: limit.clone().unbind(),
                })?;
            Ok(popped
                .into_iter()
                .map(|(id, p)| (state.interner.release(py, id), p))
                .collect::<Vec<_>>())
        })?;
        pairs_to_list(py, &pairs)
    }

    /// Remove an item and return its priority.
    ///
    /// Cost: O(log n).
    fn remove(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let hash = hash_item(item)?;
        let priority = self.state.with(py, |state| {
            let id = state
                .interner
                .find(item, hash)?
                .ok_or_else(|| Failure::Missing(item.clone().unbind()))?;
            let priority = state.queue.remove(id).expect("an interned id is queued");
            let item = state.interner.release(py, id);
            state.garbage.push(item);
            Ok(priority)
        })?;
        priority_to_python(py, &priority)
    }

    /// The (item, priority) pairs in pop order, leaving them queued.
    ///
    /// Cost: O(n log n).
    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let snapshot = self.snapshot(py, true)?;
        pairs_to_list(py, &snapshot.pairs)
    }

    /// Remove every item.
    ///
    /// Cost: O(n).
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.state.with(py, |state| {
            state.queue.clear();
            let items = state.interner.clear();
            state.garbage.extend(items);
            Ok(())
        })
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.state.with(py, |state| Ok(state.queue.len()))
    }

    fn __contains__(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        let hash = hash_item(item)?;
        self.state
            .with(py, |state| Ok(state.interner.find(item, hash)?.is_some()))
    }

    fn __getitem__(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let hash = hash_item(item)?;
        let priority = self.state.with(py, |state| {
            let id = state
                .interner
                .find(item, hash)?
                .ok_or_else(|| Failure::Missing(item.clone().unbind()))?;
            Ok(state
                .queue
                .get(id)
                .expect("an interned id is queued")
                .clone())
        })?;
        priority_to_python(py, &priority)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let snapshot = self.snapshot(py, true)?;
        let items = snapshot.pairs.into_iter().map(|(item, _)| item);
        Ok(PyList::new(py, items)?.try_iter()?.into_any())
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        if std::ptr::eq(self, other) {
            return Ok(true);
        }
        let mine = self.snapshot(py, true)?;
        let theirs = other.snapshot(py, true)?;
        if mine.reverse != theirs.reverse
            || mine.ties != theirs.ties
            || mine.pairs.len() != theirs.pairs.len()
        {
            return Ok(false);
        }
        for ((a, p), (b, q)) in mine.pairs.iter().zip(&theirs.pairs) {
            if p != q {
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
            let snapshot = slf.get().snapshot(py, false)?;
            let mut arguments = Vec::new();
            if !snapshot.pairs.is_empty() {
                let mut pairs = Vec::with_capacity(snapshot.pairs.len());
                for (item, priority) in &snapshot.pairs {
                    let item = item.bind(py).repr()?;
                    pairs.push(format!("({item}, {})", priority_source(py, priority)?));
                }
                arguments.push(format!("[{}]", pairs.join(", ")));
            }
            if snapshot.reverse {
                arguments.push(String::from("reverse=True"));
            }
            if snapshot.ties != Ties::Fifo {
                arguments.push(format!("ties='{}'", ties_name(snapshot.ties)));
            }
            let name = slf.get_type().name()?;
            Ok(format!("{name}({})", arguments.join(", ")))
        })
    }

    /// How pickle and copy rebuild this queue: an empty queue with its
    /// settings, then its pairs in push order as state.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        // Pickle and deepcopy record the empty queue before they copy the
        // state, so an item that refers back to its queue gets the new one.
        // A partial of the class names it by its public path under every
        // protocol, where copyreg.__newobj_ex__ names its compiled base under
        // protocols 2 and 3.
        static PARTIAL: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        let py = slf.py();
        let partial = PARTIAL.import(py, "functools", "partial")?;
        let snapshot = slf.get().snapshot(py, false)?;
        let keywords = PyDict::new(py);
        keywords.set_item("reverse", snapshot.reverse)?;
        keywords.set_item("ties", ties_name(snapshot.ties))?;
        let make = partial.call((slf.get_type(),), Some(&keywords))?;
        let pairs = pairs_to_list(py, &snapshot.pairs)?;
        (make, PyTuple::empty(py), pairs).into_pyobject(py)
    }

    /// Loads the pairs that `__reduce__` saved into the queue it made.
    fn __setstate__(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        self.load(py, &pairs_from(state)?)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        let Some(state) = self.state.try_lock() else {
            return Ok(());
        };
        for item in state.interner.objects() {
            visit.call(item)?;
        }
        for item in &state.garbage {
            visit.call(item)?;
        }
        Ok(())
    }

    fn __clear__(&self) {
        let items = {
            let Some(mut state) = self.state.try_lock() else {
                return;
            };
            state.queue.clear();
            let mut items = state.interner.clear();
            items.append(&mut state.garbage);
            items
        };
        // Dropped after unlocking, since dropping runs the items' own code.
        drop(items);
    }

    #[classmethod]
    #[pyo3(signature = (item, /))]
    fn __class_getitem__(cls: &Bound<'_, PyType>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        Ok(PyGenericAlias::new(cls.py(), cls.as_any(), item)?
            .into_any()
            .unbind())
    }
}
