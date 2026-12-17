//! The binding for `PriorityQueue`: Python items in, dense ids to the core.
//!
//! Every call that touches the queue holds one lock, so each is atomic on
//! free-threaded builds too. Code belonging to the caller's items runs
//! under that lock only where it cannot be avoided: an item's `__eq__`,
//! when two items share a hash. Hashes are taken before locking, objects
//! are dropped and errors formatted after unlocking.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

use aloy_structures_core::priority::{Kind, NotNan, Number, Priority};
use aloy_structures_core::priority_queue::{self as core, Ties};
use pyo3::PyTraverseError;
use pyo3::exceptions::{
    PyIndexError, PyKeyError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::sync::{MutexExt, PyOnceLock};
use pyo3::types::{PyDict, PyFloat, PyGenericAlias, PyInt, PyList, PyString, PyTuple, PyType};

/// Ends a hash chain.
const NONE: usize = usize::MAX;

/// Longest `repr` quoted in an error message.
const REPR_LIMIT: usize = 80;

/// Pure-Rust work on fewer items than this keeps the interpreter. Detaching
/// and attaching again can cost more than the work, and as much as a switch
/// interval when other threads are waiting for the interpreter.
const DETACH_AT: usize = 10_000;

/// Hashes a Python hash. The default SipHash guards against chosen keys,
/// which Python's own dict does not, and costs more than the lookup.
#[derive(Default)]
struct PyHashHasher(u64);

impl Hasher for PyHashHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }

    fn write_isize(&mut self, value: isize) {
        // Python hashes small ints to themselves, so fold the high bits of
        // the product down: the table indexes by the low bits.
        let mixed = (value as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = mixed ^ (mixed >> 32);
    }
}

/// Gives each distinct item a small id, reusing the ids of items that
/// leave. Equal items share an id, as equal keys share a dict entry.
#[derive(Default)]
struct Interner {
    items: Vec<Option<Py<PyAny>>>,
    hashes: Vec<isize>,
    /// The next id with the same hash, or `NONE`.
    next: Vec<usize>,
    heads: HashMap<isize, usize, BuildHasherDefault<PyHashHasher>>,
    free: Vec<usize>,
}

impl Interner {
    fn item(&self, id: usize) -> &Py<PyAny> {
        self.items[id].as_ref().expect("a queued id holds an item")
    }

    /// The id of an item equal to this one. Calls `__eq__` only on items
    /// with the same hash that are not the same object.
    fn find(&self, item: &Bound<'_, PyAny>, hash: isize) -> PyResult<Option<usize>> {
        let mut id = match self.heads.get(&hash) {
            Some(&id) => id,
            None => return Ok(None),
        };
        while id != NONE {
            let stored = self.item(id).bind(item.py());
            if stored.is(item) || stored.eq(item)? {
                return Ok(Some(id));
            }
            id = self.next[id];
        }
        Ok(None)
    }

    fn insert(&mut self, item: Py<PyAny>, hash: isize) -> usize {
        let head = self.heads.get(&hash).copied().unwrap_or(NONE);
        let id = match self.free.pop() {
            Some(id) => {
                self.items[id] = Some(item);
                self.hashes[id] = hash;
                self.next[id] = head;
                id
            }
            None => {
                self.items.push(Some(item));
                self.hashes.push(hash);
                self.next.push(head);
                self.items.len() - 1
            }
        };
        self.heads.insert(hash, id);
        id
    }

    /// Forgets an id and hands back its item, to be dropped after unlocking.
    fn release(&mut self, id: usize) -> Py<PyAny> {
        let hash = self.hashes[id];
        let after = self.next[id];
        if self.heads.get(&hash) == Some(&id) {
            if after == NONE {
                self.heads.remove(&hash);
            } else {
                self.heads.insert(hash, after);
            }
        } else if let Some(&head) = self.heads.get(&hash) {
            let mut previous = head;
            while self.next[previous] != id {
                previous = self.next[previous];
            }
            self.next[previous] = after;
        }
        self.free.push(id);
        self.items[id].take().expect("a released id holds an item")
    }

    fn clear(&mut self) -> Vec<Py<PyAny>> {
        let items = self.items.drain(..).flatten().collect();
        self.hashes.clear();
        self.next.clear();
        self.heads.clear();
        self.free.clear();
        items
    }
}

struct State {
    queue: core::PriorityQueue,
    interner: Interner,
    /// Objects to drop once the lock is released, because dropping the
    /// last reference runs the object's own code.
    garbage: Vec<Py<PyAny>>,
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

/// The `repr` of an object for a message, shortened if long.
fn describe(object: &Bound<'_, PyAny>) -> String {
    let text = object
        .repr()
        .map(|r| r.to_string())
        .unwrap_or_else(|_| String::from("<unprintable>"));
    let shown = if text.chars().count() > REPR_LIMIT {
        let cut: String = text.chars().take(REPR_LIMIT - 3).collect();
        format!("{cut}...")
    } else {
        text
    };
    let kind = object
        .get_type()
        .qualname()
        .map(|n| n.to_string())
        .unwrap_or_default();
    format!("{shown} ({kind})")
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

impl Failure {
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

/// A mark unique to the calling thread while it lives.
fn thread_mark() -> usize {
    thread_local! {
        static MARK: u8 = const { 0 };
    }
    MARK.with(|mark| std::ptr::from_ref(mark).addr())
}

/// The lock, held, with the thread that holds it recorded.
struct Held<'a> {
    state: MutexGuard<'a, State>,
    owner: &'a AtomicUsize,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.owner.store(0, Ordering::Relaxed);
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

/// Hashes an item before the lock is taken.
fn hash_item(item: &Bound<'_, PyAny>) -> PyResult<isize> {
    item.hash().map_err(|error| {
        let py = item.py();
        if !error.is_instance_of::<PyTypeError>(py) {
            return error;
        }
        let ours = PyTypeError::new_err(format!(
            "an item must be hashable, as a dict key must, but {} is not; \
             use a hashable form of it, such as a tuple in place of a list",
            describe(item)
        ));
        ours.set_cause(py, Some(error));
        ours
    })
}

/// An `(item, priority)` pair: a tuple, or a list of two, which is what
/// JSON gives.
fn pair_of<'py>(element: &Bound<'py, PyAny>) -> Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    if let Ok(tuple) = element.cast::<PyTuple>() {
        if tuple.len() == 2 {
            return Some((tuple.get_item(0).ok()?, tuple.get_item(1).ok()?));
        }
    } else if let Ok(list) = element.cast::<PyList>()
        && list.len() == 2
    {
        return Some((list.get_item(0).ok()?, list.get_item(1).ok()?));
    }
    None
}

/// Reads `items` as a mapping of items to priorities, or as pairs.
fn pairs_from<'py>(
    items: &Bound<'py, PyAny>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let source = if let Ok(dict) = items.cast::<PyDict>() {
        dict.items().into_any()
    } else if items.hasattr("keys")? {
        items.call_method0("items")?
    } else {
        items.clone()
    };
    let not_pairs = |index: usize, element: &Bound<'py, PyAny>| {
        PyTypeError::new_err(format!(
            "items must be a mapping of items to priorities, or an iterable of \
             (item, priority) pairs, but element {index} is {}; make each pair a \
             tuple, or a list of two",
            describe(element)
        ))
    };
    let iterator = source.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "items must be a mapping of items to priorities, or an iterable of \
             (item, priority) pairs, but got {}; pass a dict, such as {{'email': 2}}, \
             or a list of pairs, such as [('email', 2)]",
            describe(items)
        ))
    })?;
    let mut pairs = Vec::new();
    for (index, element) in iterator.enumerate() {
        let element = element?;
        pairs.push(pair_of(&element).ok_or_else(|| not_pairs(index, &element))?);
    }
    Ok(pairs)
}

/// Reads `reverse`. Any int is accepted, as `sorted` accepts one.
fn reverse_from(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    if object.is_instance_of::<PyInt>() {
        return object.is_truthy();
    }
    Err(PyTypeError::new_err(format!(
        "reverse must be True or False, but got {}; pass reverse=True to pop the \
         largest priority first, or reverse=False for the smallest",
        describe(object)
    )))
}

fn ties_from(object: &Bound<'_, PyAny>) -> PyResult<Ties> {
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
        "fifo" => Ok(Ties::Fifo),
        "lifo" => Ok(Ties::Lifo),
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
    state: Mutex<State>,
    /// The mark of the thread holding the lock, or 0.
    owner: AtomicUsize,
}

impl PriorityQueue {
    fn lock(&self, py: Python<'_>) -> PyResult<Held<'_>> {
        let me = thread_mark();
        if self.owner.load(Ordering::Relaxed) == me {
            return Err(PyRuntimeError::new_err(
                "a PriorityQueue was used from inside one of its own calls, most likely \
                 from an item's __eq__; an item's __eq__ must not use the queue that holds it",
            ));
        }
        let state = self
            .state
            .lock_py_attached(py)
            .unwrap_or_else(PoisonError::into_inner);
        self.owner.store(me, Ordering::Relaxed);
        Ok(Held {
            state,
            owner: &self.owner,
        })
    }

    /// Runs `work` under the lock, then drops garbage and raises any
    /// failure once the lock is released.
    fn with_state<R>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&mut State) -> Result<R, Failure>,
    ) -> PyResult<R> {
        let (result, garbage) = {
            let mut held = self.lock(py)?;
            let result = work(&mut held.state);
            (result, std::mem::take(&mut held.state.garbage))
        };
        drop(garbage);
        result.map_err(|failure| failure.into_error(py))
    }

    fn push_pairs(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut prepared = Vec::new();
        for (item, priority) in pairs_from(items)? {
            let value = priority_from(&priority)?;
            let hash = hash_item(&item)?;
            prepared.push((item, hash, priority, value));
        }
        self.with_state(py, |state| {
            if let Some((_, _, _, first)) = prepared.first() {
                let kind = state.queue.kind().unwrap_or(first.kind());
                if let Some((_, _, offered, _)) = prepared.iter().find(|p| p.3.kind() != kind) {
                    let offered = offered.clone().unbind();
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
            let mut pairs = Vec::with_capacity(prepared.len());
            for (item, hash, _, value) in &prepared {
                let id = match state.interner.find(item, *hash) {
                    Ok(Some(id)) => id,
                    Ok(None) => {
                        let id = state.interner.insert(item.clone().unbind(), *hash);
                        fresh.push(id);
                        id
                    }
                    Err(error) => {
                        for id in fresh {
                            let item = state.interner.release(id);
                            state.garbage.push(item);
                        }
                        return Err(error.into());
                    }
                };
                pairs.push((id, value.clone()));
            }
            let queue = &mut state.queue;
            let pushed = if pairs.len() >= DETACH_AT {
                py.detach(|| queue.push_many(pairs))
            } else {
                queue.push_many(pairs)
            };
            pushed.map_err(|e| PyRuntimeError::new_err(e.to_string()).into())
        })
    }

    /// The queued pairs, in pop order or in push order, copied out so that
    /// they can be compared or printed without the lock.
    fn snapshot(&self, py: Python<'_>, pop_order: bool) -> PyResult<Snapshot> {
        self.with_state(py, |state| {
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
            let pairs = entries
                .into_iter()
                .map(|(id, p)| (state.interner.item(id).clone_ref(py), p.clone()))
                .collect();
            Ok(Snapshot {
                pairs,
                reverse: state.queue.reverse(),
                ties: state.queue.ties(),
            })
        })
    }
}

struct Snapshot {
    pairs: Vec<(Py<PyAny>, Priority)>,
    reverse: bool,
    ties: Ties,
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
        signature = (items=None, *, reverse=false, ties=Ties::Fifo),
        text_signature = "(items=None, *, reverse=False, ties='fifo')"
    )]
    fn new(
        py: Python<'_>,
        items: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = reverse_from)] reverse: bool,
        #[pyo3(from_py_with = ties_from)] ties: Ties,
    ) -> PyResult<Self> {
        let queue = Self {
            state: Mutex::new(State {
                queue: core::PriorityQueue::new(reverse, ties),
                interner: Interner::default(),
                garbage: Vec::new(),
            }),
            owner: AtomicUsize::new(0),
        };
        if let Some(items) = items {
            queue.push_pairs(py, items)?;
        }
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
        self.with_state(py, |state| {
            if let Err(error) = state.queue.check(value.kind()) {
                return Err(Failure::WrongKind {
                    queued: error.queued,
                    offered: priority.clone().unbind(),
                });
            }
            let id = match state.interner.find(item, hash)? {
                Some(id) => id,
                None => state.interner.insert(item.clone().unbind(), hash),
            };
            state
                .queue
                .push(id, value)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()).into())
        })
    }

    /// Push many pairs in one call: a mapping of items to priorities, or an
    /// iterable of (item, priority) pairs. All or nothing.
    ///
    /// Cost: O(log n) per pair.
    fn push_many(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<()> {
        self.push_pairs(py, items)
    }

    /// Remove and return the first item with its priority.
    ///
    /// Cost: O(log n).
    fn pop(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (item, priority) = self.with_state(py, |state| {
            let (id, priority) = state.queue.pop().ok_or(Failure::Empty("pop"))?;
            Ok((state.interner.release(id), priority))
        })?;
        Ok((item, priority_to_python(py, &priority)?))
    }

    /// Return the first item with its priority, leaving it queued.
    ///
    /// Cost: O(1).
    fn peek(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (item, priority) = self.with_state(py, |state| {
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
        let pairs = self.with_state(py, |state| {
            let queue = &mut state.queue;
            let popped = if n.min(queue.len()) >= DETACH_AT {
                py.detach(|| queue.pop_many(n))
            } else {
                queue.pop_many(n)
            };
            Ok(popped
                .into_iter()
                .map(|(id, p)| (state.interner.release(id), p))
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
        let pairs = self.with_state(py, |state| {
            let popped = state
                .queue
                .pop_through(&value)
                .map_err(|error| Failure::WrongKind {
                    queued: error.queued,
                    offered: limit.clone().unbind(),
                })?;
            Ok(popped
                .into_iter()
                .map(|(id, p)| (state.interner.release(id), p))
                .collect::<Vec<_>>())
        })?;
        pairs_to_list(py, &pairs)
    }

    /// Remove an item and return its priority.
    ///
    /// Cost: O(log n).
    fn remove(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let hash = hash_item(item)?;
        let priority = self.with_state(py, |state| {
            let id = state
                .interner
                .find(item, hash)?
                .ok_or_else(|| Failure::Missing(item.clone().unbind()))?;
            let priority = state.queue.remove(id).expect("an interned id is queued");
            let item = state.interner.release(id);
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
        self.with_state(py, |state| {
            state.queue.clear();
            let items = state.interner.clear();
            state.garbage.extend(items);
            Ok(())
        })
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_state(py, |state| Ok(state.queue.len()))
    }

    fn __contains__(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        let hash = hash_item(item)?;
        self.with_state(py, |state| Ok(state.interner.find(item, hash)?.is_some()))
    }

    fn __getitem__(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let hash = hash_item(item)?;
        let priority = self.with_state(py, |state| {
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
        self.push_pairs(py, state)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        // A call in progress holds the lock, and waiting for it here could
        // deadlock. Skipping its items only keeps them alive until a later
        // collection.
        let state = match self.state.try_lock() {
            Ok(state) => state,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return Ok(()),
        };
        for item in state.interner.items.iter().flatten() {
            visit.call(item)?;
        }
        for item in &state.garbage {
            visit.call(item)?;
        }
        Ok(())
    }

    fn __clear__(&self) {
        let items = {
            let mut state = match self.state.try_lock() {
                Ok(state) => state,
                Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
                Err(TryLockError::WouldBlock) => return,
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
