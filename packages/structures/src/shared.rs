//! What every binding in this crate needs: interning Python objects to
//! dense ids, one lock per object that refuses re-entry, exact numbers, and
//! messages that quote the offending value.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

use aloy_structures_core::number::{NotNan, Number};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::{MutexExt, PyOnceLock};
use pyo3::types::{PyFloat, PyInt, PyList, PyTuple, PyType};

/// Ends a hash chain.
const NONE: usize = usize::MAX;

/// Longest `repr` quoted in an error message.
pub(crate) const REPR_LIMIT: usize = 80;

/// Pure-Rust work on fewer items than this keeps the interpreter. Detaching
/// and attaching again can cost more than the work, and as much as a switch
/// interval when other threads are waiting for the interpreter.
pub(crate) const DETACH_AT: usize = 10_000;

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
        self.write_i64(value as i64);
    }

    fn write_i64(&mut self, value: i64) {
        // Python hashes small ints to themselves, so fold the high bits of
        // the product down: the table indexes by the low bits.
        let mixed = (value as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = mixed ^ (mixed >> 32);
    }
}

/// The value of an exact int that fits in 64 bits. Such an item is found by
/// its value, without calling `__eq__` or reading the stored object, which
/// is most of the cost of a lookup in a large set.
fn int_key(item: &Bound<'_, PyAny>) -> Option<i64> {
    if item.is_exact_instance_of::<PyInt>() {
        item.extract().ok()
    } else {
        None
    }
}

/// Gives each distinct item a small id, reusing the ids of items that
/// leave. Equal items share an id, as equal keys share a dict entry.
#[derive(Default)]
pub(crate) struct Interner {
    items: Vec<Option<Py<PyAny>>>,
    hashes: Vec<isize>,
    /// The next id with the same hash, or `NONE`.
    next: Vec<usize>,
    heads: HashMap<isize, usize, BuildHasherDefault<PyHashHasher>>,
    /// The ids of exact ints, by value. They are in the hash chains too,
    /// where items of other types that equal them, such as `1.0` and
    /// `True`, find them.
    ints: HashMap<i64, usize, BuildHasherDefault<PyHashHasher>>,
    free: Vec<usize>,
}

impl Interner {
    pub(crate) fn item(&self, id: usize) -> &Py<PyAny> {
        self.items[id].as_ref().expect("a live id holds an item")
    }

    /// Every item held, for the garbage collector.
    pub(crate) fn objects(&self) -> impl Iterator<Item = &Py<PyAny>> {
        self.items.iter().flatten()
    }

    /// The id of an item equal to this one. Calls `__eq__` only on items
    /// with the same hash that are not the same object.
    pub(crate) fn find(&self, item: &Bound<'_, PyAny>, hash: isize) -> PyResult<Option<usize>> {
        // An int missing here may still equal a float or a bool stored
        // under the same hash, so a miss goes on to the chain.
        if let Some(value) = int_key(item)
            && let Some(&id) = self.ints.get(&value)
        {
            return Ok(Some(id));
        }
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

    /// Stores an item that `find` did not find.
    pub(crate) fn insert(&mut self, item: &Bound<'_, PyAny>, hash: isize) -> usize {
        let value = int_key(item);
        let item = item.clone().unbind();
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
        if let Some(value) = value {
            self.ints.insert(value, id);
        }
        id
    }

    /// Makes `id` the head of its hash chain, or ends the chain if `NONE`.
    fn set_head(&mut self, hash: isize, id: usize) {
        if id == NONE {
            self.heads.remove(&hash);
        } else {
            self.heads.insert(hash, id);
        }
    }

    /// Removes an id's entry by value, if its item is an exact int.
    fn forget_int(&mut self, py: Python<'_>, id: usize) {
        if let Some(value) = int_key(self.item(id).bind(py)) {
            self.ints.remove(&value);
        }
    }

    /// Forgets an id and hands back its item, to be dropped after unlocking.
    pub(crate) fn release(&mut self, py: Python<'_>, id: usize) -> Py<PyAny> {
        self.forget_int(py, id);
        let hash = self.hashes[id];
        let after = self.next[id];
        let head = self.heads.get(&hash).copied().unwrap_or(NONE);
        if head == id {
            self.set_head(hash, after);
        } else if head != NONE {
            let mut previous = head;
            while self.next[previous] != id {
                previous = self.next[previous];
            }
            self.next[previous] = after;
        }
        self.free.push(id);
        self.items[id].take().expect("a released id holds an item")
    }

    /// One more than the highest id given out.
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    /// The hash an id's item was stored under.
    pub(crate) fn hash(&self, id: usize) -> isize {
        self.hashes[id]
    }

    /// Forgets every id from `len` on and hands back their items, to be
    /// dropped after unlocking. It undoes a call that failed partway, for a
    /// binding that never releases ids, so that its ids stay dense.
    pub(crate) fn truncate(&mut self, py: Python<'_>, len: usize) -> Vec<Py<PyAny>> {
        debug_assert!(
            self.free.is_empty(),
            "truncate is for ids that are never released"
        );
        let mut items = Vec::with_capacity(self.items.len().saturating_sub(len));
        while self.items.len() > len {
            let id = self.items.len() - 1;
            self.forget_int(py, id);
            let hash = self.hashes[id];
            // Without releases, the newest id heads its chain.
            debug_assert_eq!(self.heads.get(&hash), Some(&id));
            self.set_head(hash, self.next[id]);
            items.extend(self.items.pop().flatten());
            self.hashes.pop();
            self.next.pop();
        }
        items
    }

    pub(crate) fn clear(&mut self) -> Vec<Py<PyAny>> {
        let items = self.items.drain(..).flatten().collect();
        self.hashes.clear();
        self.next.clear();
        self.heads.clear();
        self.ints.clear();
        self.free.clear();
        items
    }
}

/// The `repr` of an object, whole, to quote as code in a message.
pub(crate) fn repr_of(object: &Bound<'_, PyAny>) -> String {
    object
        .repr()
        .map(|r| r.to_string())
        .unwrap_or_else(|_| String::from("<unprintable>"))
}

/// The `repr` of an object for a message, shortened if long.
pub(crate) fn describe(object: &Bound<'_, PyAny>) -> String {
    let text = repr_of(object);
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

/// What a binding calls a number, for the messages that refuse one.
pub(crate) struct NumberRole {
    /// The noun, as in "a priority cannot be nan".
    pub(crate) name: &'static str,
    /// What to use in place of nan, as advice.
    pub(crate) nan_fix: &'static str,
}

/// Converts an int or a float exactly, or gives `None` for any other type.
/// `bool`, NumPy's numbers and anything with `__index__` count; `Fraction`
/// and `Decimal` do not, because a float would round them silently.
pub(crate) fn number_from(
    object: &Bound<'_, PyAny>,
    role: &NumberRole,
) -> PyResult<Option<Number>> {
    let py = object.py();
    let nan = || {
        PyValueError::new_err(format!(
            "a {} cannot be nan, because nan is neither less than, equal to nor \
             greater than any number; {}",
            role.name, role.nan_fix
        ))
    };
    let overflow = || {
        PyOverflowError::new_err(format!(
            "{} {} is outside the 64-bit range {} to {}; use a float, or a smaller int",
            role.name,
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

/// A number as the Python int or float it went in as.
pub(crate) fn number_to_python(py: Python<'_>, number: Number) -> Py<PyAny> {
    match number {
        Number::Int(int) => int.into_pyobject(py).map(|i| i.into_any().unbind()),
        Number::Float(float) => float.get().into_pyobject(py).map(|f| f.into_any().unbind()),
    }
    .unwrap_or_else(|never| match never {})
}

/// A number as Python source. `repr(math.inf)` is `inf`, which does not
/// evaluate, so non-finite floats print as `float('inf')`.
pub(crate) fn number_source(py: Python<'_>, number: Number) -> PyResult<String> {
    Ok(match number {
        Number::Int(int) => int.to_string(),
        Number::Float(float) => match float.get() {
            f64::INFINITY => String::from("float('inf')"),
            f64::NEG_INFINITY => String::from("float('-inf')"),
            value => PyFloat::new(py, value).repr()?.to_string(),
        },
    })
}

/// Hashes an item before the lock is taken.
pub(crate) fn hash_item(item: &Bound<'_, PyAny>) -> PyResult<isize> {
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

/// A pair: a tuple, or a list of two, which is what JSON gives.
pub(crate) fn pair_of<'py>(
    element: &Bound<'py, PyAny>,
) -> Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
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

/// The two halves of a bulk call's argument, quoted, when the argument was
/// most likely meant as one pair, as in `push_many(("email", 2))`: it is
/// itself a pair, the call refused its first element, and `second` accepts
/// its second half.
///
/// A first half that is a tuple or list was meant as a pair of its own, as
/// in two weighted edges, `[("a", "b", 1.0), ("b", "c", 2.0)]`, where
/// calling the one-pair form would succeed and do the wrong thing. A half
/// too long to quote whole gets no hint either.
pub(crate) fn one_pair(
    argument: &Bound<'_, PyAny>,
    refused: usize,
    second: impl FnOnce(&Bound<'_, PyAny>) -> bool,
) -> Option<(String, String)> {
    if refused != 0 {
        return None;
    }
    let (a, b) = pair_of(argument)?;
    if is_sequence(&a) || !second(&b) {
        return None;
    }
    let (a, b) = (repr_of(&a), repr_of(&b));
    let short = |text: &str| text.chars().count() <= REPR_LIMIT;
    (short(&a) && short(&b)).then_some((a, b))
}

/// Whether an object is a tuple or a list, the two shapes a pair takes.
pub(crate) fn is_sequence(object: &Bound<'_, PyAny>) -> bool {
    object.is_instance_of::<PyTuple>() || object.is_instance_of::<PyList>()
}

thread_local! {
    /// The objects this thread is printing, by address.
    static PRINTING: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// The `repr` that `print` makes of `object`, or `...` when an item asks
/// for it while `object` is being printed on this thread, as a list shows
/// itself inside itself, where printing it again would recurse until
/// Python refused.
pub(crate) fn repr_once(
    object: &Bound<'_, PyAny>,
    print: impl FnOnce() -> PyResult<String>,
) -> PyResult<String> {
    /// Takes the object off the list however printing ends.
    struct Printed(usize);

    impl Drop for Printed {
        fn drop(&mut self) {
            PRINTING.with_borrow_mut(|printing| {
                if let Some(index) = printing.iter().rposition(|&a| a == self.0) {
                    printing.swap_remove(index);
                }
            });
        }
    }

    let address = object.as_ptr().addr();
    let first = PRINTING.with_borrow_mut(|printing| {
        let first = !printing.contains(&address);
        if first {
            printing.push(address);
        }
        first
    });
    if !first {
        return Ok(String::from("..."));
    }
    let _printed = Printed(address);
    print()
}

/// A mark unique to the calling thread while it lives.
fn thread_mark() -> usize {
    thread_local! {
        static MARK: u8 = const { 0 };
    }
    MARK.with(|mark| std::ptr::from_ref(mark).addr())
}

/// The state behind a binding's lock.
pub(crate) trait State {
    /// The error for a call made from inside another call on the same
    /// object, most likely from an item's `__eq__`.
    const REENTERED: &'static str;

    /// What can go wrong under the lock.
    type Failure: Failure;

    /// Objects to drop once the lock is released, because dropping the
    /// last reference runs the object's own code.
    fn garbage(&mut self) -> &mut Vec<Py<PyAny>>;
}

/// What went wrong under the lock, turned into an exception after it.
pub(crate) trait Failure: From<PyErr> {
    fn into_error(self, py: Python<'_>) -> PyErr;
}

/// A binding's state behind one lock, so every call is atomic on
/// free-threaded builds too. Code belonging to the caller's items runs
/// under the lock only where it cannot be avoided: an item's `__eq__`, when
/// two items share a hash.
pub(crate) struct Guarded<S> {
    state: Mutex<S>,
    /// The mark of the thread holding the lock, or 0.
    owner: AtomicUsize,
}

/// The lock, held, with the thread that holds it recorded.
pub(crate) struct Held<'a, S> {
    state: MutexGuard<'a, S>,
    owner: &'a AtomicUsize,
}

impl<S> Deref for Held<'_, S> {
    type Target = S;

    fn deref(&self) -> &S {
        &self.state
    }
}

impl<S> DerefMut for Held<'_, S> {
    fn deref_mut(&mut self) -> &mut S {
        &mut self.state
    }
}

impl<S> Drop for Held<'_, S> {
    fn drop(&mut self) {
        self.owner.store(0, Ordering::Relaxed);
    }
}

impl<S: State> Guarded<S> {
    pub(crate) fn new(state: S) -> Self {
        Self {
            state: Mutex::new(state),
            owner: AtomicUsize::new(0),
        }
    }

    /// Takes the lock, refusing a thread that already holds it: waiting
    /// would never end.
    pub(crate) fn lock(&self, py: Python<'_>) -> PyResult<Held<'_, S>> {
        let me = thread_mark();
        if self.owner.load(Ordering::Relaxed) == me {
            return Err(PyRuntimeError::new_err(S::REENTERED));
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
    pub(crate) fn with<R>(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&mut S) -> Result<R, S::Failure>,
    ) -> PyResult<R> {
        let (result, garbage) = {
            let mut held = self.lock(py)?;
            let result = work(&mut held);
            (result, std::mem::take(held.garbage()))
        };
        drop(garbage);
        result.map_err(|failure| failure.into_error(py))
    }

    /// The state for the garbage collector, unless a call in progress holds
    /// it. Waiting for that call could deadlock, and skipping its items only
    /// keeps them alive until a later collection.
    pub(crate) fn try_lock(&self) -> Option<MutexGuard<'_, S>> {
        match self.state.try_lock() {
            Ok(state) => Some(state),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}
