//! The binding for `DisjointSet`: Python items in, dense ids to the core.
//!
//! Every call that touches the set holds one lock, so each is atomic on
//! free-threaded builds too. Hashes are taken before locking, objects are
//! dropped, sets built and errors formatted after unlocking.
//!
//! Items are never released, so the interner's ids are dense and are the
//! core's ids: an item's id is its place in the order items were added.

use aloy_structures_core::disjoint_set as core;
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyGenericAlias, PyList, PySet, PyString, PyTuple, PyType};

use crate::shared::{
    self, DETACH_AT, Guarded, Interner, describe, hash_item, is_sequence, one_pair, pair_of,
};

struct State {
    set: core::DisjointSet,
    interner: Interner,
    garbage: Vec<Py<PyAny>>,
}

impl State {
    /// The id of an item, adding it to the interner if it is new. The core
    /// learns of new ids in `grow`.
    fn intern(&mut self, item: &Bound<'_, PyAny>, hash: isize) -> PyResult<usize> {
        Ok(match self.interner.find(item, hash)? {
            Some(id) => id,
            None => self.interner.insert(item, hash),
        })
    }

    /// Forgets the ids interned from `mark` on, after a failure.
    fn undo(&mut self, py: Python<'_>, mark: usize) {
        let items = self.interner.truncate(py, mark);
        self.garbage.extend(items);
    }

    /// Gives the core a group of one for every id interned since it last
    /// grew.
    fn grow(&mut self) {
        let fresh = self.interner.len() - self.set.len();
        self.set.extend(fresh);
    }

    /// The id of an item already added, or a `KeyError` for it.
    fn known(&self, item: &Bound<'_, PyAny>, hash: isize) -> Result<usize, Failure> {
        self.interner
            .find(item, hash)?
            .ok_or_else(|| Failure::Missing(item.clone().unbind()))
    }
}

impl shared::State for State {
    const REENTERED: &'static str = "a DisjointSet was used from inside one of its own calls, \
         most likely from an item's __eq__; an item's __eq__ must not use the set that holds it";

    type Failure = Failure;

    fn garbage(&mut self) -> &mut Vec<Py<PyAny>> {
        &mut self.garbage
    }
}

/// What went wrong under the lock, turned into an exception after it.
enum Failure {
    Python(PyErr),
    Missing(Py<PyAny>),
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
            Self::Missing(item) => PyKeyError::new_err(format!(
                "{} is not in the DisjointSet, and only an item already added has a group; \
                 add it with add or merge first, or check `item in ds` before asking",
                describe(item.bind(py))
            )),
        }
    }
}

/// Items to add, each with its hash, and pairs of indices into them to
/// merge. Every call that writes is one of these, so each is all or nothing
/// in the same way.
#[derive(Default)]
struct Load<'py> {
    items: Vec<(Bound<'py, PyAny>, isize)>,
    merges: Vec<(usize, usize)>,
}

impl<'py> Load<'py> {
    fn item(&mut self, item: Bound<'py, PyAny>) -> PyResult<usize> {
        let hash = hash_item(&item)?;
        self.items.push((item, hash));
        Ok(self.items.len() - 1)
    }

    /// The items and merges that rebuild a snapshot's groups: each item
    /// merged into its representative. Given first, the representative
    /// keeps its place, since the item joining it is a group of one and
    /// the core keeps the first argument's root on a tie.
    fn from_snapshot(py: Python<'py>, snapshot: Snapshot) -> Self {
        let items = snapshot
            .items
            .into_iter()
            .map(|item| item.into_bound(py))
            .zip(snapshot.hashes)
            .collect();
        let merges = snapshot
            .roots
            .into_iter()
            .enumerate()
            .filter(|&(id, root)| id != root)
            .map(|(id, root)| (root, id))
            .collect();
        Self { items, merges }
    }
}

/// Reads an iterable of pairs for `call`, whose one-pair form is `single`.
/// `takes` names everything `call` accepts, for the message that refuses
/// something else.
fn pairs_into<'py>(
    load: &mut Load<'py>,
    pairs: &Bound<'py, PyAny>,
    call: &str,
    single: &str,
    takes: &str,
) -> PyResult<()> {
    let iterator = pairs.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{call} takes {takes}, but got {}; for one pair, call {single}(a, b)",
            describe(pairs)
        ))
    })?;
    for (index, element) in iterator.enumerate() {
        let element = element?;
        let (a, b) = pair_of(&element).ok_or_else(|| {
            let fix = match one_pair(pairs, index, |b| !is_sequence(b)) {
                Some((a, b)) => format!("for one pair, call {single}({a}, {b})"),
                None => String::from("make each pair a tuple, or a list of two"),
            };
            PyTypeError::new_err(format!(
                "{call} takes (a, b) pairs, but element {index} is {}; {fix}",
                describe(&element)
            ))
        })?;
        let a = load.item(a)?;
        let b = load.item(b)?;
        load.merges.push((a, b));
    }
    Ok(())
}

/// Reads the constructor's groups: an iterable of iterables of items.
fn groups_into<'py>(load: &mut Load<'py>, groups: &Bound<'py, PyAny>) -> PyResult<()> {
    if is_text(groups) {
        let source = groups.repr().map(|r| r.to_string()).unwrap_or_default();
        return Err(PyTypeError::new_err(format!(
            "groups must be an iterable of groups, each an iterable of items, but got \
             {}, whose characters would each become a group; pass [[{source}]] to \
             make it one item, or add items on their own with add_many",
            describe(groups)
        )));
    }
    let iterator = groups.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "groups must be an iterable of groups, each an iterable of items, such as \
             [['a', 'b'], ['c']], or another DisjointSet, but got {}",
            describe(groups)
        ))
    })?;
    for (index, group) in iterator.enumerate() {
        let group = group?;
        let source = || group.repr().map(|r| r.to_string()).unwrap_or_default();
        if is_text(&group) {
            return Err(PyTypeError::new_err(format!(
                "group {index} is {}, but a string or bytes is not taken as a group, \
                 because its characters would become the items; wrap it in a list, as \
                 [{}], to make it one item",
                describe(&group),
                source()
            )));
        }
        let members = group.try_iter().map_err(|_| {
            PyTypeError::new_err(format!(
                "group {index} is {}, but each group must be an iterable of items; wrap a \
                 single item in a list, as [{}], or add items on their own with add_many",
                describe(&group),
                source()
            ))
        })?;
        let mut first = None;
        for member in members {
            let id = load.item(member?)?;
            match first {
                None => first = Some(id),
                Some(first) => load.merges.push((first, id)),
            }
        }
    }
    Ok(())
}

/// Whether an object is a string or bytes, which iterate their characters
/// or ints, where a caller handing one in meant it as a single item.
fn is_text(object: &Bound<'_, PyAny>) -> bool {
    object.is_instance_of::<PyString>()
        || object.is_instance_of::<PyBytes>()
        || object.is_instance_of::<PyByteArray>()
}

/// A set's items in the order they were added, with their hashes, and
/// each one's representative as an index into them, copied out under its
/// lock.
struct Snapshot {
    items: Vec<Py<PyAny>>,
    hashes: Vec<isize>,
    roots: Vec<usize>,
}

/// Reads the state `__reduce__` saves: the items, then each one's
/// representative as an index into them.
fn snapshot_from(state: &Bound<'_, PyAny>) -> PyResult<Snapshot> {
    let invalid = || {
        PyTypeError::new_err(format!(
            "a DisjointSet's state is a pair of lists, its items in the order they were \
             added and the index of each one's representative, but got {}; rebuild a set \
             from its groups instead, as DisjointSet(ds.groups())",
            describe(state)
        ))
    };
    let (items, roots) = pair_of(state).ok_or_else(invalid)?;
    let items: Vec<Bound<'_, PyAny>> = items.extract().map_err(|_| invalid())?;
    let roots: Vec<usize> = roots.extract().map_err(|_| invalid())?;
    if roots.len() != items.len() {
        return Err(PyValueError::new_err(format!(
            "a DisjointSet's state needs one representative for each item, but has {} \
             items and {} representatives; rebuild a set from its groups instead, as \
             DisjointSet(ds.groups())",
            items.len(),
            roots.len()
        )));
    }
    if let Some(&root) = roots.iter().find(|&&root| root >= items.len()) {
        return Err(PyValueError::new_err(format!(
            "a DisjointSet's state names representative {root}, but its items are \
             numbered 0 to {}; rebuild a set from its groups instead, as \
             DisjointSet(ds.groups())",
            items.len().saturating_sub(1)
        )));
    }
    let hashes = items.iter().map(hash_item).collect::<PyResult<_>>()?;
    let items = items.into_iter().map(Bound::unbind).collect();
    Ok(Snapshot {
        items,
        hashes,
        roots,
    })
}

/// Groups that merge, with a fast answer to whether two items share a
/// group. The private compiled class behind `aloy.structures.DisjointSet`.
#[pyclass(frozen, subclass, module = "aloy.structures._core")]
pub struct DisjointSet {
    state: Guarded<State>,
}

impl DisjointSet {
    fn empty() -> Self {
        Self {
            state: Guarded::new(State {
                set: core::DisjointSet::new(),
                interner: Interner::default(),
                garbage: Vec::new(),
            }),
        }
    }

    /// Adds the load's items, then merges its pairs, and returns how many
    /// merges joined two groups. Every item is interned before the core
    /// changes, and a failure undoes the interning, so a load that fails
    /// changes nothing.
    fn load(&self, py: Python<'_>, load: Load<'_>) -> PyResult<usize> {
        self.state.with(py, |state| {
            let mark = state.interner.len();
            let mut ids = Vec::with_capacity(load.items.len());
            for (item, hash) in &load.items {
                match state.intern(item, *hash) {
                    Ok(id) => ids.push(id),
                    Err(error) => {
                        state.undo(py, mark);
                        return Err(error.into());
                    }
                }
            }
            state.grow();
            let large = load.items.len() >= DETACH_AT;
            let set = &mut state.set;
            let merges = load.merges;
            let work = move || set.merge_many(merges.into_iter().map(|(a, b)| (ids[a], ids[b])));
            Ok(if large { py.detach(work) } else { work() })
        })
    }

    fn snapshot(&self, py: Python<'_>) -> PyResult<Snapshot> {
        self.state.with(py, |state| {
            let set = &mut state.set;
            let roots = if set.len() >= DETACH_AT {
                py.detach(|| set.roots())
            } else {
                set.roots()
            };
            let interner = &state.interner;
            let items = (0..roots.len())
                .map(|id| interner.item(id).clone_ref(py))
                .collect();
            let hashes = (0..roots.len()).map(|id| interner.hash(id)).collect();
            Ok(Snapshot {
                items,
                hashes,
                roots,
            })
        })
    }

    /// Every group as lists of items, in the order `groups()` gives.
    fn grouped(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        self.state.with(py, |state| {
            let set = &mut state.set;
            let groups = if set.len() >= DETACH_AT {
                py.detach(|| set.groups())
            } else {
                set.groups()
            };
            let interner = &state.interner;
            Ok(groups
                .into_iter()
                .map(|ids| {
                    ids.into_iter()
                        .map(|id| interner.item(id).clone_ref(py))
                        .collect()
                })
                .collect())
        })
    }

    /// A source of groups for `merge_many`: another set, or pairs.
    fn pairs_load<'py>(py: Python<'py>, pairs: &Bound<'py, PyAny>) -> PyResult<Load<'py>> {
        if let Ok(other) = pairs.cast::<DisjointSet>() {
            return Ok(Load::from_snapshot(py, other.get().snapshot(py)?));
        }
        let mut load = Load::default();
        pairs_into(
            &mut load,
            pairs,
            "merge_many",
            "merge",
            "an iterable of (a, b) pairs, or another DisjointSet",
        )?;
        Ok(load)
    }
}

#[pymethods]
impl DisjointSet {
    #[new]
    #[pyo3(signature = (groups=None), text_signature = "(groups=None)")]
    fn new(py: Python<'_>, groups: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let set = Self::empty();
        if let Some(groups) = groups {
            let load = if let Ok(other) = groups.cast::<DisjointSet>() {
                Load::from_snapshot(py, other.get().snapshot(py)?)
            } else {
                let mut load = Load::default();
                groups_into(&mut load, groups)?;
                load
            };
            set.load(py, load)?;
        }
        Ok(set)
    }

    /// Add an item as a group of one. Adding an item already there does
    /// nothing.
    ///
    /// Cost: O(1).
    fn add(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<()> {
        let hash = hash_item(item)?;
        self.state.with(py, |state| {
            state.intern(item, hash)?;
            state.grow();
            Ok(())
        })
    }

    /// Add many items, each as a group of one, in one call. All or nothing.
    /// As with set.update, a string adds its characters.
    ///
    /// Cost: O(1) per item.
    fn add_many(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<()> {
        let iterator = items.try_iter().map_err(|_| {
            PyTypeError::new_err(format!(
                "add_many takes an iterable of hashable items, but got {}; for one \
                 item, call add({})",
                describe(items),
                items.repr().map(|r| r.to_string()).unwrap_or_default()
            ))
        })?;
        let mut load = Load::default();
        for item in iterator {
            load.item(item?)?;
        }
        self.load(py, load)?;
        Ok(())
    }

    /// Join the groups of a and b, adding either if it is new, and return
    /// whether two groups became one.
    ///
    /// Cost: near constant, amortised.
    fn merge(&self, py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
        let (hash_a, hash_b) = (hash_item(a)?, hash_item(b)?);
        self.state.with(py, |state| {
            let mark = state.interner.len();
            let a = state.intern(a, hash_a)?;
            let b = match state.intern(b, hash_b) {
                Ok(b) => b,
                Err(error) => {
                    state.undo(py, mark);
                    return Err(error.into());
                }
            };
            state.grow();
            Ok(state.set.merge(a, b))
        })
    }

    /// Merge many (a, b) pairs, or another set's groups, in one call, and
    /// return how many joined two groups. All or nothing.
    ///
    /// Cost: near constant per pair, amortised.
    fn merge_many(&self, py: Python<'_>, pairs: &Bound<'_, PyAny>) -> PyResult<usize> {
        let load = Self::pairs_load(py, pairs)?;
        self.load(py, load)
    }

    /// Whether a and b share a group.
    ///
    /// Cost: near constant, amortised.
    fn connected(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let (hash_a, hash_b) = (hash_item(a)?, hash_item(b)?);
        self.state.with(py, |state| {
            let a = state.known(a, hash_a)?;
            let b = state.known(b, hash_b)?;
            Ok(state.set.connected(a, b))
        })
    }

    /// Whether each (a, b) pair shares a group, in one call.
    ///
    /// Cost: near constant per pair, amortised.
    fn connected_many<'py>(
        &self,
        py: Python<'py>,
        pairs: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let mut load = Load::default();
        pairs_into(
            &mut load,
            pairs,
            "connected_many",
            "connected",
            "an iterable of (a, b) pairs",
        )?;
        let large = load.items.len() >= DETACH_AT;
        let answers = self.state.with(py, |state| {
            let mut ids = Vec::with_capacity(load.items.len());
            for (item, hash) in &load.items {
                ids.push(state.known(item, *hash)?);
            }
            let set = &mut state.set;
            let pairs = load.merges;
            let work = move || {
                pairs
                    .into_iter()
                    .map(|(a, b)| set.connected(ids[a], ids[b]))
                    .collect::<Vec<bool>>()
            };
            Ok(if large { py.detach(work) } else { work() })
        })?;
        PyList::new(py, answers)
    }

    /// The representative of an item's group. It changes when groups
    /// merge, so compare it rather than store it.
    ///
    /// Cost: near constant, amortised.
    fn find(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let hash = hash_item(item)?;
        self.state.with(py, |state| {
            let id = state.known(item, hash)?;
            let root = state.set.find(id);
            Ok(state.interner.item(root).clone_ref(py))
        })
    }

    /// The number of items in an item's group.
    ///
    /// Cost: near constant, amortised.
    fn size(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<usize> {
        let hash = hash_item(item)?;
        self.state.with(py, |state| {
            let id = state.known(item, hash)?;
            Ok(state.set.size(id))
        })
    }

    /// The members of an item's group, as a new set.
    ///
    /// Cost: the size of the group.
    fn group<'py>(&self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PySet>> {
        let hash = hash_item(item)?;
        let members = self.state.with(py, |state| {
            let id = state.known(item, hash)?;
            Ok(state
                .set
                .group(id)
                .into_iter()
                .map(|member| state.interner.item(member).clone_ref(py))
                .collect::<Vec<_>>())
        })?;
        PySet::new(py, members)
    }

    /// Every group, as a list of sets in the order of their earliest items.
    ///
    /// Cost: O(n).
    fn groups<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let groups = self
            .grouped(py)?
            .into_iter()
            .map(|members| PySet::new(py, members))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, groups)
    }

    /// The number of groups.
    ///
    /// Cost: O(1).
    #[getter]
    fn group_count(&self, py: Python<'_>) -> PyResult<usize> {
        self.state.with(py, |state| Ok(state.set.group_count()))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.state.with(py, |state| Ok(state.set.len()))
    }

    fn __contains__(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        let hash = hash_item(item)?;
        self.state
            .with(py, |state| Ok(state.interner.find(item, hash)?.is_some()))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let items = self.state.with(py, |state| {
            Ok((0..state.interner.len())
                .map(|id| state.interner.item(id).clone_ref(py))
                .collect::<Vec<_>>())
        })?;
        Ok(PyList::new(py, items)?.try_iter()?.into_any())
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        if std::ptr::eq(self, other) {
            return Ok(true);
        }
        let mine = self.snapshot(py)?;
        other.state.with(py, |state| {
            if state.set.len() != mine.items.len() {
                return Ok(false);
            }
            let mut ids = Vec::with_capacity(mine.items.len());
            for (item, &hash) in mine.items.iter().zip(&mine.hashes) {
                match state.interner.find(item.bind(py), hash)? {
                    Some(id) => ids.push(id),
                    None => return Ok(false),
                }
            }
            Ok(state.set.same_groups(&mine.roots, &ids))
        })
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        shared::repr_once(slf.as_any(), || {
            let groups = slf.get().grouped(py)?;
            let name = slf.get_type().name()?;
            if groups.is_empty() {
                return Ok(format!("{name}()"));
            }
            let mut shown = Vec::with_capacity(groups.len());
            for members in &groups {
                let members = members
                    .iter()
                    .map(|item| Ok(item.bind(py).repr()?.to_string()))
                    .collect::<PyResult<Vec<_>>>()?;
                shown.push(format!("[{}]", members.join(", ")));
            }
            Ok(format!("{name}([{}])", shown.join(", ")))
        })
    }

    /// How pickle and copy rebuild this set: an empty set of the same class,
    /// then its items in the order they were added and each one's
    /// representative as state.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        // Pickle and deepcopy record the empty set before they copy the
        // state, so an item that refers back to its set gets the new one.
        let py = slf.py();
        let snapshot = slf.get().snapshot(py)?;
        let state = (
            PyList::new(py, snapshot.items)?,
            PyList::new(py, snapshot.roots)?,
        );
        (slf.get_type(), PyTuple::empty(py), state).into_pyobject(py)
    }

    /// Loads the state that `__reduce__` saved into the set it made.
    fn __setstate__(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let snapshot = snapshot_from(state)?;
        self.load(py, Load::from_snapshot(py, snapshot))?;
        Ok(())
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
            state.set = core::DisjointSet::new();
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
