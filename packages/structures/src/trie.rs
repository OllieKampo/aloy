//! The binding for `Trie`: str keys become bytes, and each key object is
//! stored beside its value, so results hand back the caller's own strings.
//!
//! Keys are encoded as UTF-8, whose byte order is code point order, or, for
//! a string holding a lone surrogate, as the generalised UTF-8 that
//! `surrogatepass` writes, which keeps that order. Every call that touches
//! the trie holds one lock, so each is atomic on free-threaded builds too.
//! Keys are encoded before locking; lists are built, objects dropped and
//! errors formatted after unlocking. Nothing the caller wrote runs under the
//! lock: keys compare as bytes, and values are never compared.

use std::borrow::Cow;
use std::mem;

use aloy_structures_core::trie as core;
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{
    PyBytes, PyDict, PyGenericAlias, PyInt, PyList, PyMapping, PyString, PyTuple, PyType,
};
use pyo3::{Borrowed, intern};

use crate::shared::{self, DETACH_AT, Guarded, describe, one_pair, pair_of, repr_of};

/// Each key's own object, with its value.
type Entry = (Py<PyString>, Py<PyAny>);

type Tree = core::Trie<Entry>;

struct State {
    trie: Tree,
    garbage: Vec<Py<PyAny>>,
}

impl State {
    /// Sets a key's value. An existing key keeps its first key object, as a
    /// dict's does, and the objects it lets go are kept to drop later.
    fn set(&mut self, bytes: &[u8], key: Py<PyString>, value: Py<PyAny>) {
        let displaced = set(&mut self.trie, bytes, key, value);
        self.garbage.extend(displaced.into_iter().flatten());
    }
}

/// [`State::set`] on the trie alone, so that a bulk load can run without
/// the interpreter. Returns the objects it let go, to drop once attached.
fn set(
    trie: &mut Tree,
    bytes: &[u8],
    key: Py<PyString>,
    value: Py<PyAny>,
) -> Option<[Py<PyAny>; 2]> {
    let mut given = Some((key, value));
    let (slot, inserted) = trie.get_or_insert_with(bytes, || given.take().expect("taken once"));
    if inserted {
        return None;
    }
    let (key, value) = given.expect("not taken");
    let old = mem::replace(&mut slot.1, value);
    Some([key.into_any(), old])
}

impl shared::State for State {
    const REENTERED: &'static str = "a Trie was used from inside one of its own calls, most likely \
         from a key's or value's __del__; such code must not use the trie that held the object";

    type Failure = Failure;

    fn garbage(&mut self) -> &mut Vec<Py<PyAny>> {
        &mut self.garbage
    }
}

/// What went wrong under the lock, turned into an exception after it.
enum Failure {
    Python(PyErr),
    /// A lookup by `call` found no such key.
    Missing {
        key: Py<PyAny>,
        call: Missing,
    },
    /// `popitem` on an empty trie.
    Empty,
}

/// The calls that raise `KeyError` for a missing key.
#[derive(Clone, Copy)]
enum Missing {
    Get,
    Delete,
    Pop,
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
            Self::Missing { key, call } => missing(key.bind(py), call),
            Self::Empty => PyKeyError::new_err(
                "popitem from an empty Trie, which has no item to give; check `if trie:` first",
            ),
        }
    }
}

/// The `KeyError` for a key that is not in the trie, which may not be a str.
fn missing(key: &Bound<'_, PyAny>, call: Missing) -> PyErr {
    let not_str = if key.is_instance_of::<PyString>() {
        ""
    } else {
        ", whose keys are all str"
    };
    let fix = match call {
        Missing::Get => "check `key in trie` first, or use trie.get(key) for None in its place",
        Missing::Delete => "check `key in trie` first, or use trie.pop(key, None) to ignore it",
        Missing::Pop => "pass a default, as trie.pop(key, None), to get that back in its place",
    };
    PyKeyError::new_err(format!(
        "{} is not in the trie{not_str}; {fix}",
        describe(key)
    ))
}

/// A key as the trie compares it: its UTF-8 bytes, borrowed from the string
/// where Python keeps them, or generalised UTF-8 for a lone surrogate.
fn bytes_of<'a>(key: &'a Bound<'_, PyString>) -> PyResult<Cow<'a, [u8]>> {
    if let Ok(text) = key.to_str() {
        return Ok(Cow::Borrowed(text.as_bytes()));
    }
    // str.encode itself, so that a subclass's own encode plays no part.
    let py = key.py();
    let encoded = py
        .get_type::<PyString>()
        .getattr(intern!(py, "encode"))?
        .call1((key, intern!(py, "utf-8"), intern!(py, "surrogatepass")))?;
    Ok(Cow::Owned(encoded.cast::<PyBytes>()?.as_bytes().to_vec()))
}

/// A key to store, or the reason it cannot be one.
fn key_from<'a, 'py>(object: &'a Bound<'py, PyAny>) -> PyResult<&'a Bound<'py, PyString>> {
    object.cast::<PyString>().map_err(|_| {
        let fix = if object.is_instance_of::<PyBytes>() {
            "decode it first, as key.decode()"
        } else {
            "convert it with str(key) first, or use a dict for keys that are not text"
        };
        PyTypeError::new_err(format!(
            "a Trie key must be a str, but got {}; {fix}",
            describe(object)
        ))
    })
}

/// The text a query asks about, or the reason it cannot be one. `what` is
/// the argument's name, as in "a prefix".
fn text_from<'a, 'py>(
    object: &'a Bound<'py, PyAny>,
    call: &str,
    what: &str,
) -> PyResult<&'a Bound<'py, PyString>> {
    object.cast::<PyString>().map_err(|_| {
        let fix = if object.is_instance_of::<PyBytes>() {
            "decode it first, as text.decode()"
        } else {
            "pass a str, since every key is one"
        };
        PyTypeError::new_err(format!(
            "{call} takes a str as {what}, but got {}; {fix}",
            describe(object)
        ))
    })
}

/// Refuses a lone str or bytes where an iterable is wanted. Each is
/// iterable, of characters or of ints, so it would pass silently or fail on
/// its first element with a message about that element alone. `takes`
/// opens the message, and `one` gives the fix for a single item from the
/// expression that makes it a str.
fn refuse_lone_text(
    object: &Bound<'_, PyAny>,
    takes: &str,
    one: impl FnOnce(&str) -> String,
) -> PyResult<()> {
    let (kind, unit, text) = if object.is_instance_of::<PyString>() {
        ("str", "character", repr_of(object))
    } else if object.is_instance_of::<PyBytes>() {
        ("bytes", "int", format!("{}.decode()", repr_of(object)))
    } else {
        return Ok(());
    };
    Err(PyTypeError::new_err(format!(
        "{takes}, but got the {kind} {}, which it would read one {unit} at a time; {}",
        describe(object),
        one(&text)
    )))
}

/// The same error, naming the element of a bulk call it is about, which a
/// long batch would otherwise leave the caller to search for.
fn in_element(py: Python<'_>, error: PyErr, call: &str, index: usize) -> PyErr {
    let message = format!("in element {index} of {call}, {}", error.value(py));
    PyErr::from_type(error.get_type(py), message)
}

/// The texts of a bulk query, `call`, whose one-text form is `single` and
/// whose texts are each `what`, as in "a prefix".
fn texts_from<'py>(
    texts: &Bound<'py, PyAny>,
    call: &str,
    single: &str,
    what: &str,
) -> PyResult<Vec<Bound<'py, PyString>>> {
    refuse_lone_text(
        texts,
        &format!("{call} takes an iterable of texts"),
        |text| format!("for one text, call {single}({text})"),
    )?;
    let iterator = texts.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{call} takes an iterable of str, but got {}; pass a list of str, such as \
             ['pol', 'pl']",
            describe(texts)
        ))
    })?;
    let py = texts.py();
    iterator
        .enumerate()
        .map(|(index, text)| {
            let text = text?;
            text_from(&text, call, what)
                .cloned()
                .map_err(|error| in_element(py, error, call, index))
        })
        .collect()
}

/// The bytes of each text, borrowed where Python keeps them.
fn all_bytes<'a>(texts: &'a [Bound<'_, PyString>]) -> PyResult<Vec<Cow<'a, [u8]>>> {
    texts.iter().map(bytes_of).collect()
}

/// The calls that read many keys and values, for their messages.
#[derive(Clone, Copy)]
enum Bulk {
    Construct,
    Update,
    Union,
    Merge,
    State,
}

impl Bulk {
    fn name(self) -> &'static str {
        match self {
            Self::Construct => "Trie",
            Self::Update => "update",
            Self::Union => "`|`",
            Self::Merge => "`|=`",
            Self::State => "the pickled state",
        }
    }

    fn takes(self) -> &'static str {
        match self {
            Self::Construct => "Trie takes",
            Self::Update => "update takes",
            Self::Union => "`|` takes",
            Self::Merge => "`|=` takes",
            Self::State => "a Trie's pickled state is",
        }
    }
}

/// A key and value read before the lock is taken.
type Pair<'py> = (Bound<'py, PyString>, Bound<'py, PyAny>);

/// Reads keys and values for a bulk call: another trie, a mapping, or an
/// iterable of (key, value) pairs. Every pair is read before any is used, so
/// a bad one stops the call before it changes anything.
fn pairs_from<'py>(
    py: Python<'py>,
    items: &Bound<'py, PyAny>,
    bulk: Bulk,
) -> PyResult<Vec<Pair<'py>>> {
    let name = bulk.name();
    if let Ok(other) = items.cast::<Trie>() {
        return other.get().pairs(py);
    }
    let refuse_key = |key: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyString>> {
        key_from(key)
            .cloned()
            .map_err(|error| PyTypeError::new_err(format!("in {name}, {}", error.value(py))))
    };
    if let Ok(dict) = items.cast::<PyDict>()
        && items.is_exact_instance_of::<PyDict>()
    {
        let mut pairs = Vec::with_capacity(dict.len());
        for (key, value) in dict.iter() {
            pairs.push((refuse_key(&key)?, value));
        }
        return Ok(pairs);
    }
    // A mapping, as dict.update reads one: anything with keys().
    if items.hasattr(intern!(py, "keys"))? {
        let mut pairs = Vec::new();
        for key in items.call_method0(intern!(py, "keys"))?.try_iter()? {
            let key = key?;
            let value = items.get_item(&key)?;
            pairs.push((refuse_key(&key)?, value));
        }
        return Ok(pairs);
    }
    refuse_lone_text(
        items,
        &format!(
            "{} a mapping or an iterable of (key, value) pairs",
            bulk.takes()
        ),
        |key| format!("for one key, set trie[{key}] = value"),
    )?;
    let iterator = items.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{} a mapping or an iterable of (key, value) pairs, but got {}; pass a dict, or a \
             list of pairs such as [('plan', 1)]",
            bulk.takes(),
            describe(items)
        ))
    })?;
    let mut pairs = Vec::new();
    for (index, element) in iterator.enumerate() {
        let element = element?;
        let Some((key, value)) = pair_of(&element) else {
            // Setting a first half that is not a str would fail in turn.
            let keyed = pair_of(items).is_some_and(|(key, _)| key.is_instance_of::<PyString>());
            let fix = match one_pair(items, index, |_| keyed) {
                Some((key, value)) => format!("for one key, set trie[{key}] = {value}"),
                None => String::from("make each pair a tuple, or a list of two"),
            };
            return Err(PyTypeError::new_err(format!(
                "{} (key, value) pairs, but element {index} is {}; {fix}",
                bulk.takes(),
                describe(&element)
            )));
        };
        let key = key_from(&key).map_err(|error| in_element(py, error, name, index))?;
        pairs.push((key.clone(), value));
    }
    Ok(pairs)
}

/// Reads the keyword arguments of a constructor or `update` call. Their
/// names are always str.
fn keyword_pairs<'py>(kwargs: Option<&Bound<'py, PyDict>>) -> PyResult<Vec<Pair<'py>>> {
    let Some(kwargs) = kwargs else {
        return Ok(Vec::new());
    };
    kwargs
        .iter()
        .map(|(key, value)| Ok((key.cast_into::<PyString>()?, value)))
        .collect()
}

/// Reads `with_prefix`'s limit: None, or a count of results.
fn limit_from(limit: Option<&Bound<'_, PyAny>>, call: &str) -> PyResult<usize> {
    let Some(limit) = limit else {
        return Ok(usize::MAX);
    };
    let negative = |shown: &str| {
        PyValueError::new_err(format!(
            "{call}'s limit must be 0 or more, but got {shown}; pass the number of results \
             wanted, or None for all of them"
        ))
    };
    match limit.extract::<isize>() {
        Ok(count) => usize::try_from(count).map_err(|_| negative(&count.to_string())),
        // An int too large for a machine word asks for more results than
        // any trie holds, which is all of them.
        Err(_) if limit.is_instance_of::<PyInt>() => {
            if limit.gt(0)? {
                Ok(usize::MAX)
            } else {
                Err(negative(&describe(limit)))
            }
        }
        Err(_) => Err(PyTypeError::new_err(format!(
            "{call}'s limit must be an int or None, but got {}; pass the number of results \
             wanted, or None for all of them",
            describe(limit)
        ))),
    }
}

/// An argument that may be left out, told apart from one given as None,
/// which an `Option` cannot do: `pop(key, None)` returns None for a missing
/// key, where `pop(key)` raises.
struct MaybeGiven<'py>(Option<Bound<'py, PyAny>>);

impl<'a, 'py> FromPyObject<'a, 'py> for MaybeGiven<'py> {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Ok(Self(Some(object.to_owned())))
    }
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

/// Entries to copy out once the work is done, borrowed from the trie.
type Found<'a> = Vec<&'a Entry>;

fn owned(py: Python<'_>, found: Found<'_>) -> Vec<Entry> {
    found
        .into_iter()
        .map(|(key, value)| (key.clone_ref(py), value.clone_ref(py)))
        .collect()
}

fn entries_list(py: Python<'_>, entries: Vec<Entry>) -> PyResult<Bound<'_, PyList>> {
    PyList::new(py, entries.into_iter().map(|entry| entry_tuple(py, entry)))
}

fn entry_tuple(py: Python<'_>, (key, value): Entry) -> Bound<'_, PyTuple> {
    PyTuple::new(py, [key.into_any(), value]).expect("a pair fits in a tuple")
}

fn nested_list(py: Python<'_>, lists: Vec<Vec<Entry>>) -> PyResult<Bound<'_, PyList>> {
    let lists = lists
        .into_iter()
        .map(|entries| entries_list(py, entries))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, lists)
}

/// A dict with str keys that also answers questions about prefixes. The
/// private compiled class behind `aloy.structures.Trie`.
#[pyclass(frozen, subclass, module = "aloy.structures._core")]
pub struct Trie {
    state: Guarded<State>,
}

impl Trie {
    fn empty() -> Self {
        Self {
            state: Guarded::new(State {
                trie: Tree::new(),
                garbage: Vec::new(),
            }),
        }
    }

    /// Sets keys that are already read, so nothing can fail partway. A key
    /// given twice takes its last value, as in a dict.
    fn load(&self, py: Python<'_>, pairs: Vec<Pair<'_>>) -> PyResult<()> {
        let count = pairs.len();
        let keys: Vec<Bound<'_, PyString>> = pairs.iter().map(|(key, _)| key.clone()).collect();
        let bytes = all_bytes(&keys)?;
        let entries: Vec<Entry> = pairs
            .into_iter()
            .map(|(key, value)| (key.unbind(), value.unbind()))
            .collect();
        self.state.with(py, |state| {
            let trie = &mut state.trie;
            let displaced = maybe_detached(py, count, move || {
                let mut displaced = Vec::new();
                for (bytes, (key, value)) in bytes.iter().zip(entries) {
                    displaced.extend(set(trie, bytes, key, value).into_iter().flatten());
                }
                displaced
            });
            state.garbage.extend(displaced);
            Ok(())
        })
    }

    /// The keys with their values in order, copied out so that they can be
    /// compared, printed or copied without the lock.
    fn snapshot(&self, py: Python<'_>) -> PyResult<Vec<Entry>> {
        self.state
            .with(py, |state| Ok(owned(py, state.trie.values().collect())))
    }

    /// The snapshot, ready to load into another trie.
    fn pairs<'py>(&self, py: Python<'py>) -> PyResult<Vec<Pair<'py>>> {
        Ok(self
            .snapshot(py)?
            .into_iter()
            .map(|(key, value)| (key.into_bound(py), value.into_bound(py)))
            .collect())
    }

    /// A new trie of `slf`'s class, a subclass included, loaded with
    /// `pairs`.
    fn made_like<'py>(
        slf: &Bound<'py, Self>,
        pairs: Vec<Pair<'py>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let made = slf.get_type().call0()?;
        made.cast::<Self>()?.get().load(slf.py(), pairs)?;
        Ok(made)
    }

    /// Whether `|` takes `other`: any mapping, as `dict | dict` takes only
    /// dicts. Anything else is left to `other`, so that Python raises the
    /// usual `TypeError` if it cannot either.
    fn is_mapping(other: &Bound<'_, PyAny>) -> bool {
        other.cast::<Self>().is_ok() || other.cast::<PyMapping>().is_ok()
    }

    /// Asks `query` about each text of a bulk call, without the
    /// interpreter for a large one.
    fn ask_many<R: Send>(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        names: (&str, &str, &str),
        query: impl Fn(&Tree, &[u8]) -> R + Sync,
    ) -> PyResult<Vec<R>> {
        let (call, single, what) = names;
        let texts = texts_from(texts, call, single, what)?;
        let bytes = all_bytes(&texts)?;
        self.state.with(py, |state| {
            let trie = &state.trie;
            Ok(maybe_detached(py, bytes.len(), || {
                bytes.iter().map(|text| query(trie, text)).collect()
            }))
        })
    }
}

#[pymethods]
impl Trie {
    #[new]
    #[pyo3(signature = (items=None, /, **kwargs), text_signature = "(items=None, /, **kwargs)")]
    fn new(
        py: Python<'_>,
        items: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let trie = Self::empty();
        let mut pairs = match items {
            Some(items) => pairs_from(py, items, Bulk::Construct)?,
            None => Vec::new(),
        };
        pairs.extend(keyword_pairs(kwargs)?);
        trie.load(py, pairs)?;
        Ok(trie)
    }

    /// A new trie whose keys come from an iterable, each with the same value.
    ///
    /// Cost: O(m) per key of length m.
    #[classmethod]
    #[pyo3(signature = (iterable, value=None, /))]
    fn fromkeys<'py>(
        cls: &Bound<'py, PyType>,
        iterable: &Bound<'py, PyAny>,
        value: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        refuse_lone_text(iterable, "fromkeys takes an iterable of keys", |key| {
            format!("for one key, call Trie.fromkeys([{key}])")
        })?;
        let iterator = iterable.try_iter().map_err(|_| {
            PyTypeError::new_err(format!(
                "fromkeys takes an iterable of str, but got {}; pass a list of str, such as \
                 ['plan', 'plot']",
                describe(iterable)
            ))
        })?;
        let keys = iterator
            .enumerate()
            .map(|(index, key)| {
                let key = key?;
                key_from(&key)
                    .cloned()
                    .map_err(|error| in_element(py, error, "fromkeys", index))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let value = value.map_or_else(|| py.None().into_bound(py), Bound::clone);
        let made = cls.call0()?;
        let trie = made.cast::<Trie>()?;
        let pairs = keys.into_iter().map(|key| (key, value.clone())).collect();
        trie.get().load(py, pairs)?;
        Ok(made)
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let Ok(text) = key.cast::<PyString>() else {
            return Err(missing(key, Missing::Get));
        };
        let bytes = bytes_of(text)?;
        self.state.with(py, |state| match state.trie.get(&bytes) {
            Some((_, value)) => Ok(value.clone_ref(py)),
            None => Err(Failure::Missing {
                key: key.clone().unbind(),
                call: Missing::Get,
            }),
        })
    }

    fn __setitem__(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let key = key_from(key)?;
        let bytes = bytes_of(key)?;
        let (key, value) = (key.clone().unbind(), value.clone().unbind());
        self.state.with(py, |state| {
            state.set(&bytes, key, value);
            Ok(())
        })
    }

    fn __delitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let Ok(text) = key.cast::<PyString>() else {
            return Err(missing(key, Missing::Delete));
        };
        let bytes = bytes_of(text)?;
        self.state
            .with(py, |state| match state.trie.remove(&bytes) {
                Some((key, value)) => {
                    state.garbage.extend([key.into_any(), value]);
                    Ok(())
                }
                None => Err(Failure::Missing {
                    key: key.clone().unbind(),
                    call: Missing::Delete,
                }),
            })
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(text) = key.cast::<PyString>() else {
            return Ok(false);
        };
        let bytes = bytes_of(text)?;
        self.state
            .with(py, |state| Ok(state.trie.contains_key(&bytes)))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.state.with(py, |state| Ok(state.trie.len()))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let keys = self.snapshot(py)?.into_iter().map(|(key, _)| key);
        Ok(PyList::new(py, keys)?.try_iter()?.into_any())
    }

    fn __reversed__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let keys = self.snapshot(py)?.into_iter().rev().map(|(key, _)| key);
        Ok(PyList::new(py, keys)?.try_iter()?.into_any())
    }

    /// The value of a key, or `default` if the key is missing.
    ///
    /// Cost: O(m) for a key of length m.
    #[pyo3(signature = (key, default=None, /))]
    fn get(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        default: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let fallback = || default.map_or_else(|| py.None(), |d| d.clone().unbind());
        let Ok(text) = key.cast::<PyString>() else {
            return Ok(fallback());
        };
        let bytes = bytes_of(text)?;
        let found = self.state.with(py, |state| {
            Ok(state.trie.get(&bytes).map(|(_, value)| value.clone_ref(py)))
        })?;
        Ok(found.unwrap_or_else(fallback))
    }

    /// Remove a key and return its value, or return `default` if the key is
    /// missing. Without a default, a missing key raises KeyError.
    ///
    /// Cost: O(m) for a key of length m.
    #[pyo3(
        signature = (key, default=MaybeGiven(None), /),
        text_signature = "($self, key, default=..., /)"
    )]
    fn pop(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        default: MaybeGiven<'_>,
    ) -> PyResult<Py<PyAny>> {
        let removed = match key.cast::<PyString>() {
            Ok(text) => {
                let bytes = bytes_of(text)?;
                self.state.with(py, |state| {
                    Ok(state.trie.remove(&bytes).map(|(key, value)| {
                        state.garbage.push(key.into_any());
                        value
                    }))
                })?
            }
            Err(_) => None,
        };
        match (removed, default.0) {
            (Some(value), _) => Ok(value),
            (None, Some(default)) => Ok(default.unbind()),
            (None, None) => Err(missing(key, Missing::Pop)),
        }
    }

    /// Remove the last key in order and return it with its value, as a
    /// (key, value) tuple. Raises KeyError if the trie is empty.
    ///
    /// Cost: O(m) for a key of length m.
    fn popitem<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let entry = self.state.with(py, |state| {
            state
                .trie
                .pop_last()
                .map(|(_, entry)| entry)
                .ok_or(Failure::Empty)
        })?;
        Ok(entry_tuple(py, entry))
    }

    /// The value of a key, setting it to `default` first if the key is
    /// missing.
    ///
    /// Cost: O(m) for a key of length m.
    #[pyo3(signature = (key, default=None, /))]
    fn setdefault(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        default: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let key = key_from(key)?;
        let bytes = bytes_of(key)?;
        let default = default.map_or_else(|| py.None(), |d| d.clone().unbind());
        let key = key.clone().unbind();
        self.state.with(py, |state| {
            let (entry, _) = state.trie.get_or_insert_with(&bytes, || (key, default));
            Ok(entry.1.clone_ref(py))
        })
    }

    /// Set many keys in one call, from a mapping, an iterable of (key,
    /// value) pairs or keyword arguments, as dict.update does. All or
    /// nothing.
    ///
    /// Cost: O(m) per key of length m.
    #[pyo3(signature = (items=None, /, **kwargs), text_signature = "($self, items=None, /, **kwargs)")]
    fn update(
        &self,
        py: Python<'_>,
        items: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let mut pairs = match items {
            Some(items) => pairs_from(py, items, Bulk::Update)?,
            None => Vec::new(),
        };
        pairs.extend(keyword_pairs(kwargs)?);
        self.load(py, pairs)
    }

    /// A shallow copy, of the same class: the keys and values are shared.
    ///
    /// Cost: O(m) per key of length m.
    fn copy<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::made_like(slf, slf.get().pairs(slf.py())?)
    }

    /// A new trie with the keys of both, where `other`'s values win, as in
    /// `dict | dict`. It is of this trie's class, and `other` may be any
    /// mapping.
    ///
    /// Cost: O(m) per key of length m, of either.
    fn __or__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if !Self::is_mapping(other) {
            return Ok(py.NotImplemented().into_bound(py));
        }
        let mut pairs = slf.get().pairs(py)?;
        pairs.extend(pairs_from(py, other, Bulk::Union)?);
        Self::made_like(slf, pairs)
    }

    /// `other | trie` for a mapping that does not know how: a new trie of
    /// this trie's class, whose values win, as `OrderedDict` does.
    ///
    /// Cost: O(m) per key of length m, of either.
    fn __ror__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if !Self::is_mapping(other) {
            return Ok(py.NotImplemented().into_bound(py));
        }
        let mut pairs = pairs_from(py, other, Bulk::Union)?;
        pairs.extend(slf.get().pairs(py)?);
        Self::made_like(slf, pairs)
    }

    /// Set the keys of a mapping or of (key, value) pairs, as `update`
    /// does. All or nothing.
    ///
    /// Cost: O(m) per key of length m.
    fn __ior__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.load(py, pairs_from(py, other, Bulk::Merge)?)
    }

    /// Remove every key.
    ///
    /// Cost: O(n).
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.state.with(py, |state| {
            let entries = state.trie.clear();
            state.garbage.extend(
                entries
                    .into_iter()
                    .flat_map(|(key, value)| [key.into_any(), value]),
            );
            Ok(())
        })
    }

    /// The keys that start with a prefix, as (key, value) tuples in order,
    /// stopping after `limit` if one is given.
    ///
    /// Cost: O(m + k) for a prefix of length m and k results.
    #[pyo3(signature = (prefix, *, limit=None))]
    fn with_prefix<'py>(
        &self,
        py: Python<'py>,
        prefix: &Bound<'py, PyAny>,
        limit: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let limit = limit_from(limit, "with_prefix")?;
        let prefix = text_from(prefix, "with_prefix", "a prefix")?;
        let bytes = bytes_of(prefix)?;
        let found = self.state.with(py, |state| {
            Ok(owned(
                py,
                state.trie.values_with_prefix(&bytes).take(limit).collect(),
            ))
        })?;
        entries_list(py, found)
    }

    /// The keys under each prefix, one list per prefix, in one call.
    ///
    /// Cost: as with_prefix, per prefix.
    #[pyo3(signature = (prefixes, *, limit=None))]
    fn with_prefix_many<'py>(
        &self,
        py: Python<'py>,
        prefixes: &Bound<'py, PyAny>,
        limit: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let limit = limit_from(limit, "with_prefix_many")?;
        let names = ("with_prefix_many", "with_prefix", "a prefix");
        let texts = texts_from(prefixes, names.0, names.1, names.2)?;
        let bytes = all_bytes(&texts)?;
        let lists = self.state.with(py, |state| {
            let trie = &state.trie;
            let found = maybe_detached(py, bytes.len(), || {
                bytes
                    .iter()
                    .map(|prefix| {
                        trie.values_with_prefix(prefix)
                            .take(limit)
                            .collect::<Found<'_>>()
                    })
                    .collect::<Vec<_>>()
            });
            Ok(found.into_iter().map(|f| owned(py, f)).collect::<Vec<_>>())
        })?;
        nested_list(py, lists)
    }

    /// The number of keys that start with a prefix, without building a list.
    ///
    /// Cost: O(m) for a prefix of length m.
    fn count_prefix(&self, py: Python<'_>, prefix: &Bound<'_, PyAny>) -> PyResult<usize> {
        let prefix = text_from(prefix, "count_prefix", "a prefix")?;
        let bytes = bytes_of(prefix)?;
        self.state
            .with(py, |state| Ok(state.trie.count_prefix(&bytes)))
    }

    /// The number of keys under each prefix, in one call.
    ///
    /// Cost: as count_prefix, per prefix.
    fn count_prefix_many(
        &self,
        py: Python<'_>,
        prefixes: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let names = ("count_prefix_many", "count_prefix", "a prefix");
        self.ask_many(py, prefixes, names, |trie, prefix| {
            trie.count_prefix(prefix)
        })
    }

    /// Whether any key starts with a prefix.
    ///
    /// Cost: O(m) for a prefix of length m.
    fn has_prefix(&self, py: Python<'_>, prefix: &Bound<'_, PyAny>) -> PyResult<bool> {
        let prefix = text_from(prefix, "has_prefix", "a prefix")?;
        let bytes = bytes_of(prefix)?;
        self.state
            .with(py, |state| Ok(state.trie.has_prefix(&bytes)))
    }

    /// Whether any key starts with each prefix, in one call.
    ///
    /// Cost: as has_prefix, per prefix.
    fn has_prefix_many(&self, py: Python<'_>, prefixes: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
        let names = ("has_prefix_many", "has_prefix", "a prefix");
        self.ask_many(py, prefixes, names, |trie, prefix| trie.has_prefix(prefix))
    }

    /// The longest key that starts a text, as a (key, value) tuple, or None
    /// if no key does.
    ///
    /// Cost: O(m) for a text of length m.
    fn longest_prefix<'py>(
        &self,
        py: Python<'py>,
        text: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let text = text_from(text, "longest_prefix", "the text")?;
        let bytes = bytes_of(text)?;
        let found = self.state.with(py, |state| {
            Ok(state
                .trie
                .longest_prefix(&bytes)
                .map(|(_, (key, value))| (key.clone_ref(py), value.clone_ref(py))))
        })?;
        Ok(found.map(|entry| entry_tuple(py, entry)))
    }

    /// The longest key that starts each text, one tuple or None per text, in
    /// one call.
    ///
    /// Cost: as longest_prefix, per text.
    fn longest_prefix_many<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let names = ("longest_prefix_many", "longest_prefix", "a text");
        let texts = texts_from(texts, names.0, names.1, names.2)?;
        let bytes = all_bytes(&texts)?;
        let found = self.state.with(py, |state| {
            let trie = &state.trie;
            let found = maybe_detached(py, bytes.len(), || {
                bytes
                    .iter()
                    .map(|text| trie.longest_prefix(text).map(|(_, entry)| entry))
                    .collect::<Vec<_>>()
            });
            Ok(found
                .into_iter()
                .map(|entry| entry.map(|(key, value)| (key.clone_ref(py), value.clone_ref(py))))
                .collect::<Vec<_>>())
        })?;
        PyList::new(
            py,
            found
                .into_iter()
                .map(|entry| entry.map(|entry| entry_tuple(py, entry))),
        )
    }

    /// Every key that starts a text, as (key, value) tuples, shortest
    /// first.
    ///
    /// Cost: O(m) for a text of length m.
    fn prefixes_of<'py>(
        &self,
        py: Python<'py>,
        text: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let text = text_from(text, "prefixes_of", "the text")?;
        let bytes = bytes_of(text)?;
        let found = self.state.with(py, |state| {
            Ok(owned(
                py,
                state
                    .trie
                    .prefixes_of(&*bytes)
                    .map(|(_, entry)| entry)
                    .collect(),
            ))
        })?;
        entries_list(py, found)
    }

    /// The keys that start each text, one list per text, in one call.
    ///
    /// Cost: as prefixes_of, per text.
    fn prefixes_of_many<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let names = ("prefixes_of_many", "prefixes_of", "a text");
        let texts = texts_from(texts, names.0, names.1, names.2)?;
        let bytes = all_bytes(&texts)?;
        let lists = self.state.with(py, |state| {
            let trie = &state.trie;
            let found = maybe_detached(py, bytes.len(), || {
                bytes
                    .iter()
                    .map(|text| {
                        trie.prefixes_of(&**text)
                            .map(|(_, entry)| entry)
                            .collect::<Found<'_>>()
                    })
                    .collect::<Vec<_>>()
            });
            Ok(found.into_iter().map(|f| owned(py, f)).collect::<Vec<_>>())
        })?;
        nested_list(py, lists)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        shared::repr_once(slf.as_any(), || {
            let entries = slf.get().snapshot(py)?;
            let name = slf.get_type().name()?;
            if entries.is_empty() {
                return Ok(format!("{name}()"));
            }
            let mut shown = Vec::with_capacity(entries.len());
            for (key, value) in &entries {
                shown.push(format!(
                    "{}: {}",
                    key.bind(py).repr()?,
                    value.bind(py).repr()?
                ));
            }
            Ok(format!("{name}({{{}}})", shown.join(", ")))
        })
    }

    /// How pickle and copy rebuild this trie: an empty trie of the same
    /// class, then its (key, value) pairs in order as state.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        // Pickle and deepcopy record the empty trie before they copy the
        // state, so a value that refers back to its trie gets the new one.
        let py = slf.py();
        let entries = entries_list(py, slf.get().snapshot(py)?)?;
        (slf.get_type(), PyTuple::empty(py), entries).into_pyobject(py)
    }

    /// Loads the pairs that `__reduce__` saved into the trie it made.
    fn __setstate__(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        self.load(py, pairs_from(py, state, Bulk::State)?)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        let Some(state) = self.state.try_lock() else {
            return Ok(());
        };
        // A key may be a str subclass whose attributes lead back here.
        for (key, value) in state.trie.values_unordered() {
            visit.call(key)?;
            visit.call(value)?;
        }
        for object in &state.garbage {
            visit.call(object)?;
        }
        Ok(())
    }

    fn __clear__(&self) {
        let (entries, garbage) = {
            let Some(mut state) = self.state.try_lock() else {
                return;
            };
            let entries = state.trie.clear();
            (entries, mem::take(&mut state.garbage))
        };
        // Dropped after unlocking, since dropping runs the objects' own code.
        drop(entries);
        drop(garbage);
    }

    #[classmethod]
    #[pyo3(signature = (item, /))]
    fn __class_getitem__(cls: &Bound<'_, PyType>, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        Ok(PyGenericAlias::new(cls.py(), cls.as_any(), item)?
            .into_any()
            .unbind())
    }
}
