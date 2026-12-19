"""The public Trie: the compiled trie, with its documentation and dict views."""

from __future__ import annotations

from collections.abc import (
    ItemsView,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    ValuesView,
)
from typing import Any, ClassVar, Self, TypeVar, cast, overload

from aloy.structures import _core

# Not `class Trie[V]`: stubtest reports the __type_params__ such a class
# gets at runtime as missing from its stub.
_V = TypeVar("_V")
_T = TypeVar("_T")


class _Items(ItemsView[str, _V]):
    """The trie's (key, value) pairs, read from one snapshot as they iterate."""

    __slots__ = ()
    _mapping: Trie[_V]

    def __iter__(self) -> Iterator[tuple[str, _V]]:
        return iter(self._mapping.with_prefix(""))


class _Values(ValuesView[_V]):
    """The trie's values, read from one snapshot as they iterate."""

    __slots__ = ()
    _mapping: Trie[_V]

    def __iter__(self) -> Iterator[_V]:
        return iter([value for _, value in self._mapping.with_prefix("")])

    def __contains__(self, value: object) -> bool:
        return any(v is value or v == value for v in self)


class Trie(_core.Trie[_V], MutableMapping[str, _V]):
    """A dict with str keys that also answers questions about prefixes.

    Use it for autocomplete, to find the most specific rule, route or code
    that starts a string, or to split text into known words. It is a mapping,
    and always sorted: iteration and every result come in key order, by code
    point, as ``sorted`` orders strings. Any str is a key, with no alphabet to
    declare, and keys are matched exactly, with no case folding.

    >>> commands = Trie({"plan": 1, "plot": 2, "poll": 3, "polygon": 4})
    >>> commands.with_prefix("pol")
    [('poll', 3), ('polygon', 4)]
    >>> commands.with_prefix("p", limit=2)  # the first two only
    [('plan', 1), ('plot', 2)]
    >>> commands.count_prefix("pl"), commands.has_prefix("px")
    (2, False)

    The longest key that starts a text picks the most specific match:

    >>> codes = Trie({"+1": "US/Canada", "+44": "UK", "+441481": "Guernsey"})
    >>> codes.longest_prefix("+441481720000")
    ('+441481', 'Guernsey')
    >>> codes.longest_prefix("+442079460000")
    ('+44', 'UK')
    >>> codes.longest_prefix("+999") is None
    True

    Every key that starts a text, shortest first, splits text into words:

    >>> words = Trie.fromkeys(["in", "inter", "interval", "tree"])
    >>> [word for word, _ in words.prefixes_of("intervaltree")]
    ['in', 'inter', 'interval']
    >>> words["trie"] = None  # set, get, delete, len and in, as a dict
    >>> del words["tree"]
    >>> list(words)
    ['in', 'inter', 'interval', 'trie']
    >>> words == dict.fromkeys(["in", "inter", "interval", "trie"])
    True

    Calls and their cost, for a key, prefix or text of length m:

    - ``trie[key]``, ``trie[key] = value``, ``del trie[key]``, ``key in
      trie``, ``get``, ``pop``, ``setdefault``: as a dict's. O(m).
    - ``with_prefix(prefix, *, limit=None)``: the keys that start with a
      prefix, as ``(key, value)`` tuples in order, stopping after ``limit``.
      O(m + k) for k results.
    - ``count_prefix(prefix)``, ``has_prefix(prefix)``: how many keys start
      with a prefix, or whether any does, without building a list. O(m).
    - ``longest_prefix(text)``: the longest key that starts a text, as a
      ``(key, value)`` tuple, or None. O(m).
    - ``prefixes_of(text)``: every key that starts a text, as ``(key,
      value)`` tuples, shortest first. O(m).
    - ``with_prefix_many``, ``count_prefix_many``, ``has_prefix_many``,
      ``longest_prefix_many``, ``prefixes_of_many``: one question of many
      prefixes or texts, in one call, with one answer each.
    - ``update(items, /, **kwargs)``: set many keys from a mapping, pairs or
      keywords, as ``dict.update`` does. Every key is checked before
      anything changes, so a failure changes nothing. O(m) per key.
    - ``trie | other``, ``trie |= other``: merge in another mapping, whose
      values win, as for a dict. ``|`` makes a new trie of the same class and
      takes any mapping; ``|=`` also takes pairs. O(m) per key.
    - ``popitem()``: remove and return the last key in order, with its value.
      O(m). ``len(trie)``: O(1).
    - ``for key in trie``, ``keys()``, ``values()``, ``items()``: in key
      order, from a snapshot, so the trie may change during the loop. O(n).
    - ``clear()``: O(n). ``trie == other``: true when the other mapping has
      the same keys and values, as for a dict. O(n).

    A key is any str, ``""`` included. Setting a key of another type raises
    ``TypeError``; looking one up finds nothing, as a dict finds nothing for
    a key it lacks, so ``in`` gives False and ``trie[1]`` raises
    ``KeyError``. A query given anything but a str raises ``TypeError``, and
    a bulk call given one str, which would be read a character at a time,
    raises ``TypeError`` too. Results give back the key objects that were
    stored; setting a key that is already there keeps its first key object,
    as a dict does.

    For only the longest match among many short keys, a dict asked about
    each length of the text can be faster: among 100,000 codes of up to
    seven digits, it takes 0.6x the time.

    A trie can be shared between threads, on free-threaded builds too:
    every call is atomic.

    ``trie.copy()`` and ``Trie(trie)`` copy a trie, as ``copy.copy(trie)``
    does, sharing its values. A trie
    pickles, cannot be hashed because it changes, and its ``repr`` rebuilds
    it. Type checkers take the value type, ``Trie[int]``, inferred from the
    items a trie starts with.
    """

    # Pickles name the public path, as collections.abc does for its classes.
    __module__ = "aloy.structures"
    __slots__ = ()
    # Mapping already sets this, but where type checkers cannot see it.
    __hash__: ClassVar[None] = None  # type: ignore[assignment]

    @overload
    @classmethod
    def fromkeys(
        cls, iterable: Iterable[str], value: None = None, /
    ) -> Trie[Any | None]: ...
    @overload
    @classmethod
    def fromkeys(cls, iterable: Iterable[str], value: _T, /) -> Trie[_T]: ...
    @classmethod
    def fromkeys(cls, iterable: Iterable[str], value: Any = None, /) -> Trie[Any]:
        """Make a trie whose keys come from an iterable, each with one value.

        >>> Trie.fromkeys(["b", "a"], 0)
        Trie({'a': 0, 'b': 0})

        Cost: O(m) per key of length m.
        """
        # The compiled call builds cls, which its stub cannot say of a
        # generic class.
        return cast("Trie[Any]", super().fromkeys(iterable, value))

    # The compiled calls build the trie's own class, which their stubs
    # cannot say of a generic class whose value type changes.
    @overload
    def __or__(self, other: Mapping[str, _V], /) -> Self: ...
    @overload
    def __or__(self, other: Mapping[str, _T], /) -> Trie[_V | _T]: ...
    def __or__(self, other: Mapping[str, Any], /) -> Trie[Any]:
        """Return a new trie with the keys of both, where the right's values win.

        >>> Trie(a=1, b=2) | {"b": 3, "c": 4}
        Trie({'a': 1, 'b': 3, 'c': 4})

        Cost: O(m) per key of length m, of either.
        """
        return cast("Trie[Any]", super().__or__(other))

    @overload
    def __ror__(self, other: Mapping[str, _V], /) -> Self: ...
    @overload
    def __ror__(self, other: Mapping[str, _T], /) -> Trie[_V | _T]: ...
    def __ror__(self, other: Mapping[str, Any], /) -> Trie[Any]:
        """Return ``other | trie`` as a new trie, where the trie's values win.

        >>> {"b": 3, "c": 4} | Trie(a=1, b=2)
        Trie({'a': 1, 'b': 2, 'c': 4})

        Cost: O(m) per key of length m, of either.
        """
        return cast("Trie[Any]", super().__ror__(other))

    def items(self) -> ItemsView[str, _V]:
        """Return the (key, value) pairs, in key order, as a set-like view.

        >>> list(Trie({"b": 2, "a": 1}).items())
        [('a', 1), ('b', 2)]

        Cost: O(n) to iterate, from a snapshot taken in one atomic call.
        """
        return _Items(self)

    def values(self) -> ValuesView[_V]:
        """Return the values, in the order of their keys, as a view.

        >>> list(Trie({"b": 2, "a": 1}).values())
        [1, 2]

        Cost: O(n) to iterate, from a snapshot taken in one atomic call.
        """
        return _Values(self)
