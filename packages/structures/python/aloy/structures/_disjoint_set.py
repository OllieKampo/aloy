"""The public DisjointSet: the compiled set, with its documentation."""

from __future__ import annotations

from collections.abc import Hashable
from typing import TypeVar

from aloy.structures import _core

# Not `class DisjointSet[T: Hashable]`: stubtest reports the
# __type_params__ such a class gets at runtime as missing from its stub.
_T = TypeVar("_T", bound=Hashable)


class DisjointSet(_core.DisjointSet[_T]):
    """Groups that merge, with a fast answer to whether two items share a group.

    Use it to find a spanning tree, to tell which devices can reach each
    other, to cluster records that belong to the same person, or to track
    connected components as edges arrive: wherever groups only ever merge.
    Items are any hashable objects, and equal items are one item, as equal
    keys are in a dict.

    >>> network = DisjointSet()
    >>> network.merge_many([("a", "b"), ("b", "c"), ("d", "e")])
    3
    >>> network.connected("a", "c"), network.connected("a", "d")
    (True, False)
    >>> network.merge("c", "d")  # two groups became one
    True
    >>> network.size("a"), network.group_count, len(network)
    (5, 1, 5)
    >>> sorted(network.group("e"))
    ['a', 'b', 'c', 'd', 'e']

    Kruskal's algorithm keeps each edge that joins two groups:

    >>> edges = [(4, "a", "b"), (1, "b", "c"), (3, "a", "c"), (2, "c", "d")]
    >>> groups = DisjointSet()
    >>> [(u, v) for _, u, v in sorted(edges) if groups.merge(u, v)]
    [('b', 'c'), ('c', 'd'), ('a', 'c')]

    A set is made from groups, each an iterable of items, so a list of pairs
    loads as ``merge_many`` would load it:

    >>> links = DisjointSet([("a", "b"), ("c", "d")])
    >>> links.add_many(["e", "f"])
    >>> links.connected_many([("a", "b"), ("a", "c")])
    [True, False]
    >>> links
    DisjointSet([['a', 'b'], ['c', 'd'], ['e'], ['f']])
    >>> DisjointSet(links.groups()) == links
    True

    Calls and their cost, for a set of n items. Near constant means
    amortised inverse-Ackermann time, which stays below 5 for any input that
    fits in memory.

    - ``merge(a, b)``: join the groups of two items, adding either if it is
      new, and return whether two groups became one. Near constant.
    - ``add(item)``: add an item as a group of one, or do nothing if it is
      already there. O(1).
    - ``connected(a, b)``, ``size(item)``: whether two items share a group,
      and how many items an item's group holds. Near constant.
    - ``find(item)``: the item that represents an item's group. It changes
      when groups merge, so compare it rather than store it; it makes a
      good dict key for per-group totals. Near constant.
    - ``group(item)``: a new set of the members of an item's group. Costs
      the size of the group, not of the whole set.
    - ``groups()``: every group, as a list of sets, in the order of their
      earliest items. O(n).
    - ``group_count``, ``len(ds)``, ``item in ds``: O(1).
    - ``add_many(items)``, ``merge_many(pairs)``, ``connected_many(pairs)``:
      many items in one call, which saves a call into Rust per item. Pairs
      are tuples or lists of two, and a string given to ``add_many`` adds
      its characters, as ``set.update`` does. ``merge_many`` returns how
      many pairs joined two groups, and takes another set to merge its
      groups in. Near constant per item.
    - ``for item in ds``: the items in the order they were added, from a
      snapshot, so the set may change during the loop. O(n).
    - ``ds == other``: true when both hold the same items in the same
      groups, whatever their order or representatives. O(n).

    Groups only merge: there is no way to split a group or remove an item,
    because the structure can do neither efficiently. Rebuild from
    ``groups()`` instead.

    Writes add items they have not seen; reads do not. ``connected``,
    ``connected_many``, ``find``, ``size`` and ``group`` raise ``KeyError``
    for an item never added, as a dict would, which catches typos. An item
    that cannot be hashed raises ``TypeError``, and so does a string given
    as a group, since its characters would become the items.
    ``add_many``, ``merge_many`` and the constructor change nothing if they
    fail.

    A set can be shared between threads, on free-threaded builds too: every
    call is atomic. An item's ``__eq__`` must not use the set that holds
    it; doing so raises ``RuntimeError``.

    ``DisjointSet(ds)`` copies a set, as ``copy.copy(ds)`` does, keeping
    the order its items were added and each group's representative. A set
    pickles, cannot be hashed because it changes, and its ``repr`` rebuilds
    it, listing each group's items in the order they were added. Type
    checkers take the items' type, ``DisjointSet[str]``, inferred from the
    groups a set starts with.
    """

    # Pickles name the public path, as collections.abc does for its classes.
    __module__ = "aloy.structures"
    __slots__ = ()
