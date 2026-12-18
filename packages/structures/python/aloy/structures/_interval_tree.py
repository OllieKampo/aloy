"""The public IntervalTree: the compiled tree, with its documentation."""

from __future__ import annotations

from typing import TypeVar

from aloy.structures import _core

# Not `class IntervalTree[C: int | float, V]`: stubtest reports the
# __type_params__ such a class gets at runtime as missing from its stub.
_C = TypeVar("_C", bound=int | float)
_V = TypeVar("_V")


class IntervalTree(_core.IntervalTree[_C, _V]):
    """Ranges, each with a value, that answer what overlaps a range or covers a point.

    Use it to book rooms without clashes, to find the band or rule that
    applies to a number, or to track notes over a text: wherever ranges may
    overlap and the question is which of them touch a range or a point.
    Ranges are half-open, as slices are: ``add(540, 630, value)`` covers 540
    up to but not including 630, so a booking that ends at 630 does not
    clash with one that starts there. For ranges that never overlap and are
    only looked up by point, ``bisect`` on a sorted list of starts is faster.

    >>> bookings = IntervalTree()
    >>> bookings.add(540, 630, "planning")  # minutes since midnight
    >>> bookings.add(780, 840, "review")
    >>> bookings.overlapping(600, 660)
    [(540, 630, 'planning')]
    >>> bookings.overlaps(630, 780)  # free between the two
    False
    >>> bookings.add_if_free(600, 700, "interview")  # it clashes, so not added
    False
    >>> bookings.gaps(480, 1080)
    [(480, 540), (630, 780), (840, 1080)]

    Bands that cover a line, the last with no upper end:

    >>> import math
    >>> bands = IntervalTree([(0, 12_570, "0%"), (12_570, 50_270, "20%")])
    >>> bands.add(50_270, math.inf, "40%")
    >>> bands.at(31_000)
    [(12570, 50270, '20%')]
    >>> bands.at_many([9_000, 200_000])
    [[(0, 12570, '0%')], [(50270, inf, '40%')]]

    Entries may overlap, and one range may hold several values:

    >>> notes = IntervalTree()
    >>> notes.add(0, 14, "heading")
    >>> notes.add(5, 9, "misspelling")
    >>> notes.add(5, 9, "link")
    >>> [value for _, _, value in notes.at(7)]
    ['heading', 'misspelling', 'link']
    >>> notes.remove(5, 9, "misspelling")
    >>> notes
    IntervalTree([(0, 14, 'heading'), (5, 9, 'link')])
    >>> IntervalTree(list(notes)) == notes
    True

    Calls and their cost, for a tree of n entries. A query that finds k
    entries costs O(log n + k) when they are neighbours by start, as a
    calendar's are, and O(k log n) at worst, when a few long ranges lie
    among many short ones.

    - ``add(start, end, value)``: add an entry, after any already on the
      same range. O(log n).
    - ``add_if_free(start, end, value)``: add the entry only if nothing
      overlaps it, in one atomic call, and return whether it did. O(log n).
    - ``remove(start, end, value)``: remove the earliest added entry with an
      equal start, end and value, or raise ``ValueError``, as
      ``list.remove`` does. O(log n + m) for m entries on the same range.
    - ``overlapping(start, end)``, ``at(point)``: the entries that share a
      point with a range, or cover a point, as ``(start, end, value)``
      tuples. As a query.
    - ``overlaps(start, end)``: whether anything overlaps a range, without
      building a list. O(log n).
    - ``gaps(start, end)``: the free ranges inside a window, in order, each
      as wide as it can be. As a query over the window.
    - ``add_many(entries)``, ``remove_many(entries)``: many entries in one
      call. Every entry is checked before anything changes, so a failure
      changes nothing. As one call each.
    - ``overlapping_many(ranges)``, ``at_many(points)``,
      ``overlaps_many(ranges)``: one question of many ranges or points, in
      one call, with one answer each. As one call each.
    - ``len(tree)``: O(1). ``entry in tree``: as ``remove``.
    - ``for start, end, value in tree``: every entry in order, from a
      snapshot, so the tree may change during the loop. O(n).
    - ``clear()``: O(n). ``tree == other``: true when both list equal
      entries in the same order. O(n).

    Results come in order of start, then end, then the order entries were
    added, so the same query always gives the same answer. Values are never
    hashed, and need not be hashable.

    Coordinates are ints and floats, which mix and compare exactly:
    ``2**53 + 1`` sorts after ``2.0**53``, and each coordinate comes back as
    the type it went in as. ``math.inf`` ends a range that has no end.
    ``bool`` and NumPy numbers count as ints and floats; other types raise
    ``TypeError``, ``nan`` raises ``ValueError``, and an int outside the
    64-bit range raises ``OverflowError``. Every call that takes a range
    raises ``ValueError`` for an empty or reversed one, which catches
    swapped arguments, and an entry that is not a ``(start, end, value)``
    triple raises ``TypeError``. ``in`` raises nothing.

    A tree can be shared between threads, on free-threaded builds too:
    every call is atomic. A value's ``__eq__`` must not use the tree that
    holds it; doing so raises ``RuntimeError``.

    ``IntervalTree(tree)`` copies a tree, as ``copy.copy(tree)`` does, and
    ``tree.add_many(other)`` adds another tree's entries in its order. A
    tree pickles, cannot be hashed because it changes, and its ``repr``
    rebuilds it, with ``float('inf')`` for an infinite coordinate. Type
    checkers take both types, ``IntervalTree[int, str]``, inferred from the
    entries a tree starts with; a tree that mixes ints and floats has
    ``float`` coordinates.
    """

    # Pickles name the public path, as collections.abc does for its classes.
    __module__ = "aloy.structures"
    __slots__ = ()
