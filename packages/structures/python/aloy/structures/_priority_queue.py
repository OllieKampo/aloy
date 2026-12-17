"""The public PriorityQueue: the compiled queue, with its documentation."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from typing import Any, Literal, Self, TypeVar

from aloy.structures import _core

# Not `class PriorityQueue[T: Hashable, P: ...]`: stubtest reports the
# __type_params__ such a class gets at runtime as missing from its stub.
_T = TypeVar("_T", bound=Hashable)
_P = TypeVar("_P", bound=int | float | tuple[int | float, ...])


class PriorityQueue(_core.PriorityQueue[_T, _P]):
    """A priority queue whose items can change priority or leave while queued.

    Use it for a search frontier, a job or event queue, or a simulation: any
    queue in which a waiting item's priority changes or the item is cancelled.
    Each item is queued once. Pushing it again moves it, so there are no stale
    entries to skip as with ``heapq``. For a heap whose entries never change,
    ``heapq`` is faster.

    >>> jobs = PriorityQueue({"report": 5, "backup": 9, "email": 2})
    >>> jobs.push("backup", 1)  # re-prioritise
    >>> jobs.remove("report")  # cancel, and get its priority back
    5
    >>> jobs["email"], "report" in jobs, len(jobs)
    (2, False, 2)
    >>> plan = PriorityQueue(jobs)  # a copy, settings included
    >>> jobs.pop_through(2)  # everything due by 2
    [('backup', 1), ('email', 2)]
    >>> len(jobs), len(plan)
    (0, 2)

    A search pushes a node again whenever it finds a shorter path to it:

    >>> graph = {"a": {"b": 4, "c": 1}, "b": {}, "c": {"b": 2}}
    >>> best = {"a": 0}
    >>> frontier: PriorityQueue[str, int] = PriorityQueue({"a": 0})
    >>> while frontier:
    ...     node, cost = frontier.pop()
    ...     for neighbour, step in graph[node].items():
    ...         if cost + step < best.get(neighbour, float("inf")):
    ...             best[neighbour] = cost + step
    ...             frontier.push(neighbour, cost + step)  # insert or move
    >>> best
    {'a': 0, 'b': 3, 'c': 1}

    Priorities are ints, floats, or tuples of them, and the smallest pops
    first; ``reverse=True`` pops the largest first. Ints and floats compare
    exactly, as Python compares them. ``bool`` and NumPy integers and floats
    count as ints and floats; other types, such as ``Decimal`` or NumPy's
    ``bool_``, are refused. A priority comes back as an int or a float,
    whichever it went in as, and a tuple as a plain tuple. Tuples compare
    element by element, as Python compares them, but a queue holds numbers or
    tuples, not both at once.

    Type checkers take two parameters, the items' type and the priorities':
    ``PriorityQueue[str, float]`` pops ``tuple[str, float]``, so a popped
    priority needs no narrowing before arithmetic. The priority type is
    ``int``, ``float``, or a tuple of them, such as ``tuple[float, int]``.
    Both are inferred from the items a queue starts with, so annotate a queue
    that starts empty, or that starts with ints and will take floats:
    ``frontier: PriorityQueue[str, float] = PriorityQueue({"a": 0})``.

    Equal priorities pop first in, first out; ``ties="lifo"`` pops the most
    recent first. Pushing a queued item with the priority it already has
    changes nothing. With a new priority, it moves as though just pushed.
    Items are any hashable objects, and equal items are one entry, as equal
    keys are in a dict.

    Calls and their cost, for a queue of n items:

    - ``push(item, priority)``: insert an item, or change its priority.
      O(log n).
    - ``pop()``, ``peek()``: the first item and its priority, removed or
      left queued. O(log n) and O(1).
    - ``remove(item)``: remove any item and return its priority. O(log n).
    - ``queue[item]``, ``item in queue``, ``len(queue)``: O(1).
    - ``push_many(items)``, ``pop_many(n)``, ``pop_through(limit)``: many
      items in one call, which is faster than a loop. ``items`` is a mapping,
      an iterable of pairs that are tuples or lists of two, or another queue,
      whose items come in the order they were pushed.
      ``pop_many`` stops early if the queue runs out.
      ``pop_through`` takes every item at or below ``limit``, or at or above
      it with ``reverse=True``. O(log n) per item.
    - ``for item in queue``, ``items()``: the items, or the pairs, in pop
      order, left queued. The order is a snapshot, so the queue may change
      during the loop. O(n log n).
    - ``clear()``: O(n).
    - ``queue == other``: true when both have the same settings and would
      pop the same pairs in the same order. O(n log n).

    ``pop`` and ``peek`` on an empty queue raise ``IndexError``, and a
    missing item raises ``KeyError``. An unhashable item, a priority that is
    not a number or a tuple of numbers, or a priority of the other kind
    raises ``TypeError``. ``nan`` raises ``ValueError``, and an int beyond 64
    bits raises ``OverflowError``. ``push_many`` changes nothing if any pair
    fails.

    A queue can be shared between threads, on free-threaded builds too:
    every call is atomic. No call waits for an item to arrive. An item's
    ``__eq__`` must not use the queue that holds it; doing so raises
    ``RuntimeError``.

    ``PriorityQueue(queue)`` copies a queue, as ``copy.copy(queue)`` does,
    keeping its settings unless ``reverse`` or ``ties`` is given. It pickles,
    cannot be hashed because it changes, and its ``repr`` rebuilds it, listing
    the items in the order they were pushed.
    """

    # Pickles name the public path, as collections.abc does for its classes.
    __module__ = "aloy.structures"
    __slots__ = ()

    def __new__(
        cls,
        items: PriorityQueue[_T, _P]
        | Mapping[_T, _P]
        | Iterable[tuple[_T, _P]]
        | None = None,
        *,
        reverse: bool | None = None,
        ties: Literal["fifo", "lifo"] | None = None,
    ) -> Self:
        """Make a queue, loading ``items`` as ``push_many`` does."""
        if isinstance(items, _core.PriorityQueue):
            settings, items = _settings_and_pairs(items)
            reverse = settings["reverse"] if reverse is None else reverse
            ties = settings["ties"] if ties is None else ties
        return super().__new__(
            cls,
            items,
            reverse=False if reverse is None else reverse,
            ties="fifo" if ties is None else ties,
        )

    def push_many(
        self,
        items: PriorityQueue[_T, _P] | Mapping[_T, _P] | Iterable[tuple[_T, _P]],
    ) -> None:
        """Push many pairs in one call. All or nothing.

        ``items`` is a mapping of items to priorities, an iterable of
        (item, priority) pairs, or another queue, whose items come in the
        order they were pushed.

        Cost: O(log n) per pair.
        """
        if isinstance(items, _core.PriorityQueue):
            _, items = _settings_and_pairs(items)
        super().push_many(items)


def _settings_and_pairs(
    queue: _core.PriorityQueue[Any, Any],
) -> tuple[dict[str, Any], list[tuple[Any, Any]]]:
    """Read a queue's settings, and its pairs in the order they were pushed."""
    # The snapshot copy.copy takes, under one lock: a partial of the class
    # holding the settings, then the pairs in push order, which rebuild the
    # same pops under either tie rule where pop order would not.
    make, _, pairs = queue.__reduce__()
    return make.keywords, pairs
