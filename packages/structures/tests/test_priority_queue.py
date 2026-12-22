"""PriorityQueue through the binding: behaviour, errors, protocols, threads."""

import copy
import functools
import gc
import json
import math
import numbers
import pickle
import threading
import weakref
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.structures import PriorityQueue

# The design's examples.


def test_the_job_queue_example_behaves_as_designed() -> None:
    jobs = PriorityQueue()
    jobs.push_many({"report": 5, "backup": 9, "email": 2})
    jobs.push("backup", 1)
    jobs.remove("report")
    assert jobs["email"] == 2
    assert "report" not in jobs
    assert jobs.pop_through(2) == [("backup", 1), ("email", 2)]
    assert len(jobs) == 0


def a_star(start, goal, neighbours, heuristic):
    cost = {start: 0.0}
    frontier = PriorityQueue()
    frontier.push(start, (heuristic(start), 0.0))
    while frontier:
        node, _ = frontier.pop()
        if node == goal:
            return cost[node]
        for nxt, step in neighbours(node):
            new_cost = cost[node] + step
            if new_cost < cost.get(nxt, math.inf):
                cost[nxt] = new_cost
                h = heuristic(nxt)
                frontier.push(nxt, (new_cost + h, h))
    return None


def test_the_a_star_example_finds_the_shortest_path_round_a_wall() -> None:
    wall = {(2, y) for y in range(0, 4)}

    def neighbours(cell):
        x, y = cell
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if nxt not in wall and 0 <= nxt[0] < 5 and 0 <= nxt[1] < 5:
                yield nxt, 1.0

    def heuristic(cell):
        return abs(cell[0] - 4) + abs(cell[1])

    assert a_star((0, 0), (4, 0), neighbours, heuristic) == 12.0


# Order.


def test_smallest_first_and_largest_first_when_reversed() -> None:
    pairs = [("a", 3), ("b", 1), ("c", 2)]
    assert list(PriorityQueue(pairs)) == ["b", "c", "a"]
    assert list(PriorityQueue(pairs, reverse=True)) == ["a", "c", "b"]


def test_ties_are_first_in_first_out_unless_lifo() -> None:
    pairs = [("a", 1), ("b", 1), ("c", 1)]
    assert list(PriorityQueue(pairs)) == ["a", "b", "c"]
    assert list(PriorityQueue(pairs, ties="lifo")) == ["c", "b", "a"]
    assert list(PriorityQueue(pairs, reverse=True)) == ["a", "b", "c"]
    assert list(PriorityQueue(pairs, reverse=True, ties="lifo")) == ["c", "b", "a"]


def test_reversed_is_refused_rather_than_indexing_by_position() -> None:
    with pytest.raises(TypeError, match="'PriorityQueue' object is not reversible"):
        reversed(PriorityQueue({0: 9, 1: 8}))


def test_repushing_an_equal_priority_changes_nothing() -> None:
    queue = PriorityQueue([("a", 1), ("b", 1)])
    queue.push("a", 1.0)
    assert type(queue["a"]) is int
    assert list(queue) == ["a", "b"]


def test_a_changed_priority_counts_as_newly_pushed() -> None:
    queue = PriorityQueue([("a", 2), ("b", 1)])
    queue.push("a", 1)
    assert list(queue) == ["b", "a"]


def test_equal_items_share_one_entry_as_dict_keys_do() -> None:
    queue = PriorityQueue([(1, 5), (1.0, 3), (True, 4)])
    assert len(queue) == 1
    assert queue[1] == 4


def test_an_int_is_found_and_removed_through_an_equal_float_or_bool() -> None:
    queue = PriorityQueue([(True, 1), (2, 2), (2**70, 3)])
    assert queue[1] == 1
    assert queue.remove(2.0) == 2
    assert 2 not in queue
    queue.push(2, 4)
    assert queue.pop() == (True, 1)
    assert 1 not in queue
    assert queue.pop_many(2) == [(2**70, 3), (2, 4)]


def test_pop_many_and_pop_through() -> None:
    queue = PriorityQueue({"a": 1, "b": 2, "c": 3})
    assert queue.pop_many(2) == [("a", 1), ("b", 2)]
    assert queue.pop_many(5) == [("c", 3)]
    assert queue.pop_many(0) == []
    assert queue.pop_through(10) == []
    reversed_queue = PriorityQueue({"a": 1, "b": 5, "c": 3}, reverse=True)
    assert reversed_queue.pop_through(3) == [("b", 5), ("c", 3)]


def test_peek_leaves_the_item_queued() -> None:
    queue = PriorityQueue({"a": 2, "b": 1})
    assert queue.peek() == ("b", 1)
    assert len(queue) == 2


def test_push_many_applies_pairs_in_order() -> None:
    queue = PriorityQueue()
    queue.push_many([("a", 5), ("b", 2), ("a", 1)])
    assert queue.items() == [("a", 1), ("b", 2)]


def test_iteration_works_from_a_snapshot() -> None:
    queue = PriorityQueue({"a": 1, "b": 2})
    seen = []
    for item in queue:
        seen.append(item)
        queue.push("c", 0)
    assert seen == ["a", "b"]
    assert len(queue) == 3


def test_clear_empties_the_queue_and_frees_either_kind() -> None:
    queue = PriorityQueue({"a": 1})
    queue.clear()
    assert len(queue) == 0
    queue.push("a", (1, 2))
    assert queue["a"] == (1, 2)


# Numbers.


def test_ints_and_floats_compare_exactly() -> None:
    queue = PriorityQueue([("float", 2.0**53), ("int", 2**53 + 1)])
    assert queue.pop() == ("float", 2.0**53)
    queue = PriorityQueue([("big", 2**63 - 1), ("bigger", 2.0**63)])
    assert list(queue) == ["big", "bigger"]


def test_priorities_come_back_as_ints_or_floats_as_they_went_in() -> None:
    queue = PriorityQueue({"a": 1, "b": 1.5, "c": -0.0})
    assert [type(p) for _, p in queue.items()] == [float, int, float]
    tuples = PriorityQueue({"t": (1, 2.5)})
    value = tuples["t"]
    assert value == (1, 2.5)
    assert [type(v) for v in value] == [int, float]


def test_tuples_compare_element_by_element_and_may_differ_in_length() -> None:
    queue = PriorityQueue({"long": (1, 0), "short": (1,), "empty": ()})
    assert list(queue) == ["empty", "short", "long"]


def test_the_64_bit_limits_are_accepted() -> None:
    queue = PriorityQueue({"min": -(2**63), "max": 2**63 - 1})
    assert queue.items() == [("min", -(2**63)), ("max", 2**63 - 1)]
    assert math.inf in PriorityQueue({math.inf: math.inf})


class IndexLike:
    """Stands in for a NumPy integer: not an int, but has __index__."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value


class FloatSubclass(float):
    """Stands in for numpy.float64, which subclasses float."""


class RealLike:
    """Stands in for numpy.float32: a registered Real with __float__."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __float__(self) -> float:
        return self.value


numbers.Real.register(RealLike)


def test_bool_and_numpy_like_numbers_count_as_ints_and_floats() -> None:
    queue = PriorityQueue()
    queue.push_many(
        [("bool", True), ("index", IndexLike(3)), ("sub", FloatSubclass(2.5))]
    )
    queue.push("real", RealLike(0.5))
    assert queue.items() == [("real", 0.5), ("bool", 1), ("sub", 2.5), ("index", 3)]
    assert type(queue["bool"]) is int
    assert type(queue["sub"]) is float
    tuples = PriorityQueue({"t": (IndexLike(4), True, FloatSubclass(0.5))})
    assert tuples["t"] == (4, 1, 0.5)


def test_numpy_numbers_when_numpy_is_installed() -> None:
    np = pytest.importorskip("numpy")
    queue = PriorityQueue({"a": np.int64(3), "b": np.float32(1.5), "c": np.float64(2)})
    assert queue.items() == [("b", 1.5), ("c", 2.0), ("a", 3)]


# Errors, with the text a caller sees.


@pytest.mark.parametrize(
    "priority", ["high", None, Decimal("1.5"), Fraction(1, 2), [1, 2]]
)
def test_other_types_are_refused_with_a_fix(priority: object) -> None:
    with pytest.raises(
        TypeError, match="a priority must be an int, a float or a tuple"
    ):
        PriorityQueue().push("a", priority)
    with pytest.raises(TypeError, match="map it to a number first"):
        PriorityQueue().push("a", priority)


def test_a_nested_tuple_is_refused() -> None:
    with pytest.raises(TypeError, match=r"element 1 is \(2, 3\) \(tuple\); flatten it"):
        PriorityQueue().push("a", (1, (2, 3)))


def test_nan_is_refused() -> None:
    with pytest.raises(ValueError, match=r"a priority cannot be nan.*math.inf"):
        PriorityQueue().push("a", math.nan)
    with pytest.raises(ValueError, match="cannot be nan"):
        PriorityQueue().push("a", (1, math.nan))


@pytest.mark.parametrize("priority", [2**63, -(2**63) - 1, IndexLike(2**70)])
def test_ints_beyond_64_bits_are_refused(priority: object) -> None:
    with pytest.raises(OverflowError, match=r"outside the 64-bit range.*use a float"):
        PriorityQueue().push("a", priority)


def test_one_kind_of_priority_at_a_time() -> None:
    queue = PriorityQueue({"a": 1})
    expected = (
        r"this queue holds numbers as priorities, so it cannot compare them with "
        r"\(1, 2\) \(tuple\), which is a tuple; use numbers here too, or clear "
        r"the queue first"
    )
    with pytest.raises(TypeError, match=expected):
        queue.push("b", (1, 2))
    with pytest.raises(TypeError, match="holds numbers as priorities"):
        queue.pop_through((1,))
    tuples = PriorityQueue({"a": (1,)})
    with pytest.raises(
        TypeError, match=r"holds tuples as priorities.*which is a number"
    ):
        tuples.push("a", 1)
    assert PriorityQueue().pop_through((1,)) == []


def test_empty_queues_raise_index_error() -> None:
    with pytest.raises(IndexError, match=r"pop from an empty PriorityQueue; check `if"):
        PriorityQueue().pop()
    with pytest.raises(IndexError, match="peek from an empty PriorityQueue"):
        PriorityQueue().peek()


def test_missing_items_raise_key_error() -> None:
    queue = PriorityQueue({"a": 1})
    with pytest.raises(KeyError, match=r"'b' \(str\) is not in the queue; check"):
        queue.remove("b")
    with pytest.raises(KeyError, match="is not in the queue"):
        queue["b"]


def test_unhashable_items_are_refused_with_a_fix() -> None:
    with pytest.raises(
        TypeError, match=r"\[1\] \(list\) is not; use a hashable"
    ) as info:
        PriorityQueue().push([1], 1)
    assert isinstance(info.value.__cause__, TypeError)
    with pytest.raises(TypeError, match="must be hashable"):
        [1] in PriorityQueue()  # noqa: B015


def test_bad_arguments_are_refused() -> None:
    with pytest.raises(
        ValueError,
        match=r"pop_many takes a count of 0 or more, but got -1 \(int\); clamp a "
        r"computed count with max\(n, 0\), or pass len\(queue\) to pop every item",
    ):
        PriorityQueue().pop_many(-1)
    with pytest.raises(
        ValueError,
        match=r"but got -1180591620717411303424 \(int\); clamp a computed count",
    ):
        PriorityQueue().pop_many(-(2**70))
    with pytest.raises(
        TypeError,
        match=r"takes a count, an int of 0 or more, but got 1\.5 \(float\); convert "
        r"it with int\(n\), or to pop by priority rather than by count, call "
        r"pop_through\(limit\)",
    ):
        PriorityQueue().pop_many(1.5)  # type: ignore[arg-type]
    with pytest.raises(
        ValueError,
        match=r"ties must be 'fifo' or 'lifo', but got 'random' \(str\); pass "
        r"ties='fifo' to pop the earliest of equal priorities first, or "
        r"ties='lifo' for the most recent",
    ):
        PriorityQueue(ties="random")  # type: ignore[arg-type]
    with pytest.raises(
        TypeError,
        match=r"ties must be 'fifo' or 'lifo', but got 1 \(int\); pass ties='fifo'",
    ):
        PriorityQueue(ties=1)  # type: ignore[arg-type]
    with pytest.raises(
        TypeError,
        match=r"reverse must be True or False, but got 'yes' \(str\); pass "
        r"reverse=True to pop the largest priority first, or reverse=False for "
        r"the smallest",
    ):
        PriorityQueue(reverse="yes")  # type: ignore[arg-type]
    with pytest.raises(
        TypeError,
        match=r"pairs, or another PriorityQueue, but element 1 is 5 \(int\)",
    ):
        PriorityQueue([("a", 1), 5])  # type: ignore[list-item]
    with pytest.raises(
        TypeError,
        match=r"items must be a mapping of items to priorities, an iterable of "
        r"\(item, priority\) pairs, or another PriorityQueue, but got 5 \(int\); "
        r"pass a dict, such as \{'email': 2\}, or a list of pairs, such as "
        r"\[\('email', 2\)\]",
    ):
        PriorityQueue(5)  # type: ignore[arg-type]


def test_one_pair_passed_alone_is_shown_how_to_pass_it() -> None:
    expected = (
        r"element 0 is 'email' \(str\); for one pair, wrap it in a list, "
        r"as \[\('email', 2\)\]"
    )
    with pytest.raises(TypeError, match=expected):
        PriorityQueue(("email", 2))  # type: ignore[arg-type]
    queue = PriorityQueue()
    with pytest.raises(TypeError, match=expected):
        queue.push_many(["email", 2])  # type: ignore[arg-type]
    with pytest.raises(
        TypeError, match=r"wrap it in a list, as \[\('job', \(1, 2\)\)\]"
    ):
        queue.push_many(("job", (1, 2)))  # type: ignore[arg-type]
    assert len(queue) == 0


def test_two_pairs_are_not_mistaken_for_one() -> None:
    queue = PriorityQueue()
    usual = r"; make each pair a tuple, or a list of two$"
    # Refused at the second element, or at a first that is a malformed
    # pair, or with a second half that is no priority.
    with pytest.raises(TypeError, match=r"element 1 is 5 \(int\)" + usual):
        queue.push_many([("a", 1), 5])  # type: ignore[list-item]
    with pytest.raises(
        TypeError, match=r"element 0 is \('a', 1, 'x'\) \(tuple\)" + usual
    ):
        queue.push_many([("a", 1, "x"), ("b", 2)])  # type: ignore[list-item]
    with pytest.raises(TypeError, match=r"element 0 is 5 \(int\)" + usual):
        queue.push_many([5, ("a", 1)])  # type: ignore[list-item]
    # A half too long to quote whole gets the usual fix too.
    with pytest.raises(TypeError, match=usual):
        queue.push_many(("x" * 100, 2))  # type: ignore[arg-type]
    assert len(queue) == 0


def test_arguments_take_what_the_standard_library_takes() -> None:
    assert repr(PriorityQueue(reverse=1)) == "PriorityQueue(reverse=True)"
    queue = PriorityQueue({"a": 1, "b": 2})
    assert queue.pop_many(2**64) == [("a", 1), ("b", 2)]


def test_pairs_may_be_lists_as_json_gives_them() -> None:
    queue = PriorityQueue(json.loads('[["email", 2], ["backup", 9]]'))
    assert queue.items() == [("email", 2), ("backup", 9)]
    with pytest.raises(
        TypeError, match=r"element 0 is \['a', 1, 2\] \(list\); make each pair a tuple"
    ):
        queue.push_many([["a", 1, 2]])
    assert len(queue) == 2


def test_items_that_mix_kinds_are_refused_whole() -> None:
    with pytest.raises(
        TypeError,
        match=r"items mix numbers and tuples.*first priority is a tuple, "
        r"and 1 \(int\) is a number",
    ):
        PriorityQueue([("a", (1,)), ("b", 1)])
    queue = PriorityQueue()
    with pytest.raises(
        TypeError,
        match=r"first priority is a number, and \(1,\) \(tuple\) is a tuple; "
        r"use numbers for every item, or tuples for every item",
    ):
        queue.push_many([("a", 1), ("b", (1,))])
    assert len(queue) == 0


def test_push_many_is_all_or_nothing() -> None:
    queue = PriorityQueue({"a": 1})
    with pytest.raises(ValueError):
        queue.push_many([("b", 2), ("c", math.nan)])
    with pytest.raises(TypeError):
        queue.push_many([("b", 2), ("c", (3,))])
    with pytest.raises(TypeError):
        queue.push_many([("b", 2), ([3], 3)])
    assert queue.items() == [("a", 1)]


class SameHash:
    """Items that all share a hash, so the queue must call __eq__."""

    def __init__(self, name: str, on_eq=None) -> None:
        self.name = name
        self.on_eq = on_eq

    def __hash__(self) -> int:
        return 1

    def __eq__(self, other: object) -> bool:
        if self.on_eq is not None:
            self.on_eq()
        return isinstance(other, SameHash) and other.name == self.name

    def __repr__(self) -> str:
        return f"SameHash({self.name!r})"


def test_a_failing_eq_leaves_push_many_with_no_effect() -> None:
    def fail() -> None:
        raise ArithmeticError("boom")

    queue = PriorityQueue({SameHash("a", on_eq=fail): 1})
    with pytest.raises(ArithmeticError):
        queue.push_many([(SameHash("b"), 2), (SameHash("c"), 3)])
    assert len(queue) == 1
    queue.clear()
    queue.push_many([(SameHash("b"), 2), (SameHash("c"), 3)])
    assert [item.name for item in queue] == ["b", "c"]


def test_an_item_whose_eq_uses_the_queue_gets_runtime_error() -> None:
    queue = PriorityQueue()
    queue.push(SameHash("a", on_eq=lambda: len(queue)), 1)
    with pytest.raises(RuntimeError, match=r"from inside one of its own calls.*__eq__"):
        queue.push(SameHash("b"), 2)
    assert len(queue) == 1


def test_an_item_whose_hash_uses_the_queue_is_fine() -> None:
    queue = PriorityQueue()

    class Watcher:
        def __hash__(self) -> int:
            return len(queue)

    item = Watcher()
    queue.push(item, 1)
    assert queue.pop() == (item, 1)


def test_an_item_whose_finaliser_uses_the_queue_does_not_deadlock() -> None:
    queue = PriorityQueue()
    seen: list[int] = []

    class Key:
        def __init__(self, value: int) -> None:
            self.value = value

        def __hash__(self) -> int:
            return self.value

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Key) and other.value == self.value

        def __del__(self) -> None:
            seen.append(len(queue))

    queue.push(Key(1), 1)
    queue.remove(Key(1))
    assert 0 in seen


# Protocols.


def test_it_is_a_collection_but_not_a_mapping() -> None:
    queue = PriorityQueue({"a": 1})
    assert isinstance(queue, Collection)
    assert not isinstance(queue, Mapping)
    assert bool(queue)
    assert not PriorityQueue()


def test_equality_needs_the_same_settings_and_the_same_pops() -> None:
    assert PriorityQueue({"a": 1, "b": 1}) == PriorityQueue([("a", 1.0), ("b", 1)])
    assert PriorityQueue({"a": 1, "b": 1}) != PriorityQueue([("b", 1), ("a", 1)])
    assert PriorityQueue({"a": 1}) != PriorityQueue({"a": 1}, reverse=True)
    assert PriorityQueue({"a": 1}) != PriorityQueue({"a": 1}, ties="lifo")
    assert PriorityQueue({"a": 1}) != {"a": 1}
    with pytest.raises(TypeError, match="unhashable"):
        hash(PriorityQueue())


def rebuild(queue: PriorityQueue) -> PriorityQueue:
    return eval(repr(queue), {"PriorityQueue": PriorityQueue})


def test_the_repr_rebuilds_infinite_priorities() -> None:
    numbers = PriorityQueue([("a", math.inf), ("b", -math.inf), ("c", 0.1)])
    assert repr(numbers) == (
        "PriorityQueue([('a', float('inf')), ('b', float('-inf')), ('c', 0.1)])"
    )
    tuples = PriorityQueue([("a", (1, -math.inf)), ("b", (2,)), ("c", ())])
    for queue in [numbers, tuples]:
        assert rebuild(queue) == queue


def test_the_repr_rebuilds_the_queue_under_either_tie_rule() -> None:
    for options in [{}, {"ties": "lifo"}, {"reverse": True}]:
        queue = PriorityQueue([("a", 1), ("b", 1), ("c", 0)], **options)
        queue.push("c", 1)
        queue.push("a", 1)
        assert rebuild(queue) == queue
    assert repr(PriorityQueue()) == "PriorityQueue()"
    assert repr(PriorityQueue(ties="lifo")) == "PriorityQueue(ties='lifo')"
    assert repr(PriorityQueue({"a": (1, 2.5)}, reverse=True)) == (
        "PriorityQueue([('a', (1, 2.5))], reverse=True)"
    )


def test_an_item_that_prints_its_queue_shows_it_as_an_ellipsis() -> None:
    queue = PriorityQueue()

    class Node:
        def __repr__(self) -> str:
            return f"Node({queue!r})"

    queue.push(Node(), 1)
    assert repr(queue) == "PriorityQueue([(Node(...), 1)])"


def test_a_subclass_prints_its_own_name() -> None:
    class Jobs(PriorityQueue):
        pass

    assert repr(Jobs({"a": 1})) == "Jobs([('a', 1)])"


@pytest.mark.parametrize("ties", ["fifo", "lifo"])
def test_pickle_and_copy_keep_the_order(ties: str) -> None:
    queue = PriorityQueue([("a", 1), ("b", 1), ("c", 0.5)], ties=ties, reverse=True)
    for clone in [
        pickle.loads(pickle.dumps(queue)),
        copy.copy(queue),
        copy.deepcopy(queue),
        PriorityQueue(queue),
    ]:
        assert clone == queue
        assert clone is not queue
        assert type(clone) is PriorityQueue


def test_a_pickle_names_the_public_class_not_the_compiled_one() -> None:
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        data = pickle.dumps(PriorityQueue({"a": 1}), protocol)
        assert b"aloy.structures" in data
        assert b"_core" not in data


def test_deepcopy_keeps_an_items_link_to_its_queue() -> None:
    queue = PriorityQueue()
    job = Job()
    job.queue = queue
    queue.push(job, 1)
    for clone in [copy.deepcopy(queue), pickle.loads(pickle.dumps(queue))]:
        assert next(iter(clone)).queue is clone


@dataclass(frozen=True)
class Key:
    name: str


class Job:
    """Refers back to the queue that holds it. At module level, so it pickles."""

    queue: PriorityQueue


def test_deepcopy_copies_the_items_and_copy_shares_them() -> None:
    key = Key("frame")
    queue = PriorityQueue({key: 1})
    assert next(iter(copy.copy(queue))) is key
    copied = next(iter(copy.deepcopy(queue)))
    assert copied == key
    assert copied is not key


def test_it_pickles_under_every_protocol() -> None:
    queue = PriorityQueue([("a", 1), ("b", 1.5)], ties="lifo", reverse=True)
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        clone = pickle.loads(pickle.dumps(queue, protocol))
        assert clone == queue
        assert type(clone) is PriorityQueue


def test_settings_given_with_a_queue_replace_its_own() -> None:
    queue = PriorityQueue([("a", 1), ("b", 1), ("c", 0)], reverse=True, ties="lifo")
    assert repr(PriorityQueue(queue, ties="fifo")) == (
        "PriorityQueue([('a', 1), ('b', 1), ('c', 0)], reverse=True)"
    )
    assert repr(PriorityQueue(queue, reverse=False)) == (
        "PriorityQueue([('a', 1), ('b', 1), ('c', 0)], ties='lifo')"
    )
    # The pairs come in push order, as though pushed again under the new rule.
    assert queue.items() == [("b", 1), ("a", 1), ("c", 0)]
    assert PriorityQueue(queue, ties="fifo").items() == [("a", 1), ("b", 1), ("c", 0)]
    assert PriorityQueue({"a": 1}, reverse=None, ties=None) == PriorityQueue({"a": 1})


def test_a_copy_through_the_constructor_shares_the_items() -> None:
    key = Key("frame")
    queue = PriorityQueue({key: 1})
    clone = PriorityQueue(queue)
    assert next(iter(clone)) is key
    clone.pop()
    assert len(queue) == 1


def test_a_subclass_copies_into_whichever_class_is_called() -> None:
    class Jobs(PriorityQueue):
        pass

    jobs = Jobs(PriorityQueue({"a": 1}, ties="lifo"))
    assert repr(jobs) == "Jobs([('a', 1)], ties='lifo')"
    assert type(PriorityQueue(jobs)) is PriorityQueue


def test_push_many_merges_another_queue_in_its_push_order() -> None:
    queue = PriorityQueue({"a": 5, "x": 0})
    other = PriorityQueue([("b", 1), ("a", 1), ("c", 1)], reverse=True, ties="lifo")
    queue.push_many(other)
    # a moves as though just pushed. The other queue's settings do not carry.
    assert repr(queue) == "PriorityQueue([('x', 0), ('b', 1), ('a', 1), ('c', 1)])"
    assert len(other) == 3
    queue.push_many(queue)
    assert repr(queue) == "PriorityQueue([('x', 0), ('b', 1), ('a', 1), ('c', 1)])"


def test_a_queue_of_the_other_kind_is_refused_whole() -> None:
    queue = PriorityQueue({"a": 1})
    tuples = PriorityQueue({"b": (2,), "c": (3,)})
    with pytest.raises(
        TypeError,
        match=r"holds numbers as priorities, so it cannot compare them with "
        r"\(2,\) \(tuple\)",
    ):
        queue.push_many(tuples)
    assert repr(queue) == "PriorityQueue([('a', 1)])"


def test_a_cycle_through_a_queue_is_collected() -> None:
    queue = PriorityQueue()
    job = Job()
    job.queue = queue
    queue.push(job, 1)
    alive = weakref.ref(job)
    del queue, job
    gc.collect()
    assert alive() is None


def test_it_can_be_parametrised_for_type_checkers() -> None:
    alias = PriorityQueue[str, float]
    assert alias.__origin__ is PriorityQueue
    assert alias.__args__ == (str, float)
    assert alias().__class__ is PriorityQueue


# Threads: on free-threaded builds these run truly in parallel.


def test_threads_sharing_a_queue_lose_and_duplicate_nothing() -> None:
    queue = PriorityQueue()
    threads, per_thread = 8, 2_000
    start = threading.Barrier(threads)
    popped: list[list[str]] = [[] for _ in range(threads)]

    def work(index: int) -> None:
        start.wait()
        for n in range(per_thread):
            queue.push(f"{index}-{n}", n % 17)
            if n % 3 == 0:
                popped[index].append(queue.pop()[0])

    workers = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    everything = [item for chunk in popped for item in chunk]
    everything += [item for item, _ in queue.pop_many(len(queue))]
    assert len(everything) == threads * per_thread
    assert len(set(everything)) == threads * per_thread


def test_threads_loading_and_taking_large_batches_lose_nothing() -> None:
    # Batches this large do their Rust work with the interpreter released.
    queue = PriorityQueue()
    threads, batch = 4, 12_000
    start = threading.Barrier(threads)
    taken: list[list[str]] = [[] for _ in range(threads)]

    def work(index: int) -> None:
        start.wait()
        queue.push_many((f"{index}-{n}", n) for n in range(batch))
        assert len(queue.items()) >= batch
        taken[index].extend(item for item, _ in queue.pop_many(batch))

    workers = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    everything = [item for chunk in taken for item in chunk]
    everything += [item for item, _ in queue.pop_many(len(queue))]
    assert len(everything) == threads * batch
    assert len(set(everything)) == threads * batch


def test_threads_repushing_the_same_items_keep_one_entry_each() -> None:
    queue = PriorityQueue()
    threads = 8
    start = threading.Barrier(threads)

    def work(index: int) -> None:
        start.wait()
        for n in range(2_000):
            queue.push(n % 50, (n * (index + 1)) % 101)

    workers = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert sorted(queue) == list(range(50))


def test_a_copy_taken_while_another_thread_loads_holds_whole_batches() -> None:
    # Batches this large load with the interpreter released, so copies are
    # taken between and during loads on GIL builds too.
    queue = PriorityQueue()
    batches, batch = 5, 10_000
    sizes: list[int] = []

    def load() -> None:
        for b in range(batches):
            queue.push_many((f"{b}-{n}", n) for n in range(batch))

    loader = threading.Thread(target=load)
    loader.start()
    while loader.is_alive():
        sizes.append(len(PriorityQueue(queue)))
    loader.join()
    assert all(size % batch == 0 for size in sizes)
    assert PriorityQueue(queue) == queue


# Against a plain model.


class Model:
    """A dict of item to (priority, sequence), scanned in full to pop."""

    def __init__(self, reverse: bool, ties: str) -> None:
        self.entries: dict[object, tuple[object, int]] = {}
        self.seq = 0
        self.reverse = reverse
        self.ties = ties

    def _compare(self, a, b) -> int:
        (pa, sa), (pb, sb) = a[1], b[1]
        if pa != pb:
            smaller = pa < pb
            return -1 if smaller != self.reverse else 1
        earlier = sa < sb
        return -1 if earlier == (self.ties == "fifo") else 1

    def sorted(self):
        ordered = sorted(self.entries.items(), key=functools.cmp_to_key(self._compare))
        return [(item, priority) for item, (priority, _) in ordered]

    def kind(self):
        for priority, _ in self.entries.values():
            return tuple if isinstance(priority, tuple) else int
        return None

    def push(self, item, priority) -> None:
        kind = tuple if isinstance(priority, tuple) else int
        if self.kind() not in (None, kind):
            raise TypeError
        if item in self.entries and self.entries[item][0] == priority:
            return
        self.entries[item] = (priority, self.seq)
        self.seq += 1

    def push_many(self, pairs) -> None:
        kinds = {tuple if isinstance(p, tuple) else int for _, p in pairs}
        if len(kinds | {self.kind()} - {None}) > 1:
            raise TypeError
        for item, priority in pairs:
            self.push(item, priority)

    def pop(self):
        if not self.entries:
            raise IndexError
        item, priority = self.sorted()[0]
        del self.entries[item]
        return item, priority

    def pop_through(self, limit):
        kind = tuple if isinstance(limit, tuple) else int
        if self.kind() not in (None, kind):
            raise TypeError
        due = []
        for item, priority in self.sorted():
            if priority < limit if self.reverse else priority > limit:
                break
            due.append((item, priority))
            del self.entries[item]
        return due

    def in_push_order(self):
        ordered = sorted(self.entries.items(), key=lambda entry: entry[1][1])
        return [(item, priority) for item, (priority, _) in ordered]


numbers_strategy = st.one_of(
    st.integers(-3, 3), st.sampled_from([-1.5, 0.0, 0.5, 1.0, 2.0])
)


def priorities(kind: type) -> st.SearchStrategy:
    if kind is tuple:
        return st.lists(numbers_strategy, max_size=2).map(tuple)
    return numbers_strategy


class Clash(int):
    """An int that shares its hash with every other int, so equal hashes
    chain in the queue's table."""

    def __hash__(self) -> int:
        return int(self) % 2


def operations_on(items: st.SearchStrategy[object]) -> st.SearchStrategy[list]:
    push = st.tuples(st.just("push"), items, st.booleans(), st.data())
    # Pushes are weighted, and runs are at least 10 steps long, so that
    # queues grow long enough for several items to share a hash.
    return st.lists(
        st.one_of(
            push,
            push,
            push,
            st.tuples(
                st.just("push_many"),
                st.lists(items, max_size=4),
                st.booleans(),
                st.data(),
            ),
            st.tuples(st.just("pop")),
            st.tuples(st.just("pop_many"), st.integers(0, 4)),
            st.tuples(st.just("pop_through"), st.booleans(), st.data()),
            st.tuples(st.just("peek")),
            st.tuples(st.just("lookup"), items),
            st.tuples(st.just("remove"), items),
            st.tuples(st.just("clear")),
        ),
        min_size=10,
        max_size=60,
    )


# Clash ints share hashes, so lookups walk chains and call __eq__. Plain
# numbers mix ints, which are found by value, with equal floats and bools,
# which must find them, and with ints that share a hash or exceed 64 bits.
plain_numbers = st.one_of(
    st.integers(-3, 9),
    st.sampled_from([1.0, 2.5, True, False, 2**64, 2**64 + 2**61 - 1]),
)


@settings(derandomize=True, max_examples=300, deadline=None)
@given(
    reverse=st.booleans(),
    ties=st.sampled_from(["fifo", "lifo"]),
    kind=st.sampled_from([int, tuple]),
    steps=st.one_of(
        operations_on(st.integers(0, 6).map(Clash)), operations_on(plain_numbers)
    ),
)
def test_matches_a_plain_model(reverse: bool, ties: str, kind: type, steps) -> None:
    queue = PriorityQueue(reverse=reverse, ties=ties)
    model = Model(reverse, ties)
    other = int if kind is tuple else tuple
    for step in steps:
        if step[0] == "push":
            _, item, wrong_kind, data = step
            offered = (int if kind is tuple else tuple) if wrong_kind else kind
            priority = data.draw(priorities(offered))
            try:
                model.push(item, priority)
            except TypeError:
                with pytest.raises(TypeError):
                    queue.push(item, priority)
            else:
                queue.push(item, priority)
        elif step[0] == "push_many":
            _, items, mixed, data = step
            offered = priorities(kind)
            if mixed:
                offered = st.one_of(offered, priorities(other))
            pairs = [(item, data.draw(offered)) for item in items]
            try:
                model.push_many(pairs)
            except TypeError:
                with pytest.raises(TypeError):
                    queue.push_many(pairs)
            else:
                queue.push_many(pairs)
        elif step[0] == "pop":
            try:
                expected = model.pop()
            except IndexError:
                with pytest.raises(IndexError):
                    queue.pop()
            else:
                assert queue.pop() == expected
        elif step[0] == "pop_many":
            count, expected = step[1], []
            while model.entries and len(expected) < count:
                expected.append(model.pop())
            assert repr(queue.pop_many(count)) == repr(expected)
        elif step[0] == "pop_through":
            _, wrong_kind, data = step
            limit = data.draw(priorities(other if wrong_kind else kind))
            try:
                expected = model.pop_through(limit)
            except TypeError:
                with pytest.raises(TypeError):
                    queue.pop_through(limit)
            else:
                assert repr(queue.pop_through(limit)) == repr(expected)
        elif step[0] == "peek":
            if model.entries:
                assert repr(queue.peek()) == repr(model.sorted()[0])
            else:
                with pytest.raises(IndexError):
                    queue.peek()
        elif step[0] == "lookup":
            item = step[1]
            assert (item in queue) == (item in model.entries)
            if item in model.entries:
                assert repr(queue[item]) == repr(model.entries[item][0])
            else:
                with pytest.raises(KeyError):
                    queue[item]
        elif step[0] == "remove":
            item = step[1]
            if item in model.entries:
                assert queue.remove(item) == model.entries.pop(item)[0]
            else:
                with pytest.raises(KeyError):
                    queue.remove(item)
        else:
            queue.clear()
            model.entries.clear()
        # repr tells 1 from 1.0, so priorities come back as they went in.
        assert repr(queue.items()) == repr(model.sorted())
        assert list(queue) == [item for item, _ in model.sorted()]
        assert len(queue) == len(model.entries)
        # Finding each item walks the chains of items that share a hash.
        for item, (priority, _) in model.entries.items():
            assert repr(queue[item]) == repr(priority)
    rebuilt = PriorityQueue(model.in_push_order(), reverse=reverse, ties=ties)
    assert rebuilt == queue
    assert rebuild(queue) == queue
    assert pickle.loads(pickle.dumps(queue)) == queue
    assert repr(PriorityQueue(queue)) == repr(queue)
    merged = PriorityQueue(reverse=reverse, ties=ties)
    merged.push_many(queue)
    assert repr(merged) == repr(queue)
    if model.entries:
        rebuilt.pop()
        assert rebuilt != queue
