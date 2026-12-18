"""What a type checker sees of PriorityQueue. Checked by mypy, never run.

`just types` runs mypy over this folder in strict mode. Each expected error
is marked with its code, and strict mode fails on a mark that no longer
matches an error, so the refusals are checked as well as the types.
"""

from typing import Any, assert_type

from aloy.structures import PriorityQueue


def both_types_are_inferred_from_the_items() -> None:
    queue = PriorityQueue({"a": 1.5})
    assert_type(queue, PriorityQueue[str, float])
    assert_type(PriorityQueue([("a", 1)]), PriorityQueue[str, int])
    assert_type(PriorityQueue([("a", (1, 2.5))]), PriorityQueue[str, tuple[int, float]])


def a_popped_priority_needs_no_narrowing() -> None:
    frontier: PriorityQueue[str, float] = PriorityQueue({"a": 0})
    node, cost = frontier.pop()
    assert_type(node, str)
    assert_type(cost, float)
    frontier.push(node, cost + 2.5)
    assert_type(frontier.peek(), tuple[str, float])
    assert_type(frontier["a"], float)
    assert_type(frontier.remove("a"), float)
    assert_type(frontier.pop_many(2), list[tuple[str, float]])
    assert_type(frontier.pop_through(3), list[tuple[str, float]])
    assert_type(frontier.items(), list[tuple[str, float]])


def tuple_priorities_keep_their_shape() -> None:
    queue: PriorityQueue[int, tuple[float, int]] = PriorityQueue()
    queue.push(1, (1.5, 2))
    assert_type(queue.pop()[1], tuple[float, int])


def a_queue_is_a_source_of_pairs() -> None:
    queue: PriorityQueue[str, float] = PriorityQueue()
    assert_type(PriorityQueue(queue), PriorityQueue[str, float])
    assert_type(PriorityQueue(queue, reverse=True), PriorityQueue[str, float])
    queue.push_many(queue)
    queue.push_many({"b": 1})
    queue.push_many([("c", 2.5)])


def a_queue_of_pairs_is_copied_not_read_as_pairs() -> None:
    edges: PriorityQueue[tuple[str, int], float] = PriorityQueue()
    assert_type(PriorityQueue(edges), PriorityQueue[tuple[str, int], float])


def an_int_queue_is_a_source_of_float_pairs(
    ints: PriorityQueue[str, int], floats: PriorityQueue[str, float]
) -> None:
    floats.push_many(ints)
    grown: PriorityQueue[str, float] = PriorityQueue(ints)
    assert_type(grown, PriorityQueue[str, float])
    assert_type(PriorityQueue(ints), PriorityQueue[str, int])


def a_queue_source_must_fit(
    ints: PriorityQueue[str, int],
    floats: PriorityQueue[str, float],
    tuples: PriorityQueue[str, tuple[int, int]],
) -> None:
    ints.push_many(floats)  # type: ignore[arg-type]
    floats.push_many(tuples)  # type: ignore[arg-type]


def a_float_queue_is_not_a_source_of_int_pairs(
    floats: PriorityQueue[str, float],
) -> PriorityQueue[str, int]:
    return PriorityQueue(floats)  # type: ignore[arg-type]


def mismatches_are_refused(ints: PriorityQueue[str, int]) -> None:
    ints.push("a", 1.5)  # type: ignore[arg-type]
    ints.push(1, 1)  # type: ignore[arg-type]
    PriorityQueue(ties="random")  # type: ignore[call-overload]


def an_int_queue_is_not_a_float_queue(
    ints: PriorityQueue[str, int],
) -> PriorityQueue[str, float]:
    return ints  # type: ignore[return-value]


def priorities_are_numbers_or_tuples_of_them(
    words: PriorityQueue[str, str],  # type: ignore[type-var]
) -> None:
    pass


def there_is_no_one_parameter_form(
    queue: PriorityQueue[str],  # type: ignore[type-arg]
) -> None:
    pass


def any_priority_when_it_varies(queue: PriorityQueue[str, Any]) -> None:
    queue.push("a", (1, 2))
    queue.push("b", 1)
