"""What a type checker sees of the atomics. Checked by mypy, never run."""

from typing import assert_type

from aloy.concurrency import AtomicInt, AtomicRef


def a_counter_answers_with_plain_types(count: AtomicInt) -> None:
    assert_type(AtomicInt(), AtomicInt)
    assert_type(count.value, int)
    assert_type(count.add(1), int)
    assert_type(count.set(0), int)
    assert_type(count.compare_and_set(0, 1), bool)
    assert_type(count.update(lambda value: max(value, 5)), int)


def a_reference_keeps_the_type_of_its_object(ref: AtomicRef[list[str]]) -> None:
    assert_type(AtomicRef("text"), AtomicRef[str])
    assert_type(ref.value, list[str])
    assert_type(ref.set([]), list[str])
    assert_type(ref.compare_and_set(ref.value, []), bool)
    assert_type(ref.update(lambda value: [*value, "more"]), list[str])


def using_a_counter_as_a_number_is_refused(count: AtomicInt) -> None:
    count.value += 1  # type: ignore[misc]
    count == 5  # type: ignore[comparison-overlap]  # noqa: B015
    count.add(1.5)  # type: ignore[arg-type]
    count += 1  # type: ignore[arg-type]


def mismatches_are_refused(ref: AtomicRef[str]) -> None:
    ref.value = "new"  # type: ignore[misc]
    ref.set(5)  # type: ignore[arg-type]
    ref.update(lambda value: None)  # type: ignore[arg-type,return-value]
