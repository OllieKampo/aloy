"""What a type checker sees of IntervalTree. Checked by mypy, never run.

`just types` runs mypy over this folder in strict mode. Each expected error
is marked with its code, and strict mode fails on a mark that no longer
matches an error, so the refusals are checked as well as the types.
"""

import math
from typing import Any, assert_type

from aloy.structures import IntervalTree


def both_types_are_inferred_from_the_entries() -> None:
    assert_type(IntervalTree([(0, 14, "heading")]), IntervalTree[int, str])
    assert_type(IntervalTree([(0, 1.5, b"x")]), IntervalTree[float, bytes])


def an_empty_tree_takes_its_types_from_an_annotation() -> None:
    bookings: IntervalTree[int, str] = IntervalTree()
    bookings.add(540, 630, "planning")
    assert_type(bookings.add_if_free(600, 700, "interview"), bool)
    assert_type(bookings.overlapping(600, 660), list[tuple[int, int, str]])
    assert_type(bookings.at(600), list[tuple[int, int, str]])
    assert_type(bookings.overlaps(600, 660), bool)
    assert_type(bookings.gaps(480, 1080), list[tuple[int, int]])


def the_bulk_forms_give_one_answer_each(bookings: IntervalTree[int, str]) -> None:
    assert_type(
        bookings.overlapping_many([(600, 660)]), list[list[tuple[int, int, str]]]
    )
    assert_type(bookings.at_many([600, 700]), list[list[tuple[int, int, str]]])
    assert_type(bookings.overlaps_many([(600, 660)]), list[bool])
    bookings.add_many([(0, 1, "a")])
    bookings.remove_many([(0, 1, "a")])


def an_entry_unpacks_with_its_types(bookings: IntervalTree[int, str]) -> None:
    for start, end, value in bookings:
        assert_type(start, int)
        assert_type(end, int)
        assert_type(value, str)


def a_float_tree_takes_ints_and_infinity() -> None:
    bands: IntervalTree[float, str] = IntervalTree([(0, 12_570, "0%")])
    bands.add(125_140, math.inf, "45%")
    assert_type(bands.gaps(0, math.inf), list[tuple[float, float]])


def a_query_takes_any_number(bookings: IntervalTree[int, str]) -> None:
    # A query's range is never handed back, so a float may ask an int tree.
    bookings.overlapping(600.5, 660)
    bookings.at(600.5)
    bookings.remove(540.0, 630, "planning")


def a_tree_is_a_source_of_entries(ints: IntervalTree[int, str]) -> None:
    assert_type(IntervalTree(ints), IntervalTree[int, str])
    floats: IntervalTree[float, str] = IntervalTree(ints)
    floats.add_many(ints)


def mismatches_are_refused(bookings: IntervalTree[int, str]) -> None:
    bookings.add(1.5, 2, "a")  # type: ignore[arg-type]
    bookings.add(1, 2, 3)  # type: ignore[arg-type]
    bookings.gaps(0.5, 2)  # type: ignore[arg-type]


def an_int_tree_is_not_a_float_tree(
    ints: IntervalTree[int, str],
) -> IntervalTree[float, str]:
    return ints  # type: ignore[return-value]


def coordinates_are_numbers(
    words: IntervalTree[str, str],  # type: ignore[type-var]
) -> None:
    pass


def there_is_no_one_parameter_form(
    tree: IntervalTree[int],  # type: ignore[type-arg]
) -> None:
    pass


def any_value_when_it_varies(tree: IntervalTree[float, Any]) -> None:
    tree.add(0, 1, "a")
    tree.add(1, 2.5, [1, 2])
