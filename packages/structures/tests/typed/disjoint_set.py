"""What a type checker sees of DisjointSet. Checked by mypy, never run.

`just types` runs mypy over this folder in strict mode. Each expected error
is marked with its code, and strict mode fails on a mark that no longer
matches an error, so the refusals are checked as well as the types.
"""

from typing import assert_type

from aloy.structures import DisjointSet


def the_item_type_is_inferred_from_the_groups() -> None:
    assert_type(DisjointSet([("a", "b")]), DisjointSet[str])
    assert_type(DisjointSet([[1, 2], [3]]), DisjointSet[int])


def reads_give_back_the_item_type() -> None:
    ds: DisjointSet[str] = DisjointSet()
    assert_type(ds.merge("a", "b"), bool)
    assert_type(ds.connected("a", "b"), bool)
    assert_type(ds.find("a"), str)
    assert_type(ds.size("a"), int)
    assert_type(ds.group("a"), set[str])
    assert_type(ds.groups(), list[set[str]])
    assert_type(ds.group_count, int)
    assert_type(ds.merge_many([("a", "b")]), int)
    assert_type(ds.connected_many([("a", "b")]), list[bool])
    for item in ds:
        assert_type(item, str)


def a_set_is_a_source_of_groups() -> None:
    ds: DisjointSet[str] = DisjointSet()
    assert_type(DisjointSet(ds), DisjointSet[str])
    assert_type(DisjointSet(ds.groups()), DisjointSet[str])
    ds.add_many(["a", "b"])
    ds.merge_many(ds)


def mismatches_are_refused(ds: DisjointSet[str]) -> None:
    ds.add(1)  # type: ignore[arg-type]
    ds.merge("a", 1)  # type: ignore[arg-type]
    ds.merge_many([("a", 1)])  # type: ignore[list-item]


def items_must_be_hashable(
    ds: DisjointSet[list[int]],  # type: ignore[type-var]
) -> None:
    pass
