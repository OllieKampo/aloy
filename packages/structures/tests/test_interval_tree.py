"""IntervalTree through the binding: behaviour, errors, protocols, threads."""

import copy
import gc
import math
import numbers
import pickle
import threading
import weakref
from collections.abc import Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.structures import IntervalTree

# The design's examples.


def test_the_bookings_example_behaves_as_designed() -> None:
    bookings = IntervalTree()
    bookings.add(540, 630, "planning")
    bookings.add(780, 840, "review")
    assert bookings.overlapping(600, 660) == [(540, 630, "planning")]
    assert not bookings.overlaps(630, 780)
    assert not bookings.add_if_free(600, 700, "interview")
    assert len(bookings) == 2
    assert bookings.gaps(480, 1080) == [(480, 540), (630, 780), (840, 1080)]
    assert bookings.overlaps_many([(600, 660), (630, 780)]) == [True, False]


def test_the_bands_example_behaves_as_designed() -> None:
    bands = IntervalTree()
    bands.add_many(
        [(0, 12_570, "0%"), (12_570, 50_270, "20%"), (50_270, 125_140, "40%")]
    )
    bands.add(125_140, math.inf, "45%")
    assert bands.at(31_000) == [(12_570, 50_270, "20%")]
    assert bands.at_many([9_000, 200_000]) == [
        [(0, 12_570, "0%")],
        [(125_140, math.inf, "45%")],
    ]
    assert bands.at(12_570) == [(12_570, 50_270, "20%")]


def test_the_notes_example_behaves_as_designed() -> None:
    notes = IntervalTree()
    notes.add(0, 14, "heading")
    notes.add(5, 9, "misspelling")
    notes.add(5, 9, "link")
    assert notes.at(7) == [(0, 14, "heading"), (5, 9, "misspelling"), (5, 9, "link")]
    notes.remove(5, 9, "misspelling")
    assert notes.overlapping_many([(0, 5), (9, 20)]) == [
        [(0, 14, "heading")],
        [(0, 14, "heading")],
    ]
    assert repr(notes) == "IntervalTree([(0, 14, 'heading'), (5, 9, 'link')])"


# Behaviour.


def test_ranges_are_half_open() -> None:
    tree = IntervalTree([(540, 630, "planning")])
    assert tree.overlaps(629, 630)
    assert not tree.overlaps(630, 700)
    assert not tree.overlaps(480, 540)
    assert tree.at(540) == [(540, 630, "planning")]
    assert tree.at(630) == []
    assert tree.add_if_free(630, 700, "after")
    assert tree.add_if_free(480, 540, "before")


def test_results_are_ordered_by_start_then_end_then_insertion() -> None:
    tree = IntervalTree()
    tree.add_many([(5, 9, "b"), (0, 20, "a"), (5, 7, "c"), (5, 9, "d"), (6, 8, "e")])
    expected = [(0, 20, "a"), (5, 7, "c"), (5, 9, "b"), (5, 9, "d"), (6, 8, "e")]
    assert list(tree) == expected
    assert tree.overlapping(6, 7) == expected
    assert tree.at(6) == expected


def test_overlapping_finds_every_way_of_overlapping() -> None:
    tree = IntervalTree(
        [
            (0, 10, "covers"),
            (2, 4, "inside"),
            (8, 12, "crosses the end"),
            (-5, 3, "crosses the start"),
            (10, 11, "after"),
            (-9, 0, "before"),
        ]
    )
    found = [value for _, _, value in tree.overlapping(2, 10)]
    assert found == ["crosses the start", "covers", "inside", "crosses the end"]


def test_add_if_free_adds_only_when_nothing_overlaps() -> None:
    rooms = IntervalTree()
    assert rooms.add_if_free(540, 630, "planning")
    assert not rooms.add_if_free(600, 700, "interview")
    assert not rooms.add_if_free(500, 1000, "workshop")
    assert rooms.add_if_free(630, 700, "interview")
    assert list(rooms) == [(540, 630, "planning"), (630, 700, "interview")]


def test_gaps_are_the_free_ranges_inside_a_window() -> None:
    tree = IntervalTree()
    assert tree.gaps(0, 10) == [(0, 10)]
    tree.add_many([(2, 4, "a"), (3, 5, "b"), (5, 6, "c"), (8, 12, "d"), (-3, 1, "e")])
    assert tree.gaps(0, 10) == [(1, 2), (6, 8)]
    assert tree.gaps(2, 6) == []
    assert tree.gaps(6, 8) == [(6, 8)]
    assert tree.gaps(-math.inf, math.inf) == [
        (-math.inf, -3),
        (1, 2),
        (6, 8),
        (12, math.inf),
    ]


def test_coordinates_come_back_as_the_kind_they_went_in_as() -> None:
    tree = IntervalTree([(1, 2.5, "mixed")])
    ((start, end, _),) = tree.at(2)
    assert (type(start), type(end)) == (int, float)
    gaps = tree.gaps(0.0, 3)
    assert gaps == [(0, 1), (2.5, 3)]
    assert [(type(a), type(b)) for a, b in gaps] == [(float, int), (float, int)]


def test_ints_and_floats_compare_exactly() -> None:
    big = 2**53
    tree = IntervalTree([(big, big + 2, "ints"), (0.5, math.inf, "open")])
    # big + 1 is not a float, so a tree of floats would have lost it.
    assert [value for *_, value in tree.at(big + 1)] == ["open", "ints"]
    assert tree.at(float(big + 2)) == [(0.5, math.inf, "open")]
    assert tree.overlapping(big + 1, big + 2) == [
        (0.5, math.inf, "open"),
        (big, big + 2, "ints"),
    ]
    tree.remove(float(big), float(big + 2), "ints")
    assert list(tree) == [(0.5, math.inf, "open")]


class IndexLike:
    """Stands in for numpy.int64: an object with __index__."""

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
    tree = IntervalTree(
        [(False, IndexLike(3), "a"), (FloatSubclass(0.5), RealLike(2.5), "b")]
    )
    assert list(tree) == [(0, 3, "a"), (0.5, 2.5, "b")]
    kinds = [(type(start), type(end)) for start, end, _ in tree]
    assert kinds == [(int, int), (float, float)]
    assert tree.at(True) == list(tree)


def test_numpy_numbers_when_numpy_is_installed() -> None:
    np = pytest.importorskip("numpy")
    tree = IntervalTree([(np.int64(1), np.float32(2.5), "a")])
    assert list(tree) == [(1, 2.5, "a")]
    assert tree.at_many(np.array([0, 2])) == [[], [(1, 2.5, "a")]]


def test_values_need_not_be_hashable() -> None:
    tree = IntervalTree()
    tree.add(0, 1, ["a"])
    tree.add(0, 1, {"b": 1})
    assert (0, 1, ["a"]) in tree
    tree.remove(0, 1, {"b": 1})
    assert list(tree) == [(0, 1, ["a"])]


def test_remove_takes_the_earliest_equal_entry() -> None:
    first, second = [1], [1]
    tree = IntervalTree([(5, 9, first), (5, 9, "other"), (5, 9, second)])
    tree.remove(5.0, 9.0, [1])
    left = [value for *_, value in tree]
    assert left == ["other", [1]]
    assert left[1] is second


def test_add_many_takes_lists_as_entries_and_another_tree() -> None:
    tree = IntervalTree()
    tree.add_many([[0, 1, "json"], (1, 2, "tuple")])
    tree.add_many(entry for entry in [(2, 3, "generator")])
    tree.add_many(IntervalTree([(0, 1, "copied")]))
    assert list(tree) == [
        (0, 1, "json"),
        (0, 1, "copied"),
        (1, 2, "tuple"),
        (2, 3, "generator"),
    ]


def test_add_many_of_itself_doubles_every_entry() -> None:
    tree = IntervalTree([(0, 1, "a"), (2, 3, "b")])
    tree.add_many(tree)
    assert list(tree) == [(0, 1, "a"), (0, 1, "a"), (2, 3, "b"), (2, 3, "b")]


def test_remove_many_removes_each_entry_once() -> None:
    tree = IntervalTree([(0, 1, "a"), (0, 1, "a"), (0, 1, "b"), (2, 3, "c")])
    tree.remove_many([(0, 1, "a"), [0.0, 1.0, "a"], (2, 3, "c")])
    assert list(tree) == [(0, 1, "b")]
    tree.remove_many(IntervalTree([(0, 1, "b")]))
    assert len(tree) == 0


def test_bulk_queries_answer_each_range_or_point() -> None:
    tree = IntervalTree([(0, 10, "a"), (5, 15, "b")])
    assert tree.overlapping_many([(0, 5), [10, 20], (20, 30)]) == [
        [(0, 10, "a")],
        [(5, 15, "b")],
        [],
    ]
    assert tree.at_many([0, 7.5, 15]) == [
        [(0, 10, "a")],
        [(0, 10, "a"), (5, 15, "b")],
        [],
    ]
    assert tree.overlaps_many([(0, 5), (15, 20)]) == [True, False]
    assert tree.overlapping_many([]) == tree.at_many([]) == tree.overlaps_many([]) == []


def test_bulk_writes_are_all_or_nothing() -> None:
    tree = IntervalTree([(0, 1, "a")])
    with pytest.raises(ValueError, match="is reversed"):
        tree.add_many([(1, 2, "b"), (3, 2, "c")])
    with pytest.raises(TypeError):
        tree.add_many([(1, 2, "b"), "cd"])
    with pytest.raises(ValueError, match="found no entry for element 1"):
        tree.remove_many([(0, 1, "a"), (0, 1, "a")])
    with pytest.raises(ValueError, match="is empty"):
        tree.remove_many([(0, 1, "a"), (2, 2, "b")])
    assert list(tree) == [(0, 1, "a")]


def test_clear_removes_every_entry() -> None:
    tree = IntervalTree([(0, 1, "a"), (2, 3, "b")])
    tree.clear()
    assert len(tree) == 0
    assert list(tree) == []
    tree.add(0, 1, "c")
    assert list(tree) == [(0, 1, "c")]


def test_in_asks_for_an_equal_entry_and_refuses_nothing() -> None:
    tree = IntervalTree([(5, 9, "link")])
    assert (5, 9, "link") in tree
    assert [5.0, 9, "link"] in tree
    assert (5, 9, "other") not in tree
    for missing in [
        "link",
        (5, 9),
        (5, 9, "link", 1),
        (9, 5, "link"),
        (5, 5, "link"),
        (math.nan, 9, "link"),
        (2**64, 9, "link"),
        ("5", 9, "link"),
        None,
    ]:
        assert missing not in tree


# Errors, with the text a caller sees.


@pytest.mark.parametrize(
    "coordinate", ["9:00", None, Decimal("1.5"), Fraction(1, 2), [1]]
)
def test_other_types_are_refused_as_coordinates_with_a_fix(coordinate: object) -> None:
    tree = IntervalTree()
    with pytest.raises(
        TypeError, match=r"a coordinate must be an int or a float.*\.timestamp\(\)"
    ):
        tree.add(coordinate, 10, "a")
    with pytest.raises(TypeError, match="a coordinate must be an int or a float"):
        tree.at(coordinate)


def test_nan_is_refused_and_infinity_is_allowed() -> None:
    tree = IntervalTree()
    with pytest.raises(
        ValueError,
        match=r"a coordinate cannot be nan.*use math.inf or -math.inf for a range "
        "with no end",
    ):
        tree.add(0, math.nan, "a")
    with pytest.raises(ValueError, match="cannot be nan"):
        tree.at(math.nan)
    tree.add(-math.inf, math.inf, "everything")
    assert tree.at(0) == [(-math.inf, math.inf, "everything")]


@pytest.mark.parametrize("coordinate", [2**63, -(2**63) - 1, IndexLike(2**70)])
def test_ints_beyond_64_bits_are_refused(coordinate: object) -> None:
    with pytest.raises(
        OverflowError, match=r"coordinate .* is outside the 64-bit range.*use a float"
    ):
        IntervalTree().add(coordinate, math.inf, "a")


def test_an_empty_range_is_refused_with_a_fix() -> None:
    tree = IntervalTree()
    empty = (
        r"range \(5, 5\) is empty, because a range covers its start up to but not "
        "including its end; give an end above the start"
    )
    # A single query may have meant one point; a write or a window cannot.
    for query in [lambda: tree.overlapping(5, 5), lambda: tree.overlaps(5, 5)]:
        with pytest.raises(
            ValueError, match=empty + r", or call at\(5\) to ask about one point$"
        ):
            query()
    for call in [
        lambda: tree.add(5, 5, "a"),
        lambda: tree.add_if_free(5, 5, "a"),
        lambda: tree.remove(5, 5, "a"),
        lambda: tree.gaps(5, 5),
    ]:
        with pytest.raises(ValueError, match=empty + "$"):
            call()
    for bulk, call in [
        ("add_many", lambda: tree.add_many([(5, 5, "a")])),
        ("overlapping_many", lambda: tree.overlapping_many([(0, 1), (5, 5)])),
    ]:
        index = 1 if bulk == "overlapping_many" else 0
        with pytest.raises(
            ValueError, match=f"^in element {index} of {bulk}, {empty}$"
        ):
            call()


def test_a_reversed_range_is_refused_with_a_fix() -> None:
    with pytest.raises(
        ValueError,
        match=r"range \(630, 540\) is reversed, but a range must start below its "
        r"end; swap them, as \(540, 630\)",
    ):
        IntervalTree().add(630, 540, "planning")
    with pytest.raises(ValueError, match="is reversed"):
        IntervalTree().overlaps_many([(1, 2), (4, 3)])


def test_bulk_calls_name_the_element_they_refuse() -> None:
    tree = IntervalTree()
    with pytest.raises(
        TypeError,
        match=r"^in element 2 of add_many, a coordinate must be an int or a float, "
        r"but got 'x' \(str\)",
    ):
        tree.add_many([(0, 1, "a"), (1, 2, "b"), (2, "x", "c")])
    with pytest.raises(
        OverflowError, match=r"^in element 0 of IntervalTree, coordinate"
    ):
        IntervalTree([(0, 2**70, "a")])
    with pytest.raises(
        ValueError, match=r"^in element 0 of remove_many, range \(5, 5\)"
    ):
        tree.remove_many([(5, 5, "a")])
    with pytest.raises(
        ValueError, match=r"^in element 1 of overlaps_many, range \(4, 3\) is reversed"
    ):
        tree.overlaps_many([(1, 2), (4, 3)])
    with pytest.raises(
        ValueError, match=r"^in element 1 of at_many, a coordinate cannot"
    ):
        tree.at_many([1, math.nan])
    with pytest.raises(
        ValueError, match=r"^in element 0 of the pickled state, range \(1, 0\)"
    ):
        tree.__setstate__([(1, 0, "a")])
    assert len(tree) == 0


def test_removing_a_missing_entry_raises_value_error_with_a_fix() -> None:
    tree = IntervalTree([(5, 9, "link")])
    with pytest.raises(
        ValueError,
        match=r"remove found no entry on \(5, 9\) with value 'note' \(str\), and "
        r"removes only an entry that is there; check `\(start, end, value\) in tree` "
        r"first, or see what is on the range with tree.overlapping\(start, end\)",
    ):
        tree.remove(5, 9, "note")
    with pytest.raises(ValueError, match=r"no entry on \(5, 10\)"):
        tree.remove(5, 10, "link")
    assert len(tree) == 1


def test_remove_many_names_the_element_it_could_not_find() -> None:
    tree = IntervalTree([(0, 1, "a")])
    with pytest.raises(
        ValueError,
        match=r"found no entry for element 1, \(0, 1, 'a'\) \(tuple\), so it removed "
        "nothing; each element must match an entry still in the tree, and an entry "
        "listed twice must be there twice",
    ):
        tree.remove_many([(0, 1, "a"), (0, 1, "a")])
    with pytest.raises(ValueError, match=r"element 0, \(2, 3, 'b'\) \(tuple\)"):
        tree.remove_many(IntervalTree([(2, 3, "b")]))
    assert len(tree) == 1


def test_bad_arguments_are_refused_with_a_fix() -> None:
    tree = IntervalTree()
    with pytest.raises(
        TypeError,
        match=r"add_many takes an iterable of \(start, end, value\) entries, or "
        r"another IntervalTree, but got 5 \(int\); pass a list of entries",
    ):
        tree.add_many(5)
    with pytest.raises(TypeError, match="IntervalTree takes an iterable"):
        IntervalTree(5)
    with pytest.raises(
        TypeError,
        match=r"add_many takes \(start, end, value\) entries, but element 1 is "
        r"\(1, 2\) \(tuple\); make each entry a tuple, or a list of three",
    ):
        tree.add_many([(0, 1, "a"), (1, 2)])
    with pytest.raises(
        TypeError,
        match=r"overlapping_many takes an iterable of \(start, end\) ranges, but got "
        r"5 \(int\)",
    ):
        tree.overlapping_many(5)
    with pytest.raises(
        TypeError,
        match=r"overlaps_many takes \(start, end\) ranges, but element 0 is "
        r"\(1, 2, 3\) \(tuple\); make each range a tuple, or a list of two",
    ):
        tree.overlaps_many([(1, 2, 3)])
    with pytest.raises(
        TypeError,
        match=r"at_many takes an iterable of points, but got 5 \(int\); for one "
        r"point, call at\(5\)",
    ):
        tree.at_many(5)
    with pytest.raises(
        TypeError,
        match=r"at_many takes an iterable of points, but got None \(NoneType\); pass "
        r"a list of points, such as \[600, 660\]$",
    ):
        tree.at_many(None)
    with pytest.raises(TypeError, match="a coordinate must be an int or a float"):
        tree.at_many(["a"])
    with pytest.raises(
        TypeError,
        match=r"at_many takes points, but element 0 is \(1, 2\) \(tuple\); a point "
        "is one number, and overlapping_many asks about ranges",
    ):
        tree.at_many([(1, 2)])
    with pytest.raises(TypeError, match="pickled state is an iterable"):
        tree.__setstate__(5)
    assert len(tree) == 0


def test_one_entry_or_range_passed_alone_is_shown_how_to_pass_it() -> None:
    tree = IntervalTree()
    with pytest.raises(
        TypeError,
        match=r"element 0 is 540 \(int\); for one entry, call "
        r"add\(540, 630, 'planning'\)",
    ):
        tree.add_many((540, 630, "planning"))
    with pytest.raises(
        TypeError, match=r"for one entry, call remove\(540, 630, 'planning'\)"
    ):
        tree.remove_many([540, 630, "planning"])
    with pytest.raises(
        TypeError,
        match=r"for one entry, wrap it in a list, as "
        r"IntervalTree\(\[\(540, 630, 'planning'\)\]\)",
    ):
        IntervalTree((540, 630, "planning"))
    with pytest.raises(TypeError, match=r"for one range, call overlapping\(600, 660\)"):
        tree.overlapping_many((600, 660))
    with pytest.raises(TypeError, match=r"for one range, call overlaps\(600, 660\)"):
        tree.overlaps_many([600, 660])


def test_the_one_entry_hint_needs_a_coordinate_first() -> None:
    with pytest.raises(
        TypeError,
        match=r"element 0 is 'x' \(str\); make each entry a tuple, or a list of three",
    ):
        IntervalTree().add_many(("x", 1, 2))
    with pytest.raises(TypeError, match=r"element 2 is \(2, 3\) \(tuple\); make each"):
        IntervalTree().add_many(((0, 1, "a"), (1, 2, "b"), (2, 3)))


class Noisy:
    """A value whose comparisons can call back, to test what runs under the
    lock."""

    __hash__ = None  # type: ignore[assignment]

    def __init__(self, name: str, on_eq=None) -> None:
        self.name = name
        self.on_eq = on_eq

    def __eq__(self, other: object) -> bool:
        if self.on_eq is not None:
            self.on_eq()
        return isinstance(other, Noisy) and other.name == self.name

    def __repr__(self) -> str:
        return f"Noisy({self.name!r})"


def test_a_value_whose_eq_uses_the_tree_gets_runtime_error() -> None:
    tree = IntervalTree()
    tree.add(0, 1, Noisy("a", on_eq=lambda: len(tree)))
    with pytest.raises(
        RuntimeError, match=r"from inside one of its own calls.*a value's __eq__"
    ):
        tree.remove(0, 1, Noisy("b"))
    with pytest.raises(RuntimeError, match="from inside one of its own calls"):
        _ = (0, 1, Noisy("b")) in tree
    assert len(tree) == 1


def test_a_failing_eq_leaves_remove_many_with_no_effect() -> None:
    def fail() -> None:
        raise ArithmeticError("boom")

    tree = IntervalTree([(0, 1, "a"), (2, 3, Noisy("x", on_eq=fail))])
    with pytest.raises(ArithmeticError, match="boom"):
        tree.remove_many([(0, 1, "a"), (2, 3, Noisy("y"))])
    assert len(tree) == 2


def test_a_removed_value_may_use_the_tree_as_it_goes() -> None:
    tree = IntervalTree()
    seen: list[int] = []

    class Noted:
        __hash__ = None  # type: ignore[assignment]

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Noted)

        def __del__(self) -> None:
            seen.append(len(tree))

    tree.add(0, 1, Noted())
    tree.add(2, 3, Noted())
    probe = Noted()
    # Each tree drops what it removed after unlocking, so these do not wait
    # forever for the lock the call holds.
    tree.remove(0, 1, probe)
    tree.clear()
    del probe
    gc.collect()
    assert seen == [1, 0, 0]


def test_remove_many_releases_values_in_the_order_given() -> None:
    released: list[str] = []

    class Named:
        __hash__ = None  # type: ignore[assignment]

        def __init__(self, name: str, stored: bool) -> None:
            self.name, self.stored = name, stored

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Named) and other.name == self.name

        def __del__(self) -> None:
            if self.stored:
                released.append(self.name)

    names = [f"v{n}" for n in range(30)]
    tree = IntervalTree([(n, n + 1, Named(name, True)) for n, name in enumerate(names)])
    # A different order from the tree's, which a set's order would not keep.
    wanted = names[::7] + names[3::7] + names[1::7]
    tree.remove_many(
        [(names.index(n), names.index(n) + 1, Named(n, False)) for n in wanted]
    )
    assert released == wanted


# Protocols.


def test_it_is_a_collection_but_not_a_sequence_mapping_or_set() -> None:
    tree = IntervalTree([(0, 1, "a")])
    assert isinstance(tree, Collection)
    assert not isinstance(tree, (Sequence, Mapping, AbstractSet))
    assert bool(tree)
    assert not IntervalTree()


def test_equality_needs_equal_entries_in_the_same_order() -> None:
    assert IntervalTree() == IntervalTree()
    assert IntervalTree([(0, 1, "a"), (2, 3, "b")]) == IntervalTree(
        [(2, 3, "b"), (0, 1, "a")]
    )
    assert IntervalTree([(0, 1, "a")]) == IntervalTree([(0.0, 1.0, "a")])
    assert IntervalTree([(0, 1, ["a"])]) == IntervalTree([(0, 1, ["a"])])
    assert IntervalTree([(0, 1, "a")]) != IntervalTree([(0, 1, "b")])
    assert IntervalTree([(0, 1, "a")]) != IntervalTree([(0, 2, "a")])
    assert IntervalTree([(0, 1, "a")]) != IntervalTree([(0, 1, "a"), (0, 1, "a")])
    # One range's values in another order would be listed differently.
    assert IntervalTree([(0, 1, "a"), (0, 1, "b")]) != IntervalTree(
        [(0, 1, "b"), (0, 1, "a")]
    )
    assert IntervalTree([(0, 1, "a")]) != [(0, 1, "a")]
    with pytest.raises(TypeError, match="unhashable"):
        hash(IntervalTree())


def test_the_repr_rebuilds_the_tree() -> None:
    tree = IntervalTree(
        [(0, 1.5, None), (-math.inf, 0, (1, 2)), (2, math.inf, "x"), (0, 1.5, 4.5)]
    )
    assert repr(IntervalTree()) == "IntervalTree()"
    assert repr(tree) == (
        "IntervalTree([(float('-inf'), 0, (1, 2)), (0, 1.5, None), (0, 1.5, 4.5), "
        "(2, float('inf'), 'x')])"
    )
    assert eval(repr(tree), {"IntervalTree": IntervalTree}) == tree


def test_a_value_that_prints_its_tree_shows_it_as_an_ellipsis() -> None:
    tree = IntervalTree()

    class Node:
        def __repr__(self) -> str:
            return f"Node({tree!r})"

    tree.add(0, 1, Node())
    assert repr(tree) == "IntervalTree([(0, 1, Node(...))])"


class Calendar(IntervalTree):
    pass


def test_a_subclass_prints_its_own_name() -> None:
    assert repr(Calendar([(0, 1, "a")])) == "Calendar([(0, 1, 'a')])"


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_it_pickles_under_every_protocol(protocol: int) -> None:
    tree = IntervalTree([(0, 1, "a"), (0, 1, "b"), (1.5, math.inf, [1, 2])])
    restored = pickle.loads(pickle.dumps(tree, protocol))
    assert restored == tree
    assert list(restored) == list(tree)


def test_a_pickle_names_the_public_class_not_the_compiled_one() -> None:
    data = pickle.dumps(IntervalTree([(0, 1, "a")]), protocol=2)
    assert b"aloy.structures" in data
    assert b"_core" not in data
    assert IntervalTree.__module__ == "aloy.structures"


def test_copies_keep_the_order_of_equal_ranges() -> None:
    tree = IntervalTree([(0, 1, "b"), (0, 1, "a"), (2, 3, "c")])
    for duplicate in (
        copy.copy(tree),
        copy.deepcopy(tree),
        pickle.loads(pickle.dumps(tree)),
        IntervalTree(tree),
    ):
        assert duplicate == tree
        assert [value for *_, value in duplicate] == ["b", "a", "c"]


def test_a_copy_is_independent() -> None:
    tree = IntervalTree([(0, 1, "a")])
    duplicate = IntervalTree(tree)
    duplicate.add(2, 3, "b")
    duplicate.remove(0, 1, "a")
    assert list(tree) == [(0, 1, "a")]


class Booking:
    def __init__(self) -> None:
        self.tree: IntervalTree | None = None


def test_copy_shares_the_values_and_deepcopy_copies_them() -> None:
    booking = Booking()
    tree = IntervalTree([(0, 1, booking)])
    assert next(iter(copy.copy(tree)))[2] is booking
    assert next(iter(IntervalTree(tree)))[2] is booking
    assert next(iter(copy.deepcopy(tree)))[2] is not booking


def test_deepcopy_keeps_a_values_link_to_its_tree() -> None:
    tree = IntervalTree()
    booking = Booking()
    booking.tree = tree
    tree.add(0, 1, booking)
    duplicate = copy.deepcopy(tree)
    ((_, _, copied),) = duplicate
    assert copied.tree is duplicate


def test_a_subclass_copies_into_whichever_class_is_called() -> None:
    tree = Calendar([(0, 1, "a")])
    assert type(copy.copy(tree)) is Calendar
    assert type(pickle.loads(pickle.dumps(tree))) is Calendar
    assert type(IntervalTree(tree)) is IntervalTree


def test_a_cycle_through_a_tree_is_collected() -> None:
    tree = IntervalTree()
    booking = Booking()
    booking.tree = tree
    tree.add(0, 1, booking)
    alive = weakref.ref(booking)
    del tree, booking
    gc.collect()
    assert alive() is None


def test_it_can_be_parametrised_for_type_checkers() -> None:
    alias = IntervalTree[int, str]
    assert alias.__origin__ is IntervalTree
    assert alias.__args__ == (int, str)
    assert alias().__class__ is IntervalTree


# Threads: on free-threaded builds these run truly in parallel.


def run_threads(count: int, work) -> None:
    start = threading.Barrier(count)

    def run(index: int) -> None:
        start.wait()
        work(index)

    workers = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()


def test_threads_sharing_a_tree_lose_no_entry() -> None:
    tree = IntervalTree()
    threads, size = 8, 2_000

    def work(index: int) -> None:
        for n in range(size):
            tree.add(n, n + 1, (index, n))
            if n % 50 == 0:
                assert tree.overlaps(n, n + 1)
                tree.remove(n, n + 1, (index, n))
                tree.add(n, n + 1, (index, n))

    run_threads(threads, work)
    assert len(tree) == threads * size
    assert all(len(tree.at(n + 0.5)) == threads for n in range(0, size, 97))


def test_threads_racing_for_the_same_slots_book_each_once() -> None:
    rooms = IntervalTree()
    threads, slots = 8, 500
    won = [0] * threads

    def work(index: int) -> None:
        for slot in range(slots):
            won[index] += rooms.add_if_free(slot * 10, slot * 10 + 10, index)

    run_threads(threads, work)
    assert sum(won) == slots
    assert len(rooms) == slots
    assert rooms.gaps(0, slots * 10) == []


def test_threads_loading_and_asking_in_large_batches_lose_nothing() -> None:
    # Batches this large do their Rust work with the interpreter released.
    tree = IntervalTree()
    threads, batch = 4, 12_000

    def work(index: int) -> None:
        tree.add_many((n, n + 1, (index, n)) for n in range(batch))
        found = tree.at_many(n + 0.5 for n in range(batch))
        assert all((n, n + 1, (index, n)) in entries for n, entries in enumerate(found))
        assert all(tree.overlaps_many((n, n + 1) for n in range(batch)))

    run_threads(threads, work)
    assert len(tree) == threads * batch


def test_a_copy_taken_while_another_thread_loads_holds_whole_batches() -> None:
    # Batches this large load with the interpreter released, so copies are
    # taken between and during loads on GIL builds too.
    tree = IntervalTree()
    batches, batch = 5, 10_000
    sizes: list[int] = []

    def load() -> None:
        for b in range(batches):
            tree.add_many((n, n + 1, b) for n in range(batch))

    loader = threading.Thread(target=load)
    loader.start()
    while loader.is_alive():
        sizes.append(len(IntervalTree(tree)))
    loader.join()
    assert all(size % batch == 0 for size in sizes)
    assert IntervalTree(tree) == tree


# Against a plain model.


class Model:
    """Entries in the order they were added, searched by scanning."""

    def __init__(self) -> None:
        self.entries: list[tuple] = []

    def sorted(self) -> list[tuple]:
        # A stable sort keeps equal ranges in the order they were added.
        return sorted(self.entries, key=lambda entry: (entry[0], entry[1]))

    def overlapping(self, start, end) -> list[tuple]:
        return [e for e in self.sorted() if e[0] < end and start < e[1]]

    def at(self, point) -> list[tuple]:
        return [e for e in self.sorted() if e[0] <= point < e[1]]

    def gaps(self, start, end) -> list[tuple]:
        free, edge = [], start
        for s, e, _ in self.overlapping(start, end):
            if s > edge:
                free.append((edge, s))
            edge = max(edge, e)
        if edge < end:
            free.append((edge, end))
        return free


def remove_from(entries: list[tuple], start, end, value) -> bool:
    for index, (s, e, v) in enumerate(entries):
        if s == start and e == end and v == value:
            del entries[index]
            return True
    return False


# Ints, floats equal to them, floats between them and infinities all mix,
# and so do 2**53, the float equal to it, and 2**53 + 1, which no float equals.
coordinates = st.one_of(
    st.integers(-2, 8),
    st.integers(-2, 8).map(float),
    st.integers(-2, 8).map(lambda i: i + 0.5),
    st.sampled_from([math.inf, -math.inf, 2**53, 2**53 + 1, float(2**53)]),
)
ranges = (
    st.tuples(coordinates, coordinates)
    .filter(lambda pair: pair[0] != pair[1])
    .map(lambda pair: tuple(sorted(pair)))
)
# A list among the values: they need not be hashable.
values = st.sampled_from(["a", "b", ["c"]])
operations = st.lists(
    st.one_of(
        st.tuples(st.just("add"), ranges, values),
        st.tuples(st.just("add_if_free"), ranges, values),
        st.tuples(st.just("add_many"), st.lists(st.tuples(ranges, values), max_size=4)),
        st.tuples(st.just("remove"), ranges, values),
        st.tuples(st.just("remove_held"), st.integers(0, 1_000)),
        st.tuples(st.just("remove_many"), st.lists(st.integers(0, 1_000), max_size=3)),
        st.tuples(st.just("overlapping"), ranges),
        st.tuples(st.just("overlapping_many"), st.lists(ranges, max_size=3)),
        st.tuples(st.just("at"), coordinates),
        st.tuples(st.just("at_many"), st.lists(coordinates, max_size=3)),
        st.tuples(st.just("overlaps"), ranges),
        st.tuples(st.just("overlaps_many"), st.lists(ranges, max_size=3)),
        st.tuples(st.just("gaps"), ranges),
        st.tuples(st.just("contains"), ranges, values),
        st.tuples(st.just("clear")),
    ),
    min_size=10,
    max_size=60,
)


@settings(derandomize=True, max_examples=300, deadline=None)
@given(steps=operations)
def test_matches_a_plain_model(steps) -> None:
    tree = IntervalTree()
    model = Model()
    for step in steps:
        kind = step[0]
        if kind == "add":
            (start, end), value = step[1], step[2]
            tree.add(start, end, value)
            model.entries.append((start, end, value))
        elif kind == "add_if_free":
            (start, end), value = step[1], step[2]
            free = not model.overlapping(start, end)
            assert tree.add_if_free(start, end, value) == free
            if free:
                model.entries.append((start, end, value))
        elif kind == "add_many":
            entries = [(start, end, value) for (start, end), value in step[1]]
            tree.add_many(entries)
            model.entries += entries
        elif kind == "remove":
            (start, end), value = step[1], step[2]
            if remove_from(model.entries, start, end, value):
                tree.remove(start, end, value)
            else:
                with pytest.raises(ValueError, match="found no entry"):
                    tree.remove(start, end, value)
        elif kind == "remove_held":
            if model.entries:
                start, end, value = model.entries[step[1] % len(model.entries)]
                remove_from(model.entries, start, end, value)
                tree.remove(start, end, value)
        elif kind == "remove_many":
            if model.entries:
                chosen = [model.entries[i % len(model.entries)] for i in step[1]]
                trial = list(model.entries)
                if all(remove_from(trial, *entry) for entry in chosen):
                    tree.remove_many(chosen)
                    model.entries = trial
                else:
                    with pytest.raises(ValueError, match="found no entry"):
                        tree.remove_many(chosen)
        elif kind == "overlapping":
            assert tree.overlapping(*step[1]) == model.overlapping(*step[1])
        elif kind == "overlapping_many":
            expected = [model.overlapping(*span) for span in step[1]]
            assert tree.overlapping_many(step[1]) == expected
        elif kind == "at":
            assert tree.at(step[1]) == model.at(step[1])
        elif kind == "at_many":
            assert tree.at_many(step[1]) == [model.at(point) for point in step[1]]
        elif kind == "overlaps":
            assert tree.overlaps(*step[1]) == bool(model.overlapping(*step[1]))
        elif kind == "overlaps_many":
            expected = [bool(model.overlapping(*span)) for span in step[1]]
            assert tree.overlaps_many(step[1]) == expected
        elif kind == "gaps":
            assert tree.gaps(*step[1]) == model.gaps(*step[1])
        elif kind == "clear":
            tree.clear()
            model.entries.clear()
        elif kind == "contains":
            (start, end), value = step[1], step[2]
            expected = any(e == (start, end, value) for e in model.entries)
            assert ((start, end, value) in tree) == expected
        assert len(tree) == len(model.entries)
        assert list(tree) == model.sorted()
    # Loading the entries in order rebuilds a tree equal to this one.
    assert IntervalTree(model.sorted()) == tree
