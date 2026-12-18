"""DisjointSet through the binding: behaviour, errors, protocols, threads."""

import copy
import gc
import pickle
import threading
import weakref
from collections.abc import Collection, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.structures import DisjointSet

# The design's examples.


def minimum_spanning_tree(edges):
    groups = DisjointSet()
    tree = []
    for weight, u, v in sorted(edges):
        if groups.merge(u, v):
            tree.append((u, v, weight))
    return tree


def test_the_spanning_tree_example_keeps_the_lightest_edges() -> None:
    edges = [(4, "a", "b"), (1, "b", "c"), (3, "a", "c"), (2, "c", "d"), (5, "b", "d")]
    assert minimum_spanning_tree(edges) == [("b", "c", 1), ("c", "d", 2), ("a", "c", 3)]


def test_the_network_example_behaves_as_designed() -> None:
    network = DisjointSet()
    assert network.merge_many([("a", "b"), ("b", "c"), ("d", "e")]) == 3
    assert network.connected("a", "c")
    assert not network.connected("a", "d")
    assert network.merge("c", "d")
    assert network.size("a") == 5
    assert network.group("a") == {"a", "b", "c", "d", "e"}
    assert network.group_count == 1


@dataclass(frozen=True)
class Record:
    id: int
    email: str
    phone: str


def test_the_record_linkage_example_finds_one_group_per_person() -> None:
    records = [
        Record(1, "ann@example.com", "111"),
        Record(2, "bob@example.com", "222"),
        Record(3, "ann@work.example", "111"),
        Record(4, "ann@work.example", "333"),
        Record(5, "eve@example.com", "555"),
    ]
    people = DisjointSet()
    first_seen: dict[str, int] = {}
    for record in records:
        people.add(record.id)
        for key in (record.email, record.phone):
            if key in first_seen:
                people.merge(record.id, first_seen[key])
            else:
                first_seen[key] = record.id
    assert people.groups() == [{1, 3, 4}, {2}, {5}]


def test_the_links_example_behaves_as_designed() -> None:
    links = DisjointSet([("a", "b"), ("c", "d")])
    links.add_many(["e", "f"])
    assert links.connected_many([("a", "b"), ("a", "c")]) == [True, False]
    assert repr(links) == "DisjointSet([['a', 'b'], ['c', 'd'], ['e'], ['f']])"


# Behaviour.


def test_merge_adds_new_items_and_says_whether_groups_joined() -> None:
    ds = DisjointSet()
    assert ds.merge("a", "b")
    assert not ds.merge("b", "a")
    assert not ds.merge("c", "c")
    assert list(ds) == ["a", "b", "c"]
    assert ds.group_count == 2


def test_add_makes_a_group_of_one_and_ignores_an_item_already_there() -> None:
    ds = DisjointSet([["a", "b"]])
    ds.add("c")
    ds.add("a")
    ds.add_many(["d", "c", "e", "d"])
    assert ds.groups() == [{"a", "b"}, {"c"}, {"d"}, {"e"}]
    assert len(ds) == 5


def test_equal_items_share_one_entry_as_set_members_do() -> None:
    ds = DisjointSet()
    ds.add(1)
    ds.add(1.0)
    ds.add(True)
    assert len(ds) == 1
    assert ds.connected(1.0, True)


@pytest.mark.parametrize(
    "first, then",
    [(1, 1.0), (1.0, 1), (True, 1), (1, True), (2**70, 2.0**70), (-5, -5.0)],
)
def test_ints_find_equal_floats_and_bools_whichever_came_first(
    first: object, then: object
) -> None:
    ds = DisjointSet()
    ds.add(first)
    ds.merge(then, "x")
    assert len(ds) == 2
    assert ds.find(then) == ds.find(first)
    assert next(iter(ds)) is first


def test_ints_that_share_a_hash_stay_apart() -> None:
    # hash(-1) == hash(-2) in CPython, and 2**61 - 1 hashes as 0 does.
    ds = DisjointSet()
    ds.add_many([-1, -2, 0, 2**61 - 1, 2**64, 2**64 + 2**61 - 1])
    assert len(ds) == 6
    assert ds.merge(-1, 0)
    assert not ds.connected(-2, 0)
    assert ds.connected(int("-1"), int("0"))
    assert -2 in ds
    assert 2**64 + 2**61 - 1 in ds


def test_reads_do_not_add() -> None:
    ds = DisjointSet([["a"]])
    for read in (ds.find, ds.size, ds.group):
        with pytest.raises(KeyError):
            read("z")
    with pytest.raises(KeyError):
        ds.connected("a", "z")
    with pytest.raises(KeyError):
        ds.connected_many([("a", "a"), ("z", "a")])
    assert "z" not in ds
    assert len(ds) == 1


def test_find_gives_a_member_that_all_members_share() -> None:
    ds = DisjointSet([["a", "b", "c"], ["d"]])
    assert ds.find("a") in {"a", "b", "c"}
    assert ds.find("a") == ds.find("b") == ds.find("c")
    assert ds.find("d") == "d"


def test_the_larger_group_represents_a_merge_and_else_the_first() -> None:
    ds = DisjointSet()
    ds.merge("b", "a")
    assert ds.find("a") == "b"
    ds.merge("c", "a")
    assert ds.find("c") == "b"
    ds.merge_many([("x", "y"), ("y", "z"), ("z", "w")])
    ds.merge("a", "x")
    assert ds.find("a") == "x"


def test_size_group_and_counts() -> None:
    ds = DisjointSet([["a", "b", "c"], ["d"]])
    assert (ds.size("b"), ds.size("d")) == (3, 1)
    assert ds.group("b") == {"a", "b", "c"}
    assert (ds.group_count, len(ds)) == (2, 4)


def test_a_group_is_a_new_set_each_time() -> None:
    ds = DisjointSet([["a", "b"]])
    group = ds.group("a")
    group.add("z")
    assert ds.group("a") == {"a", "b"}
    assert "z" not in ds


def test_groups_come_in_the_order_of_their_earliest_items() -> None:
    ds = DisjointSet()
    ds.add_many(["a", "b", "c", "d"])
    ds.merge("d", "b")
    ds.merge("c", "a")
    assert ds.groups() == [{"a", "c"}, {"b", "d"}]
    assert repr(ds) == "DisjointSet([['a', 'c'], ['b', 'd']])"


def test_iteration_gives_the_items_in_the_order_added_from_a_snapshot() -> None:
    ds = DisjointSet()
    ds.merge("c", "a")
    ds.add("b")
    seen = []
    for item in ds:
        seen.append(item)
        ds.add(item + "!")
    assert seen == ["c", "a", "b"]
    assert list(ds) == ["c", "a", "b", "c!", "a!", "b!"]


def test_the_constructor_joins_overlapping_groups() -> None:
    ds = DisjointSet([["a", "b"], ["c"], ["b", "d"], []])
    assert ds.groups() == [{"a", "b", "d"}, {"c"}]


def test_the_constructor_takes_any_iterables_and_pairs_as_groups() -> None:
    ds = DisjointSet(iter([("a", "b"), {"c"}, frozenset({"d"}), (x for x in "ef")]))
    assert ds.groups() == [{"a", "b"}, {"c"}, {"d"}, {"e", "f"}]


def test_groups_rebuild_a_set() -> None:
    ds = DisjointSet([["a", "b", "c"], ["d", "e"], ["f"]])
    assert DisjointSet(ds.groups()) == ds


def test_merge_many_counts_the_joins_and_takes_lists_as_pairs() -> None:
    ds = DisjointSet()
    assert ds.merge_many([["a", "b"], ("b", "a"), ("c", "c"), ("c", "a")]) == 2
    assert ds.groups() == [{"a", "b", "c"}]
    assert ds.merge_many([]) == 0


def test_merge_many_merges_another_sets_groups_in() -> None:
    ds = DisjointSet([["a", "b"], ["c"], ["d"]])
    other = DisjointSet([["c", "d"], ["e"], ["a", "x"]])
    assert ds.merge_many(other) == 2
    assert ds.groups() == [{"a", "b", "x"}, {"c", "d"}, {"e"}]
    assert ds.merge_many(ds) == 0


def test_connected_many_answers_each_pair() -> None:
    ds = DisjointSet([["a", "b"], ["c"]])
    assert ds.connected_many([("a", "b"), ["b", "c"], ("c", "c")]) == [
        True,
        False,
        True,
    ]
    assert ds.connected_many([]) == []


# Errors.


def test_an_unknown_item_raises_key_error_with_a_fix() -> None:
    ds = DisjointSet()
    with pytest.raises(
        KeyError,
        match=r"'depot' \(str\) is not in the DisjointSet.*"
        r"add it with add or merge first, or check `item in ds`",
    ):
        ds.find("depot")


def test_unhashable_items_are_refused_with_a_fix() -> None:
    ds = DisjointSet()
    fix = r"\[1\] \(list\) is not; use a hashable form of it, such as a tuple"
    for call in (
        lambda: ds.add([1]),
        lambda: ds.merge("a", [1]),
        lambda: ds.connected([1], "a"),
        lambda: ds.find([1]),
        lambda: [1] in ds,
        lambda: DisjointSet([["a", [1]]]),
    ):
        with pytest.raises(TypeError, match=fix):
            call()
    assert len(ds) == 0


def test_a_string_is_refused_as_a_group() -> None:
    for group, shown in (("alice", r"'alice' \(str\)"), (b"ab", r"b'ab' \(bytes\)")):
        with pytest.raises(
            TypeError,
            match=rf"group 1 is {shown}, but a string or bytes is not taken as a "
            r"group, because its characters would become the items; wrap it in a list",
        ):
            DisjointSet([["x"], group])


def test_a_group_that_is_not_iterable_is_refused() -> None:
    with pytest.raises(
        TypeError,
        match=r"group 0 is 5 \(int\), but each group must be an iterable of items; "
        r"wrap a single item in a list, as \[5\], or add items on their own with "
        r"add_many",
    ):
        DisjointSet([5])


def test_bad_arguments_are_refused_with_a_fix() -> None:
    ds = DisjointSet()
    with pytest.raises(
        TypeError, match=r"groups must be an iterable of groups.*got 5 \(int\)"
    ):
        DisjointSet(5)
    with pytest.raises(
        TypeError,
        match=r"add_many takes an iterable of hashable items, but got 5 \(int\); "
        r"for one item, call add\(5\)",
    ):
        ds.add_many(5)
    with pytest.raises(
        TypeError,
        match=r"merge_many takes an iterable of \(a, b\) pairs, or another "
        r"DisjointSet, but got 5 \(int\); for one pair, call merge\(a, b\)",
    ):
        ds.merge_many(5)
    # connected_many asks about pairs, so another set is no use to it.
    with pytest.raises(
        TypeError,
        match=r"connected_many takes an iterable of \(a, b\) pairs, but got "
        r"5 \(int\); for one pair, call connected\(a, b\)",
    ):
        ds.connected_many(5)
    with pytest.raises(
        TypeError,
        match=r"merge_many takes \(a, b\) pairs, but element 1 is \('c',\) "
        r"\(tuple\); make each pair a tuple, or a list of two",
    ):
        ds.merge_many([("a", "b"), ("c",)])
    with pytest.raises(TypeError, match=r"element 0 is 'ab' \(str\)"):
        ds.connected_many(["ab"])
    assert len(ds) == 0


def test_one_pair_passed_alone_is_shown_how_to_pass_it() -> None:
    ds = DisjointSet([["a"], ["b"]])
    with pytest.raises(
        TypeError,
        match=r"merge_many takes \(a, b\) pairs, but element 0 is 'a' \(str\); "
        r"for one pair, call merge\('a', 'b'\)",
    ):
        ds.merge_many(("a", "b"))
    with pytest.raises(
        TypeError,
        match=r"element 0 is 'a' \(str\); for one pair, call connected\('a', 'b'\)",
    ):
        ds.connected_many(["a", "b"])
    assert ds.group_count == 2


def test_two_pairs_are_not_mistaken_for_one() -> None:
    ds = DisjointSet([["a"], ["b"]])
    usual = r"; make each pair a tuple, or a list of two$"
    # Two weighted edges: calling merge on them would join two tuple items.
    with pytest.raises(
        TypeError, match=r"element 0 is \('a', 'b', 1\.0\) \(tuple\)" + usual
    ):
        ds.merge_many([("a", "b", 1.0), ("b", "c", 2.0)])
    with pytest.raises(TypeError, match=r"element 0 is 5 \(int\)" + usual):
        ds.merge_many([5, ("a", "b")])
    assert ds.group_count == 2


def test_a_string_is_refused_as_the_groups() -> None:
    with pytest.raises(
        TypeError,
        match=r"got 'abc' \(str\), whose characters would each become a group; "
        r"pass \[\['abc'\]\] to make it one item, or add items on their own "
        r"with add_many",
    ):
        DisjointSet("abc")


def test_add_many_adds_a_strings_characters_as_set_update_does() -> None:
    ds = DisjointSet()
    ds.add_many("aba")
    assert list(ds) == ["a", "b"]


def test_bulk_writes_are_all_or_nothing() -> None:
    ds = DisjointSet([["a"]])
    with pytest.raises(TypeError):
        ds.add_many(["b", [1]])
    with pytest.raises(TypeError):
        ds.merge_many([("a", "b"), ("c", {})])
    with pytest.raises(TypeError):
        ds.merge_many([("a", "b"), "cd"])
    assert list(ds) == ["a"]


class SameHash:
    """Items that all share a hash, so the set must call __eq__."""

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


def test_a_failing_eq_leaves_a_bulk_write_with_no_effect() -> None:
    def fail() -> None:
        raise ArithmeticError("boom")

    ds = DisjointSet([[SameHash("a", on_eq=fail)]])
    with pytest.raises(ArithmeticError):
        ds.merge_many([("x", "y"), (SameHash("b"), "z")])
    with pytest.raises(ArithmeticError):
        ds.merge("x", SameHash("b"))
    with pytest.raises(ArithmeticError):
        DisjointSet([["x", SameHash("b", on_eq=fail)], [SameHash("c")]])
    assert len(ds) == 1
    assert ds.merge("x", "y")
    assert list(ds)[1:] == ["x", "y"]


def test_items_dropped_by_a_failed_write_may_use_the_set() -> None:
    ds = DisjointSet()
    seen: list[int] = []

    class Noted:
        def __hash__(self) -> int:
            return 1

        def __eq__(self, other: object) -> bool:
            raise ArithmeticError("boom")

        def __del__(self) -> None:
            seen.append(len(ds))

    # The first item is interned before the second's __eq__ fails, so the
    # set drops it while undoing the call, which must not hold the lock.
    raised = False
    try:
        ds.add_many(Noted() for _ in range(2))
    except ArithmeticError:
        raised = True
    gc.collect()
    assert raised
    assert seen == [0, 0]


def test_an_item_whose_eq_uses_the_set_gets_runtime_error() -> None:
    ds = DisjointSet()
    ds.add(SameHash("a", on_eq=lambda: len(ds)))
    with pytest.raises(RuntimeError, match=r"from inside one of its own calls.*__eq__"):
        ds.merge(SameHash("b"), "c")
    assert len(ds) == 1


def test_an_item_whose_hash_uses_the_set_is_fine() -> None:
    ds = DisjointSet()

    class Watcher:
        def __hash__(self) -> int:
            return 7 + 0 * len(ds)

    item = Watcher()
    ds.add(item)
    assert ds.find(item) is item


def test_a_bad_state_is_refused() -> None:
    ds = DisjointSet()
    with pytest.raises(
        TypeError, match=r"state is a pair of lists.*DisjointSet\(ds.groups\(\)\)"
    ):
        ds.__setstate__(5)
    fix = r"; rebuild a set from its groups instead, as DisjointSet\(ds.groups\(\)\)"
    with pytest.raises(ValueError, match=r"has 2 items and 1 representatives" + fix):
        ds.__setstate__((["a", "b"], [0]))
    with pytest.raises(
        ValueError,
        match=r"names representative 2, but its items are numbered 0 to 1" + fix,
    ):
        ds.__setstate__((["a", "b"], [0, 2]))
    assert len(ds) == 0


# Protocols.


def test_it_is_a_collection_but_not_a_mapping_or_a_set() -> None:
    ds = DisjointSet([["a"]])
    assert isinstance(ds, Collection)
    assert not isinstance(ds, Mapping)
    assert not isinstance(ds, AbstractSet)
    assert bool(ds)
    assert not DisjointSet()


def test_equality_needs_the_same_items_in_the_same_groups() -> None:
    assert DisjointSet() == DisjointSet()
    assert DisjointSet([["a", "b"], ["c"]]) == DisjointSet([["c"], ["b", "a"]])
    assert DisjointSet([["a", "b"], ["c"]]) != DisjointSet([["a"], ["b", "c"]])
    assert DisjointSet([["a", "b"], ["c"]]) != DisjointSet([["a", "c"], ["b"]])
    assert DisjointSet([["a", "b"]]) != DisjointSet([["a", "z"]])
    assert DisjointSet([["a", "b"]]) != DisjointSet([["a", "b", "c"]])
    assert DisjointSet([["a", "b"], ["c", "d"]]) != DisjointSet([["a", "b", "c", "d"]])
    assert DisjointSet([["a"]]) != {"a"}
    assert DisjointSet([[SameHash("a"), SameHash("b")]]) == DisjointSet(
        [[SameHash("b"), SameHash("a")]]
    )
    with pytest.raises(TypeError, match="unhashable"):
        hash(DisjointSet())


def test_equality_ignores_representatives() -> None:
    first, second = DisjointSet(), DisjointSet()
    first.merge("a", "b")
    second.merge("b", "a")
    assert first.find("a") != second.find("a")
    assert first == second


def test_the_repr_rebuilds_the_set() -> None:
    ds = DisjointSet([[1, (2, 3)], ["x"], [None, 4.5]])
    assert repr(DisjointSet()) == "DisjointSet()"
    assert eval(repr(ds), {"DisjointSet": DisjointSet}) == ds


def test_an_item_that_prints_its_set_shows_it_as_an_ellipsis() -> None:
    ds = DisjointSet()

    class Node:
        def __repr__(self) -> str:
            return f"Node({ds!r})"

    ds.merge(Node(), "a")
    assert repr(ds) == "DisjointSet([[Node(...), 'a']])"


def test_a_repr_that_fails_leaves_the_next_one_whole() -> None:
    fail = True

    class Moody:
        def __repr__(self) -> str:
            if fail:
                raise ValueError("not now")
            return "Moody()"

    ds = DisjointSet([[Moody()]])
    with pytest.raises(ValueError, match="not now"):
        repr(ds)
    fail = False
    assert repr(ds) == "DisjointSet([[Moody()]])"


def test_a_subclass_prints_its_own_name() -> None:
    assert repr(Clusters([["a"]])) == "Clusters([['a']])"


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_it_pickles_under_every_protocol(protocol: int) -> None:
    ds = DisjointSet([["a", "b"], [1, 2, 3], [("t",)]])
    assert pickle.loads(pickle.dumps(ds, protocol)) == ds


def test_a_pickle_names_the_public_class_not_the_compiled_one() -> None:
    data = pickle.dumps(DisjointSet([["a"]]), protocol=2)
    assert b"aloy.structures" in data
    assert b"_core" not in data
    assert DisjointSet.__module__ == "aloy.structures"


def test_copies_keep_the_order_and_the_representatives() -> None:
    ds = DisjointSet()
    ds.add_many(["c", "a", "b", "d"])
    ds.merge("b", "c")
    ds.merge("d", "a")
    for duplicate in (
        copy.copy(ds),
        copy.deepcopy(ds),
        pickle.loads(pickle.dumps(ds)),
        DisjointSet(ds),
    ):
        assert duplicate == ds
        assert list(duplicate) == ["c", "a", "b", "d"]
        assert [duplicate.find(item) for item in ds] == ["b", "d", "b", "d"]


def test_a_copy_is_independent() -> None:
    ds = DisjointSet([["a"], ["b"]])
    duplicate = DisjointSet(ds)
    duplicate.merge("a", "b")
    duplicate.add("c")
    assert ds.groups() == [{"a"}, {"b"}]


class Job:
    def __init__(self) -> None:
        self.groups: DisjointSet | None = None


def test_copy_shares_the_items_and_deepcopy_copies_them() -> None:
    job = Job()
    ds = DisjointSet([[job]])
    assert next(iter(copy.copy(ds))) is job
    assert next(iter(DisjointSet(ds))) is job
    assert next(iter(copy.deepcopy(ds))) is not job


def test_deepcopy_keeps_an_items_link_to_its_set() -> None:
    ds = DisjointSet()
    job = Job()
    job.groups = ds
    ds.add(job)
    duplicate = copy.deepcopy(ds)
    (copied,) = duplicate
    assert copied.groups is duplicate


class Clusters(DisjointSet):
    pass


def test_a_subclass_copies_into_whichever_class_is_called() -> None:
    ds = Clusters([["a", "b"]])
    assert type(copy.copy(ds)) is Clusters
    assert type(pickle.loads(pickle.dumps(ds))) is Clusters
    assert type(DisjointSet(ds)) is DisjointSet


def test_a_cycle_through_a_set_is_collected() -> None:
    ds = DisjointSet()
    job = Job()
    job.groups = ds
    ds.add(job)
    alive = weakref.ref(job)
    del ds, job
    gc.collect()
    assert alive() is None


def test_it_can_be_parametrised_for_type_checkers() -> None:
    alias = DisjointSet[str]
    assert alias.__origin__ is DisjointSet
    assert alias.__args__ == (str,)
    assert alias().__class__ is DisjointSet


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


def test_threads_sharing_a_set_lose_no_merge() -> None:
    ds = DisjointSet()
    threads, size = 8, 4_000
    joins = [0] * threads

    def work(index: int) -> None:
        # Every thread merges the whole chain, so most of its merges find
        # the two items already joined by another thread.
        for n in range(index, index + size - 1):
            m = n % (size - 1)
            joins[index] += ds.merge(m, m + 1)
            if n % 7 == 0:
                assert ds.connected(m, m + 1)

    run_threads(threads, work)
    assert sum(joins) == size - 1
    assert ds.group_count == 1
    assert len(ds) == size


def test_threads_merging_large_batches_lose_nothing() -> None:
    # Batches this large do their Rust work with the interpreter released.
    ds = DisjointSet()
    threads, batch = 4, 12_000
    joins = [0] * threads

    def work(index: int) -> None:
        pairs = [((index, n), (index, n + 1)) for n in range(batch)]
        joins[index] = ds.merge_many(pairs)
        assert all(ds.connected_many(pairs))
        joins[index] += ds.merge((index, 0), ((index + 1) % threads, 0))

    run_threads(threads, work)
    # The last thread's cross merge finds every group already joined.
    assert sum(joins) == threads * batch + threads - 1
    assert ds.group_count == 1
    assert len(ds) == threads * (batch + 1)


def test_a_copy_taken_while_another_thread_loads_holds_whole_batches() -> None:
    # Batches this large load with the interpreter released, so copies are
    # taken between and during loads on GIL builds too.
    ds = DisjointSet()
    batches, batch = 5, 10_000
    sizes: list[int] = []

    def load() -> None:
        for b in range(batches):
            ds.merge_many(((b, n), (b, n + 1)) for n in range(batch - 1))

    loader = threading.Thread(target=load)
    loader.start()
    while loader.is_alive():
        duplicate = DisjointSet(ds)
        sizes.append(len(duplicate))
        assert duplicate.group_count == len(duplicate) // batch
    loader.join()
    assert all(size % batch == 0 for size in sizes)
    assert DisjointSet(ds) == ds


# Against a plain model.


class Clash(int):
    """An int that shares its hash with every other int of the same parity,
    so equal hashes chain in the set's table."""

    def __hash__(self) -> int:
        return int(self) % 2


class Model:
    """Each item's representative, and each representative's members."""

    def __init__(self) -> None:
        self.order: list[int] = []
        self.rep: dict[int, int] = {}
        self.members: dict[int, list[int]] = {}

    def add(self, item: int) -> None:
        if item not in self.rep:
            self.order.append(item)
            self.rep[item] = item
            self.members[item] = [item]

    def merge(self, a: int, b: int) -> bool:
        self.add(a)
        self.add(b)
        keep, join = self.rep[a], self.rep[b]
        if keep == join:
            return False
        if len(self.members[keep]) < len(self.members[join]):
            keep, join = join, keep
        for member in self.members[join]:
            self.rep[member] = keep
        self.members[keep] += self.members.pop(join)
        return True

    def groups(self) -> list[set[int]]:
        seen: dict[int, set[int]] = {}
        for item in self.order:
            seen.setdefault(self.rep[item], set()).add(item)
        return list(seen.values())


def operations_on(items: st.SearchStrategy[object]) -> st.SearchStrategy[list]:
    pairs = st.lists(st.tuples(items, items), max_size=5)
    return st.lists(
        st.one_of(
            st.tuples(st.just("add"), items),
            st.tuples(st.just("add_many"), st.lists(items, max_size=4)),
            st.tuples(st.just("merge"), items, items),
            st.tuples(st.just("merge"), items, items),
            st.tuples(st.just("merge_many"), pairs),
            st.tuples(st.just("connected"), items, items),
            st.tuples(st.just("connected_many"), pairs),
            st.tuples(st.just("read"), items),
        ),
        min_size=10,
        max_size=60,
    )


# Clash ints share hashes, so lookups walk chains and call __eq__. Plain
# numbers mix ints, which are found by value, with equal floats and bools,
# which must find them, and with ints that share a hash or exceed 64 bits.
numbers = st.one_of(
    st.integers(-3, 9),
    st.sampled_from([1.0, 2.5, True, False, 2**64, 2**64 + 2**61 - 1]),
)


@settings(derandomize=True, max_examples=300, deadline=None)
@given(
    steps=st.one_of(
        operations_on(st.integers(0, 12).map(Clash)), operations_on(numbers)
    )
)
def test_matches_a_plain_model(steps) -> None:
    ds = DisjointSet()
    model = Model()
    for step in steps:
        if step[0] == "add":
            ds.add(step[1])
            model.add(step[1])
        elif step[0] == "add_many":
            ds.add_many(step[1])
            for item in step[1]:
                model.add(item)
        elif step[0] == "merge":
            assert ds.merge(step[1], step[2]) == model.merge(step[1], step[2])
        elif step[0] == "merge_many":
            assert ds.merge_many(step[1]) == sum(model.merge(a, b) for a, b in step[1])
        elif step[0] == "connected":
            a, b = step[1], step[2]
            if a in model.rep and b in model.rep:
                assert ds.connected(a, b) == (model.rep[a] == model.rep[b])
            else:
                with pytest.raises(KeyError):
                    ds.connected(a, b)
        elif step[0] == "connected_many":
            if all(a in model.rep and b in model.rep for a, b in step[1]):
                expected = [model.rep[a] == model.rep[b] for a, b in step[1]]
                assert ds.connected_many(step[1]) == expected
            else:
                with pytest.raises(KeyError):
                    ds.connected_many(step[1])
        else:
            item = step[1]
            assert (item in ds) == (item in model.rep)
            if item in model.rep:
                assert ds.find(item) == model.rep[item]
                assert ds.size(item) == len(model.members[model.rep[item]])
                assert ds.group(item) == set(model.members[model.rep[item]])
            else:
                with pytest.raises(KeyError):
                    ds.find(item)
        assert list(ds) == model.order
        assert len(ds) == len(model.order)
        assert ds.group_count == len(model.members)
        assert ds.groups() == model.groups()
    for duplicate in (pickle.loads(pickle.dumps(ds)), DisjointSet(ds)):
        assert duplicate == ds
        assert list(duplicate) == model.order
        assert all(duplicate.find(item) == model.rep[item] for item in model.order)
    assert DisjointSet(ds.groups()) == ds
    merged = DisjointSet()
    merged.merge_many(ds)
    assert merged == ds
    if len(model.members) > 1:
        a, b = list(model.members)[:2]
        merged.merge(a, b)
        assert merged != ds
