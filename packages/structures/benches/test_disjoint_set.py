"""DisjointSet against its rivals, on spanning-tree, network and record workloads.

    just bench structures

Each workload is built once from a fixed seed and run on every
implementation, which must give the same answer before it is timed. Every
implementation adds its items one call at a time, then works one call at a
time, written the way that library's own documentation would have a user
write it, with the work inlined rather than behind helper functions, which
favours the rivals.

- kruskal: Kruskal's algorithm on a random graph with four edges per node,
  one merge per edge in weight order, keeping the edges that join groups.
- network: devices joined by half as many random links as there are
  devices, then four reachability questions per device.
- records: records that share an email or a phone belong to one person;
  each record is added and merged with the first record that had its email
  or phone, as in the design's example, and the people are listed at the
  end.

The gate is twice the speed of SciPy's DisjointSet and of a hand-written
version, the thirty lines a user would otherwise write. fastdisjointset,
a C extension, and aloy's bulk calls are reported whatever they show.
"""

from __future__ import annotations

import functools
import random
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import pytest

from aloy.structures._core import DisjointSet

SIZES = [1_000, 100_000]


class HandWritten:
    """The disjoint set a user writes by hand: dicts, union by size and
    path halving."""

    def __init__(self) -> None:
        self.parent: dict[Hashable, Hashable] = {}
        self.size: dict[Hashable, int] = {}

    def add(self, item: Hashable) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.size[item] = 1

    def find(self, item: Hashable) -> Hashable:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def merge(self, a: Hashable, b: Hashable) -> bool:
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        return True

    def connected(self, a: Hashable, b: Hashable) -> bool:
        return self.find(a) == self.find(b)

    def groups(self) -> list[set[Hashable]]:
        groups: dict[Hashable, set[Hashable]] = {}
        for item in self.parent:
            groups.setdefault(self.find(item), set()).add(item)
        return list(groups.values())


@dataclass(frozen=True)
class Workload:
    """Items to add, pairs to work on, and the answer every rival must give."""

    items: list[Any]
    pairs: list[tuple[Any, Any]]
    queries: list[tuple[Any, Any]]
    answer: Any


def edges(rng: random.Random, size: int, count: int) -> list[tuple[int, int]]:
    # Ints beyond the small-int cache, so equal nodes are distinct objects,
    # as they are when read from a file.
    return [
        (rng.randrange(size) + 1_000, rng.randrange(size) + 1_000) for _ in range(count)
    ]


def kruskal_answer(
    items: list[Any], pairs: list[tuple[Any, Any]]
) -> list[tuple[Any, Any]]:
    model = HandWritten()
    for item in items:
        model.add(item)
    return [(a, b) for a, b in pairs if model.merge(a, b)]


@functools.cache
def kruskal(size: int) -> Workload:
    """A random graph's edges, in the weight order Kruskal's algorithm takes them."""
    rng = random.Random(size)
    pairs = edges(rng, size, 4 * size)
    items = list(range(1_000, size + 1_000))
    return Workload(items, pairs, [], kruskal_answer(items, pairs))


@functools.cache
def network(size: int) -> Workload:
    """Devices, links between them, and questions about which can reach which."""
    rng = random.Random(size + 1)
    items = list(range(1_000, size + 1_000))
    pairs = edges(rng, size, size // 2)
    queries = edges(rng, size, 4 * size)
    model = HandWritten()
    for item in items:
        model.add(item)
    for a, b in pairs:
        model.merge(a, b)
    return Workload(items, pairs, queries, [model.connected(a, b) for a, b in queries])


@functools.cache
def records(size: int) -> Workload:
    """Records with an id, an email and a phone, about 1.6 per person."""
    rng = random.Random(size + 2)
    emails = [f"person{n}@example.com" for n in range(size)]
    phones = [f"+44 7700 {n:06d}" for n in range(size)]
    # Each pair is (email, phone); the ids are the items.
    items = [f"record-{n}" for n in range(size)]
    pairs = [(rng.choice(emails), rng.choice(phones)) for _ in range(size)]
    model = HandWritten()
    first_seen: dict[str, str] = {}
    for record, keys in zip(items, pairs, strict=True):
        model.add(record)
        for key in keys:
            if key in first_seen:
                model.merge(record, first_seen[key])
            else:
                first_seen[key] = record
    return Workload(items, pairs, [], people(model.groups()))


def people(groups: Any) -> set[frozenset[Any]]:
    return {frozenset(group) for group in groups}


# kruskal: the tree's edges.


def kruskal_aloy(work: Workload) -> list[tuple[Any, Any]]:
    groups = DisjointSet()
    for node in work.items:
        groups.add(node)
    return [(u, v) for u, v in work.pairs if groups.merge(u, v)]


def kruskal_aloy_bulk(work: Workload) -> list[tuple[Any, Any]]:
    # Kruskal needs each merge's answer, so it has no bulk form beyond
    # loading the nodes.
    groups = DisjointSet()
    groups.add_many(work.items)
    return [(u, v) for u, v in work.pairs if groups.merge(u, v)]


def kruskal_scipy(work: Workload) -> list[tuple[Any, Any]]:
    from scipy.cluster.hierarchy import DisjointSet as SciPySet

    groups = SciPySet()
    for node in work.items:
        groups.add(node)
    return [(u, v) for u, v in work.pairs if groups.merge(u, v)]


def kruskal_hand_written(work: Workload) -> list[tuple[Any, Any]]:
    groups = HandWritten()
    for node in work.items:
        groups.add(node)
    return [(u, v) for u, v in work.pairs if groups.merge(u, v)]


def kruskal_fastdisjointset(work: Workload) -> list[tuple[Any, Any]]:
    from fastdisjointset import DisjointSet as FastSet

    groups = FastSet()
    for node in work.items:
        groups.find(node)
    tree = []
    for u, v in work.pairs:
        # union returns nothing, so the tree needs a test first.
        if groups.find(u) != groups.find(v):
            groups.union(u, v)
            tree.append((u, v))
    return tree


# network: whether each pair can reach each other.


def network_aloy(work: Workload) -> list[bool]:
    devices = DisjointSet()
    for device in work.items:
        devices.add(device)
    for a, b in work.pairs:
        devices.merge(a, b)
    return [devices.connected(a, b) for a, b in work.queries]


def network_aloy_bulk(work: Workload) -> list[bool]:
    devices = DisjointSet()
    devices.add_many(work.items)
    devices.merge_many(work.pairs)
    return devices.connected_many(work.queries)


def network_scipy(work: Workload) -> list[bool]:
    from scipy.cluster.hierarchy import DisjointSet as SciPySet

    devices = SciPySet()
    for device in work.items:
        devices.add(device)
    for a, b in work.pairs:
        devices.merge(a, b)
    return [devices.connected(a, b) for a, b in work.queries]


def network_hand_written(work: Workload) -> list[bool]:
    devices = HandWritten()
    for device in work.items:
        devices.add(device)
    for a, b in work.pairs:
        devices.merge(a, b)
    return [devices.connected(a, b) for a, b in work.queries]


def network_fastdisjointset(work: Workload) -> list[bool]:
    from fastdisjointset import DisjointSet as FastSet

    devices = FastSet()
    for device in work.items:
        devices.find(device)
    for a, b in work.pairs:
        devices.union(a, b)
    return [devices.match(a, b) for a, b in work.queries]


# records: one set of record ids per person.


def records_aloy(work: Workload) -> list[set[Any]]:
    persons = DisjointSet()
    first_seen: dict[str, str] = {}
    for record, keys in zip(work.items, work.pairs, strict=True):
        persons.add(record)
        for key in keys:
            if key in first_seen:
                persons.merge(record, first_seen[key])
            else:
                first_seen[key] = record
    return persons.groups()


def records_aloy_bulk(work: Workload) -> list[set[Any]]:
    persons = DisjointSet()
    persons.add_many(work.items)
    first_seen: dict[str, str] = {}
    links = []
    for record, keys in zip(work.items, work.pairs, strict=True):
        for key in keys:
            if key in first_seen:
                links.append((record, first_seen[key]))
            else:
                first_seen[key] = record
    persons.merge_many(links)
    return persons.groups()


def records_scipy(work: Workload) -> list[set[Any]]:
    from scipy.cluster.hierarchy import DisjointSet as SciPySet

    persons = SciPySet()
    first_seen: dict[str, str] = {}
    for record, keys in zip(work.items, work.pairs, strict=True):
        persons.add(record)
        for key in keys:
            if key in first_seen:
                persons.merge(record, first_seen[key])
            else:
                first_seen[key] = record
    return persons.subsets()


def records_hand_written(work: Workload) -> list[set[Any]]:
    persons = HandWritten()
    first_seen: dict[str, str] = {}
    for record, keys in zip(work.items, work.pairs, strict=True):
        persons.add(record)
        for key in keys:
            if key in first_seen:
                persons.merge(record, first_seen[key])
            else:
                first_seen[key] = record
    return persons.groups()


def records_fastdisjointset(work: Workload) -> Any:
    from fastdisjointset import DisjointSet as FastSet

    persons = FastSet()
    first_seen: dict[str, str] = {}
    for record, keys in zip(work.items, work.pairs, strict=True):
        persons.find(record)
        for key in keys:
            if key in first_seen:
                persons.union(record, first_seen[key])
            else:
                first_seen[key] = record
    return persons.sets()


REPLAYS: dict[str, dict[str, Callable[[Workload], Any]]] = {
    "kruskal": {
        "aloy": kruskal_aloy,
        "aloy, bulk": kruskal_aloy_bulk,
        "scipy": kruskal_scipy,
        "hand-written": kruskal_hand_written,
        "fastdisjointset": kruskal_fastdisjointset,
    },
    "network": {
        "aloy": network_aloy,
        "aloy, bulk": network_aloy_bulk,
        "scipy": network_scipy,
        "hand-written": network_hand_written,
        "fastdisjointset": network_fastdisjointset,
    },
    "records": {
        "aloy": records_aloy,
        "aloy, bulk": records_aloy_bulk,
        "scipy": records_scipy,
        "hand-written": records_hand_written,
        "fastdisjointset": records_fastdisjointset,
    },
}
WORKLOADS = {"kruskal": kruskal, "network": network, "records": records}
IMPORTS = {"scipy": "scipy", "fastdisjointset": "fastdisjointset"}


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("workload", list(REPLAYS))
@pytest.mark.parametrize("rival", list(REPLAYS["kruskal"]))
def test_replay(benchmark: Any, rival: str, workload: str, size: int) -> None:
    if rival in IMPORTS:
        pytest.importorskip(IMPORTS[rival], reason="install the bench group")
    work = WORKLOADS[workload](size)
    replay = REPLAYS[workload][rival]
    # Groups come back as sets in each library's own order and container,
    # so they are compared as sets of frozensets, outside the timing.
    answer = replay(work)
    assert (people(answer) if workload == "records" else answer) == work.answer
    benchmark.group = f"{workload}, {size:,} items"
    rounds = 20 if size < 10_000 else 3
    benchmark.pedantic(replay, args=(work,), rounds=rounds, warmup_rounds=1)
