"""ConcurrentMap against a dict with a lock around each change.

    just bench concurrency

- read, set: a loop over 64 keys that are all there.
- count: a loop adds 1 to the value of a key. Threads do it to one key between
  them, or each to a key of its own.
- find: a loop asks for a value that is there, or is made if it is not.
- work: threads each change a key of their own, where each change waits for 1 ms
  without the GIL, as if it read a file.

One thread runs each loop, or several at once: up to 16 without the GIL. They
share out the same number of turns.

The map is plain Python and there is no gate. This says what it costs, and from
when on it pays. cereggii has a dictionary whose ``compare_and_set`` a program
can build such a change on, and a cache that makes a missing value once.
"""

from __future__ import annotations

import sysconfig
import threading
import time
from collections.abc import Callable
from typing import Any

import cereggii
import pytest

from aloy.concurrency import ConcurrentMap

ROUNDS = {"rounds": 9, "warmup_rounds": 1}
# With the GIL, more threads than a few take turns and show nothing new.
WITHOUT_THE_GIL = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
THREADS = [1, 2, 4, 8, 16] if WITHOUT_THE_GIL else [1, 4]
KEYS = [f"key {number}" for number in range(64)]


class Locked:
    """What a program writes today: a dict, and a lock that guards it."""

    def __init__(self, items: dict[str, Any]) -> None:
        self.items = items
        self.lock = threading.Lock()

    def __getitem__(self, key: str) -> Any:
        return self.items[key]


# Each works on one key for so many times, in as few steps as it can. A loop that
# reads or sets takes every key in turn.
Loop = Callable[[Any, str, int], None]


def read(shared: Any, key: str, times: int) -> None:
    for _ in range(times // len(KEYS)):
        for each in KEYS:
            shared[each]


def locked_read(shared: Locked, key: str, times: int) -> None:
    for _ in range(times // len(KEYS)):
        for each in KEYS:
            with shared.lock:
                shared.items[each]


def write(shared: Any, key: str, times: int) -> None:
    for _ in range(times // len(KEYS)):
        for each in KEYS:
            shared[each] = 1


def locked_write(shared: Locked, key: str, times: int) -> None:
    for _ in range(times // len(KEYS)):
        for each in KEYS:
            with shared.lock:
                shared.items[each] = 1


def aloy_count(shared: ConcurrentMap[str, int], key: str, times: int) -> None:
    for _ in range(times):
        shared.update_value(key, lambda count: count + 1, default=0)


def cereggii_count(shared: Any, key: str, times: int) -> None:
    for _ in range(times):
        while True:
            count = shared.get(key, 0)
            try:
                shared.compare_and_set(key, count, count + 1)
                break
            except cereggii.ExpectationFailed:
                continue


def locked_count(shared: Locked, key: str, times: int) -> None:
    for _ in range(times):
        with shared.lock:
            shared.items[key] = shared.items.get(key, 0) + 1


def aloy_find(shared: ConcurrentMap[str, Any], key: str, times: int) -> None:
    for _ in range(times):
        shared.get_or_insert(key, list)


def cereggii_find(shared: Any, key: str, times: int) -> None:
    for _ in range(times):
        shared[key]


def locked_find(shared: Locked, key: str, times: int) -> None:
    for _ in range(times):
        with shared.lock:
            if key not in shared.items:
                shared.items[key] = []
            shared.items[key]


def slow(count: int) -> int:
    time.sleep(0.001)
    return count + 1


def aloy_work(shared: ConcurrentMap[str, int], key: str, times: int) -> None:
    for _ in range(times):
        shared.update_value(key, slow, default=0)


def locked_work(shared: Locked, key: str, times: int) -> None:
    for _ in range(times):
        with shared.lock:
            shared.items[key] = slow(shared.items.get(key, 0))


def cache(items: dict[str, Any]) -> Any:
    found = cereggii.AtomicCache(lambda key: items.get(key, []))
    for key in items:
        found[key]
    return found


RIVALS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "aloy": ConcurrentMap,
    "cereggii": cereggii.AtomicDict,
    "Lock": Locked,
}


def race(loop: Loop, shared: Any, keys: list[str], turns: int) -> None:
    """Run a loop on each of the keys, side by side."""
    times = turns // len(keys)
    if len(keys) == 1:
        loop(shared, keys[0], times)
        return
    workers = [threading.Thread(target=loop, args=(shared, k, times)) for k in keys]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()


@pytest.mark.parametrize("rival", [*RIVALS, "no lock"])
@pytest.mark.parametrize("threads", THREADS)
def test_read(benchmark: Any, threads: int, rival: str) -> None:
    turns = 204_800
    # Not a constant, which free-threaded Python hands out for nothing.
    shared = RIVALS.get(rival, dict)({key: [key] for key in KEYS})
    loop: Loop = locked_read if rival == "Lock" else read
    benchmark.group = f"read, {threads} threads, {turns:,} times"
    benchmark.pedantic(race, args=(loop, shared, KEYS[:threads], turns), **ROUNDS)


@pytest.mark.parametrize("rival", [*RIVALS, "no lock"])
def test_set(benchmark: Any, rival: str) -> None:
    shared = RIVALS.get(rival, dict)(dict.fromkeys(KEYS, 0))
    loop: Loop = locked_write if rival == "Lock" else write
    benchmark.group = "set, 51,200 times"
    benchmark.pedantic(loop, args=(shared, "", 51_200), **ROUNDS)


COUNTS: dict[str, Loop] = {
    "aloy": aloy_count,
    "cereggii": cereggii_count,
    "Lock": locked_count,
}


@pytest.mark.parametrize("rival", COUNTS)
@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("name", ["one key", "a key each"])
def test_count(benchmark: Any, name: str, threads: int, rival: str) -> None:
    turns = 40_000
    keys = KEYS[:1] * threads if name == "one key" else KEYS[:threads]
    shared = RIVALS[rival](dict.fromkeys(keys, 0))
    benchmark.group = f"count, {threads} threads, {name}, {turns:,} times"
    benchmark.pedantic(race, args=(COUNTS[rival], shared, keys, turns), **ROUNDS)
    assert sum(shared[key] for key in set(keys)) == (ROUNDS["rounds"] + 1) * turns


@pytest.mark.parametrize("rival", RIVALS)
def test_find(benchmark: Any, rival: str) -> None:
    loops: dict[str, Loop] = {
        "aloy": aloy_find,
        "cereggii": cereggii_find,
        "Lock": locked_find,
    }
    make = cache if rival == "cereggii" else RIVALS[rival]
    shared = make({key: [key] for key in KEYS})
    benchmark.group = "find, 50,000 times"
    benchmark.pedantic(loops[rival], args=(shared, KEYS[0], 50_000), **ROUNDS)


@pytest.mark.parametrize("rival", ["aloy", "Lock"])
@pytest.mark.parametrize("threads", THREADS)
def test_work(benchmark: Any, threads: int, rival: str) -> None:
    loop: Loop = aloy_work if rival == "aloy" else locked_work
    benchmark.group = f"work of 1 ms, {threads} threads, a key each, 48 times"
    shared = RIVALS[rival]({})
    benchmark.pedantic(
        race, args=(loop, shared, KEYS[:threads], 48), rounds=5, warmup_rounds=1
    )
