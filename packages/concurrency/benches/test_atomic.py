"""AtomicInt and AtomicRef against a lock around the same value.

    just bench concurrency

- add: a loop adds 1 to a counter.
- add to an attribute: the same with ``self.count.add(1)``, as most programs
  write it. Without the GIL, each of these also counts a reference to the
  counter, and threads that share it get in each other's way.
- read: a loop reads the counter, as one that reports it does.
- read a reference: a loop reads the object, as a request reads the settings.
- update a reference: a loop replaces the object with a new one made from it.

One thread runs each loop, or several at once: up to 16 without the GIL. They
share out the same number of turns.

The gate is a ``threading.Lock``: with one thread, twice its speed to add and to
read a reference, with the GIL and without it. The rest are reported whatever
they show. cereggii has the same types, and few use it.
"""

from __future__ import annotations

import sysconfig
import threading
from collections.abc import Callable
from typing import Any

import cereggii
import pytest

from aloy.concurrency import AtomicInt, AtomicRef

ROUNDS = {"rounds": 9, "warmup_rounds": 1}
# With the GIL, more threads than a few take turns and show nothing new.
WITHOUT_THE_GIL = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
THREADS = [1, 2, 4, 8, 16] if WITHOUT_THE_GIL else [1, 4]


class Locked:
    """What a program writes today: a value, and a lock that guards it."""

    def __init__(self, value: Any) -> None:
        self.value = value
        self.lock = threading.Lock()


class Server:
    """An object that threads share, with its counter in an attribute."""

    def __init__(self, count: Any) -> None:
        self.count = count


# Each works on a value for so many times, in as few steps as it can.
Loop = Callable[[Any, int], None]


def aloy_add(count: AtomicInt, times: int) -> None:
    for _ in range(times):
        count.add(1)


def cereggii_add(count: Any, times: int) -> None:
    for _ in range(times):
        count.increment_and_get()


def locked_add(count: Locked, times: int) -> None:
    for _ in range(times):
        with count.lock:
            count.value += 1


def aloy_add_to_attribute(server: Server, times: int) -> None:
    for _ in range(times):
        server.count.add(1)


def cereggii_add_to_attribute(server: Server, times: int) -> None:
    for _ in range(times):
        server.count.increment_and_get()


def aloy_read(count: Any, times: int) -> None:
    for _ in range(times):
        count.value  # noqa: B018


def cereggii_read(count: Any, times: int) -> None:
    for _ in range(times):
        count.get()


def locked_read(count: Locked, times: int) -> None:
    for _ in range(times):
        with count.lock:
            count.value  # noqa: B018


def aloy_update(ref: AtomicRef[tuple[int]], times: int) -> None:
    for _ in range(times):
        ref.update(lambda old: (old[0] + 1,))


def cereggii_update(ref: Any, times: int) -> None:
    for _ in range(times):
        while True:
            old = ref.get()
            if ref.compare_and_set(old, (old[0] + 1,)):
                break


def locked_update(ref: Locked, times: int) -> None:
    for _ in range(times):
        with ref.lock:
            ref.value = (ref.value[0] + 1,)


def value(shared: Any) -> Any:
    return shared.value


def get(shared: Any) -> Any:
    return shared.get()


# How to make a counter, add to it, read it, and look at it once at the end.
COUNTERS: dict[str, tuple[Callable[[int], Any], Loop, Loop, Callable[[Any], Any]]] = {
    "aloy": (AtomicInt, aloy_add, aloy_read, value),
    "cereggii": (cereggii.AtomicInt64, cereggii_add, cereggii_read, get),
    "Lock": (Locked, locked_add, locked_read, value),
}
REFERENCES: dict[str, tuple[Callable[[Any], Any], Loop, Loop, Callable[[Any], Any]]] = {
    "aloy": (AtomicRef, aloy_update, aloy_read, value),
    "cereggii": (cereggii.AtomicRef, cereggii_update, cereggii_read, get),
    "Lock": (Locked, locked_update, locked_read, value),
    # Safe to read, and nothing else: an update of it would lose others.
    "no lock": (Locked, locked_update, aloy_read, value),
}


def race(loop: Loop, shared: Any, threads: int, turns: int) -> None:
    if threads == 1:
        loop(shared, turns)
        return
    workers = [
        threading.Thread(target=loop, args=(shared, turns // threads))
        for _ in range(threads)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()


@pytest.mark.parametrize("rival", COUNTERS)
@pytest.mark.parametrize("threads", THREADS)
def test_add(benchmark: Any, threads: int, rival: str) -> None:
    make, add, _, look = COUNTERS[rival]
    turns = 400_000
    count = make(0)
    benchmark.group = f"add, {threads} threads, {turns:,} times"
    benchmark.pedantic(race, args=(add, count, threads, turns), **ROUNDS)
    assert look(count) == (ROUNDS["rounds"] + 1) * turns


@pytest.mark.parametrize("rival", COUNTERS)
@pytest.mark.parametrize("threads", THREADS)
def test_add_to_an_attribute(benchmark: Any, threads: int, rival: str) -> None:
    make, add, _, look = COUNTERS[rival]
    turns = 400_000
    count = make(0)
    loops: dict[str, tuple[Loop, Any]] = {
        "aloy": (aloy_add_to_attribute, Server(count)),
        "cereggii": (cereggii_add_to_attribute, Server(count)),
        "Lock": (add, count),  # the lock and the number are attributes already
    }
    loop, shared = loops[rival]
    benchmark.group = f"add to an attribute, {threads} threads, {turns:,} times"
    benchmark.pedantic(race, args=(loop, shared, threads, turns), **ROUNDS)
    assert look(count) == (ROUNDS["rounds"] + 1) * turns


@pytest.mark.parametrize("rival", COUNTERS)
@pytest.mark.parametrize("threads", THREADS)
def test_read(benchmark: Any, threads: int, rival: str) -> None:
    make, _, read, _ = COUNTERS[rival]
    turns = 400_000
    benchmark.group = f"read a counter, {threads} threads, {turns:,} times"
    benchmark.pedantic(race, args=(read, make(0), threads, turns), **ROUNDS)


@pytest.mark.parametrize("rival", REFERENCES)
@pytest.mark.parametrize("threads", THREADS)
def test_read_a_reference(benchmark: Any, threads: int, rival: str) -> None:
    make, _, read, _ = REFERENCES[rival]
    turns = 400_000
    # Not a constant, which free-threaded Python hands out for nothing.
    settings = {"debug": False, "limit": 10}
    benchmark.group = f"read a reference, {threads} threads, {turns:,} times"
    benchmark.pedantic(race, args=(read, make(settings), threads, turns), **ROUNDS)


@pytest.mark.parametrize("rival", [name for name in REFERENCES if name != "no lock"])
@pytest.mark.parametrize("threads", THREADS)
def test_update_a_reference(benchmark: Any, threads: int, rival: str) -> None:
    make, update, _, look = REFERENCES[rival]
    turns = 80_000
    ref = make((0,))
    benchmark.group = f"update a reference, {threads} threads, {turns:,} times"
    benchmark.pedantic(race, args=(update, ref, threads, turns), **ROUNDS)
    assert look(ref) == ((ROUNDS["rounds"] + 1) * turns,)
