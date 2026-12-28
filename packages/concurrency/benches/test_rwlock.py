"""RWLock against readerwriterlock, and against a plain lock.

    just bench concurrency

- alone: one thread takes a lock that nobody else wants, to read or to write.
- short reads: four threads each add up a dictionary of 20 numbers.
- long reads: four threads each read for 0.2 ms, in which they let go of the
  GIL as a read of a file does, while a fifth writes now and then.
- on a task: an asyncio task takes a lock that nobody else wants.

The gate is readerwriterlock alone, to read: twice its speed, with the GIL and
without it. The rest are reported whatever they show. It has several locks, and
the fair one is closest to ours. A ``threading.Lock`` lets one read at a time,
and shows what the others gain or cost. aiorwlock is for asyncio alone.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from typing import Any

import aiorwlock
import pytest
from readerwriterlock import rwlock

from aloy.concurrency import RWLock

# How to take a lock to read, and to write.
Side = Callable[[], AbstractContextManager[Any]]
AsyncSide = Callable[[], AbstractAsyncContextManager[Any]]


def aloy() -> tuple[Side, Side]:
    lock = RWLock()
    return lock.read, lock.write


def readerwriterlock() -> tuple[Side, Side]:
    lock = rwlock.RWLockFair()
    return lock.gen_rlock, lock.gen_wlock


def plain() -> tuple[Side, Side]:
    lock = threading.Lock()
    return lambda: lock, lambda: lock


RIVALS = {"aloy": aloy, "readerwriterlock": readerwriterlock, "Lock": plain}
ROUNDS = {"rounds": 9, "warmup_rounds": 1}


@pytest.mark.parametrize("rival", RIVALS)
@pytest.mark.parametrize("side", ["read", "write"])
def test_alone(benchmark: Any, side: str, rival: str) -> None:
    take = RIVALS[rival]()[side == "write"]

    def many() -> None:
        for _ in range(20_000):
            with take():
                pass

    benchmark.group = f"alone, to {side}, 20,000 times"
    benchmark.pedantic(many, **ROUNDS)


@pytest.mark.parametrize("rival", RIVALS)
def test_short_reads(benchmark: Any, rival: str) -> None:
    read, _ = RIVALS[rival]()
    numbers = {number: number for number in range(20)}

    def many() -> None:
        for _ in range(5_000):
            with read():
                sum(numbers.values())

    benchmark.group = "short reads, 4 threads, 5,000 each"
    benchmark.pedantic(race, args=([many] * 4,), **ROUNDS)


@pytest.mark.parametrize("rival", RIVALS)
def test_long_reads(benchmark: Any, rival: str) -> None:
    read, write = RIVALS[rival]()

    def reads() -> None:
        for _ in range(100):
            with read():
                time.sleep(0.0002)

    def writes() -> None:
        for _ in range(10):
            with write():
                time.sleep(0.0002)
            time.sleep(0.002)

    benchmark.group = "long reads, 4 threads, 100 each, and 10 writes"
    benchmark.pedantic(race, args=([reads] * 4 + [writes],), **ROUNDS)


def race(targets: list[Callable[[], None]]) -> None:
    threads = [threading.Thread(target=target) for target in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def aloy_async() -> AsyncSide:
    return RWLock().read_async


def aiorwlock_async() -> AsyncSide:
    lock = aiorwlock.RWLock()
    return lambda: lock.reader


def asyncio_lock() -> AsyncSide:
    lock = asyncio.Lock()
    return lambda: lock


ON_A_TASK = {"aloy": aloy_async, "aiorwlock": aiorwlock_async, "Lock": asyncio_lock}


@pytest.mark.parametrize("rival", ON_A_TASK)
def test_on_a_task(benchmark: Any, rival: str) -> None:
    async def many() -> None:
        take = ON_A_TASK[rival]()
        for _ in range(20_000):
            async with take():
                pass

    benchmark.group = "on a task, to read, 20,000 times"
    benchmark.pedantic(lambda: asyncio.run(many()), **ROUNDS)
