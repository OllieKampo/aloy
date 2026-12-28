"""Channel against the queues that join threads and asyncio tasks today.

    just bench concurrency

Every library passes the same values, through the same loops, so that only the
queue differs. The values are checked as they arrive.

- in: a thread sends as fast as it can to a task that receives as fast as it
  can, with no limit on what is waiting, and with a limit of 100 and of 1.
- out: a task sends in the same way to a thread.
- within: one task sends to another, on one event loop. ``asyncio.Queue`` is
  made for this, and threads cannot use it.
- answers: a task sends a value and waits for the answer of a thread, over two
  queues.

The gate is janus and culsans, in and out: twice their speed with no limit and
with one of 100, and no slower at a limit of 1. aiologic, which culsans is built
on, and ``asyncio.Queue`` are reported whatever they show.
"""

from __future__ import annotations

import asyncio
import sys
import sysconfig
import threading
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, NamedTuple

import pytest

from aloy.concurrency import Channel

END = object()
ROUNDS = {"rounds": 9, "warmup_rounds": 1}


class Calls(NamedTuple):
    """The two calls for threads and the two for tasks."""

    send: Callable[[Any], object]
    receive: Callable[[], Any]
    send_async: Callable[[Any], Awaitable[object]]
    receive_async: Callable[[], Awaitable[Any]]


def aloy(limit: int | None) -> Calls:
    channel: Channel[Any] = Channel(limit)
    return Calls(
        channel.send, channel.receive, channel.send_async, channel.receive_async
    )


def two_sided(name: str) -> Callable[[int | None], Calls]:
    """Janus and culsans share their names for everything used here."""

    def make(limit: int | None) -> Calls:
        library = pytest.importorskip(name, reason="install the bench group")
        queue = library.Queue(limit or 0)
        threads, tasks = queue.sync_q, queue.async_q
        return Calls(threads.put, threads.get, tasks.put, tasks.get)

    return make


def aiologic(limit: int | None) -> Calls:
    if sys.version_info >= (3, 15) and sysconfig.get_config_var("Py_GIL_DISABLED"):
        pytest.skip("aiologic 0.17.1 loses values here, and the race never ends")
    library = pytest.importorskip("aiologic", reason="install the bench group")
    if limit is None:
        simple = library.SimpleQueue()

        async def put(value: Any) -> None:
            simple.put(value)  # It never waits, so tasks call it too.

        return Calls(simple.put, simple.green_get, put, simple.async_get)
    queue = library.Queue(limit)
    return Calls(queue.green_put, queue.green_get, queue.async_put, queue.async_get)


def standard(limit: int | None) -> Calls:
    queue: asyncio.Queue[Any] = asyncio.Queue(limit or 0)
    return Calls(queue.put_nowait, queue.get_nowait, queue.put, queue.get)


BETWEEN = {
    "aloy": aloy,
    "janus": two_sided("janus"),
    "culsans": two_sided("culsans"),
    "aiologic": aiologic,
}
WITHIN = {**BETWEEN, "asyncio.Queue": standard}

Race = Callable[[Calls, int], Coroutine[Any, Any, None]]


async def beside_a_thread(
    work: Callable[[], object], task: Coroutine[Any, Any, object]
) -> None:
    """Run a thread and a task until both have ended."""
    loop, ended = asyncio.get_running_loop(), asyncio.Event()

    def run() -> None:
        work()
        loop.call_soon_threadsafe(ended.set)

    thread = threading.Thread(target=run)
    thread.start()
    await task
    await ended.wait()
    thread.join()


def send_all(calls: Calls, count: int) -> None:
    send = calls.send
    for value in range(count):
        send(value)
    send(END)


def receive_all(calls: Calls, count: int) -> None:
    receive, total = calls.receive, 0
    while (value := receive()) is not END:
        total += value
    assert total == sum(range(count))


async def send_all_async(calls: Calls, count: int) -> None:
    send = calls.send_async
    for value in range(count):
        await send(value)
    await send(END)


async def receive_all_async(calls: Calls, count: int) -> None:
    receive, total = calls.receive_async, 0
    while (value := await receive()) is not END:
        total += value
    assert total == sum(range(count))


async def inward(calls: Calls, count: int) -> None:
    await beside_a_thread(
        lambda: send_all(calls, count), receive_all_async(calls, count)
    )


async def outward(calls: Calls, count: int) -> None:
    await beside_a_thread(
        lambda: receive_all(calls, count), send_all_async(calls, count)
    )


async def within(calls: Calls, count: int) -> None:
    sender = asyncio.create_task(send_all_async(calls, count))
    await receive_all_async(calls, count)
    await sender


# The limit, and how many values to send.
LIMITS = [(None, 20_000), (100, 10_000), (1, 1_000)]
STREAMS = [
    *[("in", inward, rival, *each) for each in LIMITS for rival in BETWEEN],
    *[("out", outward, rival, *each) for each in LIMITS for rival in BETWEEN],
    *[("within", within, rival, *each) for each in LIMITS for rival in WITHIN],
]


@pytest.mark.parametrize(("name", "race", "rival", "limit", "count"), STREAMS)
def test_stream(
    benchmark: Any, name: str, race: Race, rival: str, limit: int | None, count: int
) -> None:
    WITHIN[rival](limit)  # a rival that is missing skips here, not while timed
    held = "no limit" if limit is None else f"a limit of {limit}"
    benchmark.group = f"{name}, {held}, {count:,} values"
    benchmark.pedantic(lambda: asyncio.run(race(WITHIN[rival](limit), count)), **ROUNDS)


@pytest.mark.parametrize("rival", BETWEEN)
def test_answers(benchmark: Any, rival: str) -> None:
    make, count = BETWEEN[rival], 1_000
    make(None)

    async def race() -> None:
        asked, answered = make(None), make(None)

        def answer() -> None:
            while (value := asked.receive()) is not END:
                answered.send(value)

        async def ask() -> None:
            for value in range(count):
                await asked.send_async(value)
                assert await answered.receive_async() == value
            await asked.send_async(END)

        await beside_a_thread(answer, ask())

    benchmark.group = f"answers of a thread to a task, {count:,} values"
    benchmark.pedantic(lambda: asyncio.run(race()), **ROUNDS)
