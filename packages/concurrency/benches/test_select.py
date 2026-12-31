"""select against the one queue that threads share today for want of it.

    just bench concurrency

No library that works between threads, and that is kept up, has a select. So
a thread that serves several producers has them all put pairs of a name and a
value on one queue, and looks at the name.

- merge: three threads send, each on a channel of its own, to one thread that
  selects on the three. The rivals put pairs on one queue. There is no limit on
  what is waiting, or one of 100, on each channel or on the one queue.
- merge into a task: the same, but an asyncio task receives, with select_async.
  The rivals are the queues that join threads and tasks today.
- merge of tasks: three tasks send to a fourth, on one event loop. One rival is
  a single asyncio.Queue of pairs. The other is what asyncio has for several
  queues: a task that receives from each, and asyncio.wait.
- ready: one thread sends a value and receives it again, from one of several
  channels. It shows what each further source costs a select.

The gate is ``queue.Queue``: twice its speed in every merge of threads on Linux,
with the GIL and without it. The merges with tasks are reported whatever they
show.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from aloy.concurrency import CancelToken, Channel, select, select_async

# What each sender calls, and what the receiver calls for a source and a value.
Calls = tuple[list[Callable[[int], object]], Callable[[], tuple[Any, int]]]

SENDERS = 3
ROUNDS = {"rounds": 9, "warmup_rounds": 1}


def aloy(limit: int | None) -> Calls:
    channels: list[Channel[int]] = [Channel(limit) for _ in range(SENDERS)]
    return [channel.send for channel in channels], lambda: select(*channels)


def aloy_with_a_token(limit: int | None) -> Calls:
    channels: list[Channel[int]] = [Channel(limit) for _ in range(SENDERS)]
    stop = CancelToken()
    return [channel.send for channel in channels], lambda: select(*channels, stop)


def pairs(waiting: Any) -> Calls:
    def sender(name: str) -> Callable[[int], object]:
        return lambda value: waiting.put((name, value))

    return [sender(f"source {number}") for number in range(SENDERS)], waiting.get


RIVALS: dict[str, Callable[[int | None], Calls]] = {
    "aloy": aloy,
    "aloy, and a token": aloy_with_a_token,
    "queue.Queue": lambda limit: pairs(queue.Queue(limit or 0)),
    "queue.SimpleQueue": lambda _: pairs(queue.SimpleQueue()),
}


def merge(make: Callable[[], Calls], each: int) -> None:
    sends, receive = make()

    def sender(send: Callable[[int], object]) -> None:
        for value in range(each):
            send(value)

    threads = [threading.Thread(target=sender, args=(send,)) for send in sends]
    for thread in threads:
        thread.start()
    total = 0
    for _ in range(SENDERS * each):
        source, value = receive()
        assert source is not None
        total += value
    for thread in threads:
        thread.join()
    assert total == SENDERS * sum(range(each))


@pytest.mark.parametrize("rival", RIVALS)
@pytest.mark.parametrize(("limit", "each"), [(None, 20_000), (100, 7_000)])
def test_merge(benchmark: Any, limit: int | None, each: int, rival: str) -> None:
    if limit is not None and rival == "queue.SimpleQueue":
        pytest.skip("it takes no limit")
    held = "no limit" if limit is None else f"a limit of {limit}"
    benchmark.group = f"merge, {held}, 3 to 1, {SENDERS * each:,} values"
    benchmark.pedantic(merge, args=(lambda: RIVALS[rival](limit), each), **ROUNDS)


# What each sender calls, and what the task that receives awaits.
AsyncCalls = tuple[list[Callable[[int], Any]], Callable[[], Awaitable[tuple[Any, int]]]]


def aloy_into_a_task(limit: int | None) -> AsyncCalls:
    channels: list[Channel[int]] = [Channel(limit) for _ in range(SENDERS)]
    return [channel.send for channel in channels], lambda: select_async(*channels)


def aloy_of_tasks(limit: int | None) -> AsyncCalls:
    channels: list[Channel[int]] = [Channel(limit) for _ in range(SENDERS)]
    return [channel.send_async for channel in channels], lambda: select_async(*channels)


def two_sided(name: str) -> Callable[[int | None], AsyncCalls]:
    """Janus and culsans share their names for everything used here."""

    def make(limit: int | None) -> AsyncCalls:
        library = pytest.importorskip(name, reason="install the bench group")
        waiting = library.Queue(limit or 0)
        return pairs(waiting.sync_q)[0], waiting.async_q.get

    return make


def one_asyncio_queue(limit: int | None) -> AsyncCalls:
    waiting: asyncio.Queue[tuple[str, int]] = asyncio.Queue(limit or 0)
    return pairs(waiting)[0], waiting.get


def asyncio_wait(limit: int | None) -> AsyncCalls:
    queues: list[asyncio.Queue[int]] = [
        asyncio.Queue(limit or 0) for _ in range(SENDERS)
    ]
    receivers: dict[asyncio.Task[int], asyncio.Queue[int]] = {}
    ready: deque[tuple[Any, int]] = deque()

    def receive_from(source: asyncio.Queue[int]) -> None:
        receivers[asyncio.create_task(source.get())] = source

    async def receive() -> tuple[Any, int]:
        if not receivers:
            for source in queues:
                receive_from(source)
        while not ready:
            done, _ = await asyncio.wait(receivers, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                source = receivers.pop(task)
                ready.append((source, task.result()))
                receive_from(source)
        return ready.popleft()

    return [source.put for source in queues], receive


INTO_A_TASK: dict[str, Callable[[int | None], AsyncCalls]] = {
    "aloy": aloy_into_a_task,
    "janus": two_sided("janus"),
    "culsans": two_sided("culsans"),
}
OF_TASKS: dict[str, Callable[[int | None], AsyncCalls]] = {
    "aloy": aloy_of_tasks,
    "asyncio.Queue": one_asyncio_queue,
    "asyncio.wait": asyncio_wait,
}


async def receive_all(
    receive: Callable[[], Awaitable[tuple[Any, int]]], each: int
) -> None:
    total = 0
    for _ in range(SENDERS * each):
        source, value = await receive()
        assert source is not None
        total += value
    assert total == SENDERS * sum(range(each))


async def merge_into_a_task(calls: AsyncCalls, each: int) -> None:
    sends, receive = calls

    def sender(send: Callable[[int], object]) -> None:
        for value in range(each):
            send(value)

    threads = [threading.Thread(target=sender, args=(send,)) for send in sends]
    for thread in threads:
        thread.start()
    await receive_all(receive, each)
    for thread in threads:
        thread.join()


async def merge_of_tasks(calls: AsyncCalls, each: int) -> None:
    sends, receive = calls

    async def sender(send: Callable[[int], Awaitable[object]]) -> None:
        for value in range(each):
            await send(value)

    senders = [asyncio.create_task(sender(send)) for send in sends]
    await receive_all(receive, each)
    await asyncio.gather(*senders)


ASYNC_MERGES = [
    *[("into a task", merge_into_a_task, INTO_A_TASK, rival) for rival in INTO_A_TASK],
    *[("of tasks", merge_of_tasks, OF_TASKS, rival) for rival in OF_TASKS],
]


@pytest.mark.parametrize(("name", "race", "rivals", "rival"), ASYNC_MERGES)
@pytest.mark.parametrize(("limit", "each"), [(None, 5_000), (100, 3_000)])
def test_merge_async(
    benchmark: Any,
    limit: int | None,
    each: int,
    name: str,
    race: Any,
    rivals: Any,
    rival: str,
) -> None:
    rivals[rival](limit)  # a rival that is missing skips here, not while timed
    held = "no limit" if limit is None else f"a limit of {limit}"
    benchmark.group = f"merge {name}, {held}, 3 to 1, {SENDERS * each:,} values"
    benchmark.pedantic(lambda: asyncio.run(race(rivals[rival](limit), each)), **ROUNDS)


@pytest.mark.parametrize("sources", [1, 3, 10, 30])
def test_ready(benchmark: Any, sources: int) -> None:
    channels: list[Channel[int]] = [Channel() for _ in range(sources)]
    send = channels[sources // 2].send

    def pass_values() -> None:
        for value in range(10_000):
            send(value)
            assert select(*channels)[1] == value

    benchmark.group = "ready, 10,000 values"
    benchmark.pedantic(pass_values, **ROUNDS)
