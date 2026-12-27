"""select against the one queue that threads share today for want of it.

    just bench concurrency

No library that works between threads, and that is kept up, has a select. So
a thread that serves several producers has them all put pairs of a name and a
value on one queue, and looks at the name.

- merge: three threads send, each on a channel of its own, to one thread that
  selects on the three. The rivals put pairs on one queue. There is no limit on
  what is waiting, or one of 100, on each channel or on the one queue.
- ready: one thread sends a value and receives it again, from one of several
  channels. It shows what each further source costs a select.

The gate is ``queue.Queue``: twice its speed in every merge on Linux, with the
GIL and without it.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import Any

import pytest

from aloy.concurrency import CancelToken, Channel, select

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
