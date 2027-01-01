"""Channel against the queues that threads use today.

    just bench concurrency

Every library passes the same values between the same threads, through the
same loop, so that only the queue differs. Each one's two calls are looked up
before the race, and the values are checked as they arrive.

- stream: threads send as fast as they can to threads that receive as fast as
  they can, with no limit on what is waiting, and with a limit of 100 and of 1.
  Without the GIL, up to 8 threads send and as many receive.
  At a limit of 1 almost every value makes one thread wait for the other.
  Each value is an ``int`` that the sender has just made, and that the receiver
  is the last to hold.
- kept: the stream with a limit of 100, one thread to one, of values that a
  list keeps. Without the GIL, Python makes a thread pay to drop the last
  reference to another's object, whatever the queue. This leaves that out.
- answers: one thread sends a value and waits for the answer of the other, over
  two queues.

The gate is ``queue.Queue``: twice its speed with no limit and with one of 100,
and no slower at a limit of 1 or with answers. It is to hold with the GIL and
without it, so run this on both builds of Python. ``queue.SimpleQueue`` has no
limit and cannot be closed. aiologic's two queues, like a channel, are for
asyncio tasks as well. Both are reported whatever they show.
"""

from __future__ import annotations

import queue
import sys
import sysconfig
import threading
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from aloy.concurrency import Channel

Calls = tuple[Callable[[Any], object], Callable[[], Any]]

END = object()


def aloy(limit: int | None) -> Calls:
    channel: Channel[Any] = Channel(limit)
    return channel.send, channel.receive


def standard(limit: int | None) -> Calls:
    waiting: queue.Queue[Any] = queue.Queue(limit or 0)
    return waiting.put, waiting.get


def simple(limit: int | None) -> Calls:
    waiting: queue.SimpleQueue[Any] = queue.SimpleQueue()
    return waiting.put, waiting.get


def aiologic(limit: int | None) -> Calls:
    if sys.version_info >= (3, 15) and WITHOUT_THE_GIL:
        pytest.skip("aiologic 0.17.1 loses values here, and the race never ends")
    library = pytest.importorskip("aiologic", reason="install the bench group")
    if limit is None:
        waiting = library.SimpleQueue()
        return waiting.put, waiting.green_get
    waiting = library.Queue(limit)
    return waiting.green_put, waiting.green_get


RIVALS = {
    "aloy": aloy,
    "queue.Queue": standard,
    "queue.SimpleQueue": simple,
    "aiologic": aiologic,
}


def run(*targets: Callable[[], object]) -> None:
    threads = [threading.Thread(target=target) for target in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def stream(make: Callable[[], Calls], values: Sequence[int], pairs: int) -> None:
    send, receive = make()
    senders = threading.Barrier(pairs)
    received = []

    def sender() -> None:
        for value in values:
            send(value)
        if senders.wait() == 0:  # the last to finish ends every receiver
            for _ in range(pairs):
                send(END)

    def receiver() -> None:
        total = 0
        while (value := receive()) is not END:
            total += value
        received.append(total)

    run(*[sender] * pairs, *[receiver] * pairs)
    assert sum(received) == pairs * sum(values)


def answers(make: Callable[[], Calls], count: int) -> None:
    ask, asked = make()
    answer, answered = make()

    def asker() -> None:
        for value in range(count):
            ask(value)
            assert answered() == value
        ask(END)

    def answerer() -> None:
        while (value := asked()) is not END:
            answer(value)

    run(asker, answerer)


# With the GIL, more threads than a few take turns and show nothing new.
WITHOUT_THE_GIL = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
PAIRS = [1, 2, 4, 8] if WITHOUT_THE_GIL else [1, 4]
STREAMS = [
    # The limit, how many threads send and as many receive, and the values.
    *[(None, pairs, 50_000) for pairs in PAIRS],
    *[(100, pairs, 20_000) for pairs in PAIRS],
    (1, 1, 4_000),
]


@pytest.mark.parametrize("rival", RIVALS)
@pytest.mark.parametrize(("limit", "pairs", "count"), STREAMS)
def test_stream(
    benchmark: Any, limit: int | None, pairs: int, count: int, rival: str
) -> None:
    if limit is not None and rival == "queue.SimpleQueue":
        pytest.skip("it takes no limit")
    RIVALS[rival](limit)  # a rival that is missing skips here, not while timed
    held = "no limit" if limit is None else f"a limit of {limit}"
    benchmark.group = f"stream, {held}, {pairs} to {pairs}, {count:,} values"
    benchmark.pedantic(
        stream,
        args=(lambda: RIVALS[rival](limit), range(count // pairs), pairs),
        **ROUNDS,
    )


@pytest.mark.parametrize("rival", ["aloy", "queue.Queue", "aiologic"])
def test_kept(benchmark: Any, rival: str) -> None:
    RIVALS[rival](100)
    kept = list(range(20_000))
    benchmark.group = f"kept, a limit of 100, 1 to 1, {len(kept):,} values"
    benchmark.pedantic(stream, args=(lambda: RIVALS[rival](100), kept, 1), **ROUNDS)


@pytest.mark.parametrize("rival", RIVALS)
def test_answers(benchmark: Any, rival: str) -> None:
    RIVALS[rival](None)
    count = 4_000
    benchmark.group = f"answers, {count:,} values"
    benchmark.pedantic(answers, args=(lambda: RIVALS[rival](None), count), **ROUNDS)


ROUNDS = {"rounds": 9, "warmup_rounds": 1}
