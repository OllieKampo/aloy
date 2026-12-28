"""select_async, and ticks and CancelToken from asyncio tasks."""

import asyncio
import contextlib
import gc
import random
import signal
import sys
import threading
import time
import weakref
from collections.abc import Callable, Coroutine
from itertools import repeat
from typing import Any

import pytest

from aloy.concurrency import (
    CancelToken,
    Channel,
    ChannelClosed,
    select,
    select_async,
    tick,
)

from .tasks import (
    asleep,
    in_a_loop_of_its_own,
    interrupting,
    on_asyncio,
    on_each_loop,
    send_ctrl_c,
    turns,
    until_interrupted_often,
)
from .test_tick import intervals_between
from .threads import LONG, finish, start, still_waits

type Run = Callable[[Coroutine[Any, Any, object]], None]

# Python can only warn of an error in a task that it throws away.
pytestmark = pytest.mark.filterwarnings("error")


# CancelToken.


@on_each_loop
def test_cancelling_wakes_every_task_and_thread(run: Run) -> None:
    stop = CancelToken()
    answers: list[bool] = []

    async def wait(timeout: float | None) -> None:
        answers.append(await stop.wait_async(timeout))

    async def main() -> None:
        tasks = await asleep(wait(None), wait(None), wait(LONG))
        threads = start(lambda: answers.append(stop.wait()))
        threads.append(in_a_loop_of_its_own(lambda: wait(None)))
        assert all([still_waits(thread) for thread in threads])
        threads += start(stop.cancel)
        await asyncio.gather(*tasks)
        finish(threads)
        assert answers == [True] * 5
        # A set token has no need to wait, so nothing else runs.
        beside = asyncio.create_task(asyncio.sleep(0))
        assert await stop.wait_async()
        assert await stop.wait_async(0)
        assert not beside.done()
        await beside

    run(main())


@on_each_loop
def test_a_task_has_an_answer_at_the_timeout_and_at_the_deadline(run: Run) -> None:
    async def main() -> None:
        token = CancelToken(timeout=0.05)
        began = time.perf_counter()
        assert await token.wait_async(0) is False
        assert await token.wait_async(0.001) is False
        assert await token.wait_async(timeout=LONG) is True
        assert time.perf_counter() - began >= 0.0499
        with pytest.raises(ValueError, match="timeout must be from 0 to 1e9"):
            await token.wait_async(-1)

    run(main())


# Ticks.


@on_each_loop
def test_ticks_reach_a_task_at_a_fixed_rate(run: Run) -> None:
    async def main() -> None:
        began = time.monotonic()
        heartbeat = tick(0.02)
        times = [await heartbeat.receive_async()]
        async for due in heartbeat:
            times.append(due)
            if len(times) == 5:
                break
        # None comes early, by a clock that can move in steps of 16 ms.
        step = time.get_clock_info("monotonic").resolution
        assert times[-1] <= time.monotonic() + step
        assert times[0] >= began + 0.02
        counts = [intervals_between(times[0], due, 0.02) for due in times]
        assert counts == sorted(set(counts))
        await asyncio.sleep(0.1)
        [late] = await heartbeat.receive_many_async(10)
        assert intervals_between(times[-1], late, 0.02) >= 4

    run(main())


def test_a_tick_goes_to_one_of_the_tasks_and_threads_that_wait() -> None:
    heartbeat = tick(0.002)
    received: list[float] = []

    async def receive() -> None:
        async for due in heartbeat:
            received.append(due)

    async def main() -> None:
        async with asyncio.TaskGroup() as group:
            for _ in range(3):
                group.create_task(receive())
            await asyncio.sleep(0.05)
            heartbeat.close()

    threads = start(lambda: received.extend(heartbeat))
    threads.append(in_a_loop_of_its_own(receive))
    on_asyncio(main())
    finish(threads)
    assert len(received) == len(set(received)) > 1


@on_each_loop
def test_a_tick_that_is_not_due_or_is_closed_ends_a_tasks_wait(run: Run) -> None:
    async def main() -> None:
        heartbeat = tick(60)
        with pytest.raises(TimeoutError, match="no tick was due within timeout=0 sec"):
            await heartbeat.receive_async(timeout=0)
        with pytest.raises(TimeoutError, match=r"within timeout=0\.001 seconds"):
            await heartbeat.receive_many_async(2, timeout=0.001)
        with pytest.raises(ValueError, match="limit must be at least 1"):
            await heartbeat.receive_many_async(0)
        with pytest.raises(TypeError, match="a tick cannot be sent to"):
            await heartbeat.send_async(1.0)
        tasks = await asleep(heartbeat.receive_async(), heartbeat.receive_many_async(2))
        threading.Thread(target=heartbeat.close).start()
        for task in tasks:
            with pytest.raises(ChannelClosed, match="the tick is closed"):
                await task
        assert [due async for due in heartbeat] == []

    run(main())


# select_async.


@on_each_loop
def test_one_task_serves_threads_a_timer_and_a_stop_signal(run: Run) -> None:
    commands: Channel[str] = Channel()
    replies: Channel[str] = Channel()
    stop = CancelToken()

    async def serve() -> int:
        heartbeat, beats = tick(0.005), 0
        while True:
            source, value = await select_async(commands, heartbeat, stop)
            if source is stop:
                assert value is None
                return beats
            if source is commands:
                replies.send(value.upper())
            else:
                assert source is heartbeat
                beats += 1

    def ask() -> None:
        for command in ("start", "load"):
            commands.send(command)
            assert replies.receive(timeout=LONG) == command.upper()
            time.sleep(0.03)
        stop.cancel()

    async def main() -> None:
        assert await serve() > 0

    threads = start(ask)
    run(main())
    finish(threads)


def test_it_chooses_as_select_does() -> None:
    async def main() -> None:
        busy: Channel[int] = Channel()
        quiet: Channel[int] = Channel()
        stop = CancelToken()
        for value in range(6):
            busy.send(value)
        quiet.send(100)
        quiet.send(101)
        # They share the order of choices, whichever of them is called.
        chosen = []
        for _ in range(3):
            chosen.append(select(busy, quiet, stop, timeout=0)[1])
            chosen.append((await select_async(busy, quiet, stop))[1])
        assert chosen == [0, 100, 1, 101, 2, 3]
        # The same channel can be given twice.
        assert await select_async(busy, busy) == (busy, 4)
        stop.cancel()
        assert await select_async(busy, stop) == (stop, None)
        assert len(busy) == 1

    on_asyncio(main())


@on_each_loop
@pytest.mark.parametrize("which", range(5))
def test_a_task_wakes_for_whatever_comes_first(run: Run, which: int) -> None:
    async def main() -> None:
        first: Channel[int] = Channel()
        second: Channel[int] = Channel(capacity=1)
        stop = CancelToken(timeout=0.02 if which == 3 else None)
        heartbeat = tick(0.02 if which == 4 else LONG)
        [task] = await asleep(select_async(first, second, heartbeat, stop))
        await turns(20)
        assert not task.done()
        come: Callable[[], object] = [
            lambda: first.send(1),
            lambda: second.send(1),
            stop.cancel,
            lambda: None,
            lambda: None,
        ][which]
        threading.Thread(target=come).start()
        source, value = await task
        assert source is [first, second, stop, stop, heartbeat][which]
        if which == 4:
            assert value <= time.monotonic() + 0.02
        else:
            assert value == [1, 1, None, None][which]
        # It has left every line, or it would swallow the wake-up of another.
        others = await asleep(first.receive_async(), second.receive_async())
        first.send(2)
        second.send(3, timeout=0)
        assert await asyncio.gather(*others) == [2, 3]

    run(main())


@on_each_loop
@pytest.mark.parametrize("timeout", [0, 0.01])
def test_a_wait_that_times_out_has_taken_nothing(run: Run, timeout: float) -> None:
    async def main() -> None:
        channel: Channel[int] = Channel()
        with pytest.raises(TimeoutError, match=f"was ready within timeout={timeout}"):
            await select_async(channel, tick(LONG), CancelToken(), timeout=timeout)
        channel.send(1)
        assert await select_async(channel, timeout=timeout) == (channel, 1)

    run(main())


@on_each_loop
def test_a_task_that_is_cancelled_has_taken_nothing(run: Run) -> None:
    async def main() -> None:
        first: Channel[int] = Channel()
        second: Channel[int] = Channel()
        cancelled, other = await asleep(
            select_async(first, second), select_async(second, first)
        )
        first.send(1)  # This wakes the one that is cancelled before it runs.
        cancelled.cancel()
        assert await other == (first, 1)
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        second.send(2)
        assert second.receive(timeout=0) == 2

    run(main())


@on_each_loop
def test_closing_the_last_channel_ends_a_wait(run: Run) -> None:
    async def main() -> None:
        first: Channel[int] = Channel()
        second: Channel[int] = Channel()
        sources = (first, second, tick(LONG), CancelToken())
        [task] = await asleep(select_async(*sources))
        first.close()
        await turns()
        assert not task.done()
        threading.Thread(target=second.close).start()
        with pytest.raises(ChannelClosed, match=r"given to select_async\(\) is closed"):
            await task

    run(main())


def test_it_refuses_what_it_cannot_wait_on() -> None:
    async def main() -> None:
        channel: Any = Channel()
        channel.send(1)
        with pytest.raises(TypeError, match=r"select_async\(\) needs at least one"):
            await select_async()
        with pytest.raises(TypeError, match=r"unpack .*select_async\(\*channels\)"):
            await select_async([channel])  # type: ignore[call-overload]
        with pytest.raises(TypeError, match=r"^select_async\(\) waits on .*None"):
            await select_async(channel, None)  # type: ignore[call-overload]
        with pytest.raises(ValueError, match="timeout must be from 0 to 1e9 seconds"):
            await select_async(channel, timeout=-1)
        assert len(channel) == 1

    on_asyncio(main())
    channel: Channel[int] = Channel()
    with pytest.raises(RuntimeError, match=r"or call select\(\) on a plain thread"):
        select_async(channel).send(None)
    with pytest.raises(RuntimeError, match=r"or call wait\(\) on a plain thread"):
        CancelToken().wait_async().send(None)


# Memory.


class Item:
    pass


@on_each_loop
def test_a_waiting_task_lives_as_long_as_what_it_waits_on(run: Run) -> None:
    results: Channel[int] = Channel()
    items: list[weakref.ref[Item]] = []

    async def wait(number: int, waiting: Coroutine[Any, Any, object]) -> None:
        item = Item()
        items.append(weakref.ref(item))
        with contextlib.suppress(ChannelClosed):
            await waiting
        results.send(number)

    async def forgotten(*waits: Coroutine[Any, Any, object]) -> None:
        """Start tasks that nobody keeps. asyncio does not either."""
        items.clear()
        for number, waiting in enumerate(waits):
            asyncio.create_task(wait(number, waiting))  # noqa: RUF006
        await turns()

    async def main() -> None:
        first: Channel[int] = Channel()
        second: Channel[int] = Channel()
        heartbeat, stop = tick(LONG), CancelToken()
        await forgotten(
            stop.wait_async(), heartbeat.receive_async(), select_async(first, stop)
        )
        gc.collect()
        assert None not in [item() for item in items]
        heartbeat.close()
        stop.cancel()
        assert sorted([await results.receive_async() for _ in range(3)]) == [0, 1, 2]
        assert [item() for item in items] == [None] * 3

        # Nothing here has a time, since an event loop's timer keeps its task.
        stop = CancelToken()
        await forgotten(stop.wait_async(), select_async(first, second))
        asyncio.get_running_loop().set_exception_handler(lambda *_: None)
        gone = weakref.ref(stop)
        del stop, second
        gc.collect()
        # Either channel is enough to keep a task that waits on both.
        assert gone() is None
        assert [item() is None for item in items] == [True, False]
        del first
        gc.collect()
        assert [item() for item in items] == [None] * 2

    run(main())


# Signals.


@on_each_loop
@pytest.mark.parametrize("sends", [False, True])
def test_a_signals_handler_wakes_a_task(run: Run, sends: bool) -> None:
    # It runs on the event loop's own thread, while the loop sleeps.
    stop, commands = CancelToken(), Channel[str]()

    async def main() -> None:
        began = time.monotonic()
        threading.Timer(0.1, send_ctrl_c).start()
        source, value = await select_async(commands, stop)
        assert (source, value) == ((commands, "stop") if sends else (stop, None))
        # Not only once the test's own timer wakes the loop.
        assert time.monotonic() - began < LONG / 2

    def handler(*_: object) -> None:
        if sends:
            commands.send("stop")
        else:
            stop.cancel()

    before = signal.signal(signal.SIGINT, handler)
    try:
        run(main())
    finally:
        signal.signal(signal.SIGINT, before)


# Many at once.


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no interval timer")
def test_a_select_that_is_interrupted_as_it_wakes_a_task_loses_nothing() -> None:
    count = 3000
    never = CancelToken()

    def race() -> int:
        channel: Channel[int] = Channel(capacity=1)
        received: list[tuple[object, int]] = []

        async def send() -> None:
            for value in range(count):
                await channel.send_async(value)
            channel.close()

        def receive() -> None:
            # No Python code runs between two calls, so a value that is not here
            # is still in the channel.
            with contextlib.suppress(ChannelClosed):
                received.extend(map(select, repeat(channel), repeat(never)))

        sender = in_a_loop_of_its_own(send)
        interruptions = interrupting(receive)
        finish([sender])
        assert received == [(channel, value) for value in range(count)]
        return interruptions

    until_interrupted_often(race)


@on_each_loop
def test_threads_and_tasks_that_mix_every_wait_lose_and_repeat_nothing(
    run: Run,
) -> None:
    channels: list[Channel[tuple[int, int]]] = [Channel(), Channel(1), Channel(10)]
    senders, each = 6, 250
    heartbeat, never = tick(0.001), CancelToken()
    received: list[list[tuple[int, int]]] = []
    senders_left = threading.Semaphore(0)

    async def send(sender: int) -> None:
        waits = random.Random(sender)
        for number in range(each):
            while True:
                timeout = waits.choice([0, 1e-4, 1])
                with contextlib.suppress(TimeoutError):
                    channel = channels[sender % 3]
                    await channel.send_async((sender, number), timeout=timeout)
                    break
                await asyncio.sleep(0)
        senders_left.release()

    async def receive(seed: int) -> None:
        mine: list[tuple[int, int]] = []
        received.append(mine)
        waits = random.Random(seed)
        while not all(channel.closed and not len(channel) for channel in channels):
            group = waits.sample(channels, waits.randint(1, 3))
            extra = waits.choice([(), (heartbeat,), (never,)])
            # Long only if it waits on every channel, as in test_select.py.
            limit = LONG if len(group) == 3 else waits.random() * 1e-3
            with contextlib.suppress(TimeoutError, ChannelClosed):
                async with asyncio.timeout(waits.choice([limit, None])):
                    waiting = select_async(*group, *extra, timeout=limit)
                    source, value = await waiting
                if source is not heartbeat:
                    mine.append(value)
            await asyncio.sleep(0)

    def receive_on_a_thread() -> None:
        mine: list[tuple[int, int]] = []
        received.append(mine)
        with contextlib.suppress(ChannelClosed):
            while True:
                mine.append(select(*channels)[1])

    async def main(first: int) -> None:
        async with asyncio.TaskGroup() as group:
            for number in range(first, first + 3):
                group.create_task(send(number))
                group.create_task(receive(number))

    def close() -> None:
        for _ in range(senders):
            senders_left.acquire()
        for channel in channels:
            channel.close()

    threads = start(receive_on_a_thread, close)
    threads.append(in_a_loop_of_its_own(lambda: main(3)))
    run(main(0))
    finish(threads)
    everything = sorted(value for values in received for value in values)
    assert everything == [(s, number) for s in range(senders) for number in range(each)]
    for values in received:
        for sender in range(senders):
            numbers = [number for source, number in values if source == sender]
            assert numbers == sorted(numbers)
