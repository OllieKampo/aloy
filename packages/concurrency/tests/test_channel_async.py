"""Channel from asyncio tasks: both ways, waits, cancelling, event loops."""

import asyncio
import contextlib
import contextvars
import gc
import random
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Coroutine
from itertools import count, islice
from typing import Any

import pytest

from aloy.concurrency import Channel, ChannelClosed, tick

from .tasks import (
    Interrupted,
    asleep,
    in_a_loop_of_its_own,
    interrupt,
    on_asyncio,
    on_each_loop,
    turns,
    woken,
)
from .threads import LONG, finish, start, still_waits

type Run = Callable[[Coroutine[Any, Any, object]], None]

# Python can only warn of an error in a task that it throws away.
pytestmark = pytest.mark.filterwarnings("error")


# Both ways between threads and tasks.


@on_each_loop
@pytest.mark.parametrize("capacity", [None, 1, 10])
def test_one_channel_carries_values_into_an_event_loop_and_out(
    run: Run, capacity: int | None
) -> None:
    inward: Channel[int] = Channel(capacity)
    outward: Channel[int] = Channel(capacity)
    received: list[int] = []

    def send() -> None:
        for value in range(2000):
            inward.send(value)
        inward.close()

    async def main() -> None:
        async for value in inward:
            await outward.send_async(value * 2)
        outward.close()

    threads = start(send, lambda: received.extend(outward))
    run(main())
    finish(threads)
    assert received == [value * 2 for value in range(2000)]


def test_tasks_of_two_event_loops_share_a_channel() -> None:
    asked: Channel[int] = Channel(capacity=1)
    answered: Channel[int] = Channel(capacity=1)

    async def answer() -> None:
        async for value in asked:
            await answered.send_async(-value)

    async def ask() -> None:
        for value in range(500):
            await asked.send_async(value)
            assert await answered.receive_async() == -value
        asked.close()

    other = in_a_loop_of_its_own(answer)
    on_asyncio(ask())
    finish([other])


def test_receive_many_waits_for_one_value_and_never_for_a_batch() -> None:
    async def main() -> None:
        channel: Channel[int] = Channel()
        [receiver] = await asleep(channel.receive_many_async(3))
        channel.send(0)
        assert await receiver == [0]
        for value in range(5):
            channel.send(value)
        assert await channel.receive_many_async(3) == [0, 1, 2]
        assert await channel.receive_many_async(3, timeout=0) == [3, 4]

    on_asyncio(main())


# Waiting.


@on_each_loop
def test_a_task_waits_while_others_run(run: Run) -> None:
    async def main() -> None:
        empty: Channel[int] = Channel()
        full: Channel[int] = Channel(capacity=1)
        full.send(1, timeout=0)
        receiver, sender = await asleep(empty.receive_async(), full.send_async(2))
        await turns(20)
        assert not receiver.done()
        assert not sender.done()
        assert full.receive_many(5, timeout=0) == [1]
        empty.send(3)
        assert await receiver == 3
        await sender
        assert full.receive_many(5, timeout=0) == [2]

    run(main())


@on_each_loop
def test_closing_ends_every_wait(run: Run) -> None:
    async def loop_over(channel: Channel[int]) -> str:
        async for _ in channel:
            pass
        return "ended"

    async def main() -> None:
        empty: Channel[int] = Channel()
        full: Channel[int] = Channel(capacity=1)
        full.send(1, timeout=0)
        *raising, looping = await asleep(
            empty.receive_async(),
            empty.receive_many_async(2),
            full.send_async(2),
            loop_over(empty),
        )
        threading.Thread(target=empty.close).start()
        full.close()
        for task in raising:
            with pytest.raises(ChannelClosed):
                await task
        assert await looping == "ended"
        # What was sent before can still be received.
        assert await full.receive_async() == 1
        with pytest.raises(ChannelClosed, match="closed and empty"):
            await full.receive_async()
        with pytest.raises(ChannelClosed, match="takes no more"):
            await full.send_async(3)

    run(main())


@on_each_loop
@pytest.mark.parametrize("timeout", [0, 0.01])
def test_a_wait_that_times_out_has_moved_nothing(run: Run, timeout: float) -> None:
    async def main() -> None:
        channel: Channel[int] = Channel(capacity=1)
        with pytest.raises(TimeoutError, match=f"no value within timeout={timeout}"):
            await channel.receive_async(timeout=timeout)
        with pytest.raises(TimeoutError, match="no value within"):
            await channel.receive_many_async(5, timeout=timeout)
        channel.send(1, timeout=0)
        with pytest.raises(TimeoutError, match="capacity of 1 is taken up"):
            await channel.send_async(2, timeout=timeout)
        assert channel.receive_many(5, timeout=0) == [1]

    run(main())


def test_a_timeout_counts_from_the_call_however_often_it_is_woken() -> None:
    async def main() -> None:
        channel: Channel[int] = Channel()

        async def tease() -> None:
            while True:  # The value is gone before the task that waits can run.
                channel.send(1)
                channel.receive(timeout=0)
                await asyncio.sleep(0.001)

        teasing = asyncio.create_task(tease())
        began = time.perf_counter()
        with pytest.raises(TimeoutError):
            await channel.receive_async(timeout=0.05)
        assert time.perf_counter() - began >= 0.03
        teasing.cancel()

    on_asyncio(main())


def test_a_timeout_of_zero_never_lets_another_task_run() -> None:
    async def main() -> None:
        channel: Channel[int] = Channel(capacity=1)
        ran = asyncio.create_task(asyncio.sleep(0))
        end = time.perf_counter() + 0.03
        while time.perf_counter() < end:
            await channel.send_async(1, timeout=0)
            assert await channel.receive_async(timeout=0) == 1
            with pytest.raises(TimeoutError):
                await channel.receive_many_async(1, timeout=0)
        assert not ran.done()
        await ran

    on_asyncio(main())


@pytest.mark.parametrize(("work", "count"), [(0.001, 200), (0.011, 20)])
def test_a_task_that_never_has_to_wait_lets_others_run(work: float, count: int) -> None:
    async def main() -> None:
        channel: Channel[int] = Channel()
        ran_at: list[int] = []

        async def other() -> None:
            while True:
                await asyncio.sleep(0)
                ran_at.append(len(channel))

        beside = asyncio.create_task(other())
        for value in range(count):
            await channel.send_async(value)
        while len(channel) > 1:
            await channel.receive_async()
            time.sleep(work)
        beside.cancel()
        # While some 200 ms went by, it had a turn at least every 40.
        turns_had = len([left for left in ran_at if left < count])
        assert turns_had >= 5

    on_asyncio(main())


# Cancelling.


@on_each_loop
def test_a_receiver_that_is_cancelled_has_taken_nothing(run: Run) -> None:
    async def main() -> None:
        channel: Channel[int] = Channel()
        receivers = await asleep(*[channel.receive_async() for _ in range(4)])
        receivers[0].cancel("enough")
        channel.send(1)  # This wakes the second, which is cancelled before it runs.
        receivers[1].cancel()
        assert await receivers[2] == 1
        with pytest.raises(asyncio.CancelledError):
            await receivers[1]
        with pytest.raises(asyncio.CancelledError, match="enough"):
            await receivers[0]
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await channel.receive_async()
        channel.send(2)
        assert await receivers[3] == 2
        assert len(channel) == 0

    run(main())


@on_each_loop
def test_a_sender_that_is_cancelled_has_sent_nothing(run: Run) -> None:
    async def main() -> None:
        channel: Channel[int] = Channel(capacity=1)
        channel.send(0, timeout=0)
        senders = await asleep(*[channel.send_async(value) for value in (1, 2, 3)])
        senders[0].cancel()
        assert channel.receive(timeout=0) == 0  # This wakes the second.
        senders[1].cancel()
        await senders[2]
        assert channel.receive_many(5, timeout=0) == [3]
        for task in senders[:2]:
            with pytest.raises(asyncio.CancelledError):
                await task

    run(main())


def test_a_task_that_gives_way_can_be_cancelled_and_has_taken_nothing() -> None:
    async def main() -> None:
        channel: Channel[int] = Channel()
        for value in range(100):
            channel.send(value)
        received = []

        async def receive() -> None:
            while True:
                received.append(await channel.receive_async())
                time.sleep(0.001)

        receiver = asyncio.create_task(receive())
        await asyncio.sleep(0)
        assert 0 < len(received) < 100  # It gave way, with values left.
        receiver.cancel()
        with pytest.raises(asyncio.CancelledError):
            await receiver
        assert received == list(range(len(received)))
        assert len(channel) == 100 - len(received)

    on_asyncio(main())


# Event loops.


def test_a_loop_that_has_closed_passes_its_wake_up_on() -> None:
    channel: Channel[int] = Channel()
    loop = asyncio.new_event_loop()
    left = loop.create_task(channel.receive_async())
    loop.run_until_complete(turns())
    received: list[int] = []
    [receiver] = start(lambda: received.append(channel.receive()))
    assert still_waits(receiver)
    loop.close()
    channel.send(1)
    finish([receiver])
    assert received == [1]
    # The task was thrown away, and says so unless it is told not to.
    left._log_destroy_pending = False


def test_a_loop_that_stands_still_holds_nobody_up_and_may_go_on() -> None:
    channel: Channel[int] = Channel()
    loop = asyncio.new_event_loop()
    task = loop.create_task(channel.receive_async())
    loop.run_until_complete(turns())
    received: list[int] = []
    [receiver] = start(lambda: received.append(channel.receive()))
    assert still_waits(receiver)
    channel.send(1)  # The task is first in line, and its loop is not running.
    finish([receiver])
    assert received == [1]
    channel.send(2)
    assert loop.run_until_complete(task) == 2
    loop.close()


def test_the_calls_need_an_asyncio_event_loop() -> None:
    channel: Channel[int] = Channel()
    channel.send(1)
    with pytest.raises(RuntimeError, match=r"asyncio event loop.* call receive\(\) on"):
        channel.receive_async().send(None)
    assert channel.receive() == 1


def test_it_works_in_debug_mode_and_with_eager_tasks() -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        loop.set_debug(True)
        loop.set_task_factory(asyncio.eager_task_factory)
        channel: Channel[int] = Channel()
        # An eager task runs up to its first wait as it is made.
        task = loop.create_task(channel.receive_async())
        assert "wait_for=<Pending: receive_async()>" in repr(task)
        threading.Timer(0.01, channel.send, (1,)).start()
        assert await task == 1
        ready = loop.create_task(channel.send_async(2))
        assert ready.done()
        assert await channel.receive_async() == 2

    on_asyncio(main())


@on_each_loop
def test_a_task_that_is_woken_has_its_own_context(run: Run) -> None:
    name = contextvars.ContextVar[str]("name")
    channel: Channel[int] = Channel()

    async def receive(own: str) -> str:
        name.set(own)
        await channel.receive_async(timeout=LONG)
        return name.get()

    async def main() -> None:
        tasks = await asleep(receive("a"), receive("b"))
        threads = start(lambda: channel.send(1), lambda: channel.send(2))
        assert [await task for task in tasks] == ["a", "b"]
        finish(threads)

    run(main())


# Memory.


class Item:
    channel: Channel[int]


@on_each_loop
def test_a_waiting_task_lives_as_long_as_its_channel(run: Run) -> None:
    async def main() -> None:
        channel: Channel[int] = Channel()
        results: Channel[int] = Channel()

        async def double(values: Channel[int]) -> None:
            item = Item()
            items.append(weakref.ref(item))
            async for value in values:
                results.send(value * 2)

        items: list[weakref.ref[Item]] = []
        # Nobody keeps these tasks, and asyncio does not either.
        for _ in range(3):
            asyncio.create_task(double(channel))  # noqa: RUF006
        await turns()
        gc.collect()
        for value in range(3):
            channel.send(value)
        assert sorted([await results.receive_async() for _ in range(3)]) == [0, 2, 4]
        await turns()
        asyncio.get_running_loop().set_exception_handler(lambda *_: None)
        # Nor can anybody reach them now, so they go with the channel.
        gone = weakref.ref(channel)
        del channel
        await turns()
        gc.collect()
        assert gone() is None
        assert [item() for item in items] == [None] * 3

    run(main())


def test_a_wait_that_is_over_leaves_nothing_behind() -> None:
    async def main() -> None:
        channel: Channel[Item] = Channel(capacity=1)

        async def fail(waiting: Coroutine[Any, Any, object]) -> None:
            with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                await waiting

        item = Item()
        channel.send(item, timeout=0)
        await fail(channel.send_async(Item(), timeout=0.001))
        [sender] = await asleep(fail(channel.send_async(item)))
        sender.cancel()
        await sender
        assert channel.receive(timeout=0) is item
        tasks = await asleep(*[fail(channel.receive_async(timeout=0.001))] * 1)
        [receiver] = await asleep(channel.receive_async())
        await tasks[0]
        await channel.send_async(item)
        assert await receiver is item
        dead = [weakref.ref(item), weakref.ref(receiver), weakref.ref(sender)]
        del item, receiver, sender, tasks
        await turns()
        gc.collect()
        assert [ref() for ref in dead] == [None] * 3

    on_asyncio(main())


EXITS_WHILE_A_TASK_WAITS = """
import asyncio, threading
from aloy.concurrency import Channel

channel, ready = Channel(), threading.Event()

async def wait():
    receivers = [asyncio.create_task(channel.receive_async()) for _ in range(9)]
    await asyncio.sleep(0)
    ready.set()
    async for value in channel:
        pass

def feed():
    while True:
        channel.send(None)

threading.Thread(target=lambda: asyncio.run(wait()), daemon=True).start()
ready.wait()
threading.Thread(target=feed, daemon=True).start()
"""


def test_a_program_exits_cleanly_while_tasks_wait_on_a_daemon_thread() -> None:
    for _ in range(3):
        result = subprocess.run(
            [sys.executable, "-c", EXITS_WHILE_A_TASK_WAITS],
            capture_output=True,
            text=True,
            timeout=LONG,
        )
        assert (result.returncode, result.stderr) == (0, "")


RUNS_A_LOOP_AT_EXIT = """
import atexit

def flush():
    import asyncio
    from aloy.concurrency import Channel

    async def main():
        channel = Channel()
        asyncio.get_running_loop().call_later(0.01, channel.send, "flushed")
        print(await channel.receive_async(timeout=10))

    asyncio.run(main())

# It runs after the package's own handler, which is registered later.
atexit.register(flush)
import aloy.concurrency
"""


def test_an_exit_handler_can_run_an_event_loop() -> None:
    result = subprocess.run(
        [sys.executable, "-c", RUNS_A_LOOP_AT_EXIT],
        capture_output=True,
        text=True,
        timeout=LONG,
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "flushed\n", "")


# Many at once.


@on_each_loop
@pytest.mark.parametrize("capacity", [None, 1, 10])
def test_threads_and_tasks_whose_waits_are_cut_short_lose_and_repeat_nothing(
    run: Run, capacity: int | None
) -> None:
    each = 300
    channel: Channel[int] = Channel(capacity)
    received: list[int] = []
    senders_left = threading.Semaphore(0)

    async def receive(chance: random.Random) -> None:
        while True:
            limit = chance.random() * 3e-4
            with contextlib.suppress(TimeoutError):
                try:
                    match chance.randrange(4):
                        case 0:
                            value = await channel.receive_async(timeout=limit)
                        case 1:
                            async with asyncio.timeout(limit):
                                value = await channel.receive_async()
                        case 2:
                            several = channel.receive_many_async(3, timeout=limit)
                            received.extend(await several)
                            continue
                        case _:
                            value = await channel.receive_async()
                except ChannelClosed:
                    return
                received.append(value)

    async def send(first: int, chance: random.Random) -> None:
        for value in range(first, first + each):
            while True:
                limit = chance.random() * 3e-4
                with contextlib.suppress(TimeoutError):
                    if chance.random() < 0.5:
                        await channel.send_async(value, timeout=limit)
                    else:
                        async with asyncio.timeout(limit):
                            await channel.send_async(value)
                    break
        senders_left.release()

    async def main(first: int) -> None:
        chance = random.Random(first)
        async with asyncio.TaskGroup() as group:
            for _ in range(3):
                group.create_task(receive(chance))
            for sender in range(2):
                group.create_task(send(first + sender * each, chance))

    def receive_on_a_thread() -> None:
        chance = random.Random(1)
        while True:
            try:
                received.append(channel.receive(timeout=chance.random() * 3e-4))
            except TimeoutError:
                pass
            except ChannelClosed:
                return

    def send_on_a_thread() -> None:
        for value in range(4 * each, 5 * each):
            channel.send(value)
        senders_left.release()

    def close() -> None:
        for _ in range(5):
            senders_left.acquire()
        channel.close()

    threads = start(receive_on_a_thread, send_on_a_thread, close)
    threads.append(in_a_loop_of_its_own(lambda: main(2 * each)))
    run(main(0))
    finish(threads)
    assert sorted(received) == list(range(5 * each))


# Waking a task runs asyncio's Python code, where a signal's handler can raise.


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no interval timer")
def test_a_receive_that_is_interrupted_as_it_wakes_a_task_loses_nothing() -> None:
    channel: Channel[int] = Channel(capacity=1)
    numbers = count()
    received: list[int] = []
    enough = threading.Event()

    async def send() -> None:
        while not enough.is_set():
            await channel.send_async(next(numbers))
        channel.close()

    sender = in_a_loop_of_its_own(send)
    # This loop runs no Python code between two calls.
    interrupt(lambda: received.extend(channel))
    enough.set()
    with pytest.raises(ChannelClosed):
        while True:
            received.append(channel.receive(timeout=LONG))
    finish([sender])
    assert received == list(range(next(numbers)))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no interval timer")
def test_a_send_that_is_interrupted_as_it_wakes_a_task_loses_nothing() -> None:
    channel: Channel[int] = Channel()
    numbers = count()
    received: list[int] = []

    async def receive() -> None:
        async for value in channel:
            received.append(value)

    def send() -> None:
        while True:
            # The task has taken them all and sleeps, so the next wakes it.
            if not len(channel):
                deque(map(channel.send, islice(numbers, 5)), maxlen=0)
            time.sleep(0)

    receiver = in_a_loop_of_its_own(receive)
    interruptions = interrupt(send)
    # If a wake-up was lost, the task sleeps on beside these.
    until = time.monotonic() + LONG
    while len(channel):
        assert time.monotonic() < until
        time.sleep(0.001)
    channel.close()
    finish([receiver])
    # A send that was interrupted may or may not have sent its value.
    assert received == sorted(set(received))
    assert len(received) >= next(numbers) - interruptions


# A signal's handler can raise anywhere in asyncio's own Python code. These have
# it raise where that would leave a task asleep.


def test_a_task_that_is_interrupted_as_it_looks_again_passes_its_wake_up_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancel = asyncio.TimerHandle.cancel
    errors: list[Interrupted] = []

    def interrupted(timer: asyncio.TimerHandle) -> None:
        if errors:
            raise errors.pop()
        cancel(timer)

    async def main() -> None:
        channel: Channel[int] = Channel()
        # One by one, since the first may give way, and be second in line then.
        [first] = await asleep(channel.receive_async(timeout=LONG))
        [second] = await asleep(channel.receive_async())
        errors.append(Interrupted())
        channel.send(1)
        assert await second == 1
        with pytest.raises(Interrupted):
            await first

    monkeypatch.setattr(asyncio.TimerHandle, "cancel", interrupted)
    on_asyncio(main())


@pytest.mark.parametrize("waits", [lambda: Channel(), lambda: tick(LONG)])
def test_a_task_that_is_interrupted_as_it_falls_asleep_is_told(
    waits: Callable[[], Channel[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*_: object, **__: object) -> None:
        raise Interrupted

    async def main() -> None:
        with monkeypatch.context() as patched:
            patched.setattr(asyncio.get_running_loop(), "call_later", interrupted)
            task = asyncio.create_task(waits().receive_async(timeout=LONG))
            await turns()
        assert task.done()
        with pytest.raises(Interrupted):
            await task

    on_asyncio(main())


def test_a_thread_and_a_task_that_answer_each_other_never_stall() -> None:
    asked: Channel[int] = Channel()
    answered: Channel[int] = Channel()

    def answer() -> None:
        for value in asked:
            answered.send(value)

    async def main() -> None:
        for value in range(3000):
            asked.send(value)
            assert await answered.receive_async() == value
        asked.close()

    threads = start(answer)
    on_asyncio(main())
    finish(threads)


def test_a_wake_up_from_another_thread_ends_an_idle_loops_sleep() -> None:
    async def main() -> None:
        channel: Channel[int] = Channel()
        received: list[int] = []

        async def receive() -> None:
            async for value in channel:
                received.append(value)

        receiver = asyncio.create_task(receive())
        for value in range(5):
            threading.Timer(0.005, channel.send, (value,)).start()
            await woken(lambda value=value: len(received) == value + 1)
        channel.close()
        await receiver

    on_asyncio(main())
