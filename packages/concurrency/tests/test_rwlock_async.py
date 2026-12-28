"""RWLock in asyncio tasks, and between tasks and threads."""

import asyncio
import gc
import random
import signal
import threading
import time
import weakref
from collections.abc import AsyncIterator, Callable
from functools import partial
from typing import Any

import pytest

from aloy.concurrency import RWLock

from .tasks import (
    Interrupted,
    Main,
    asleep,
    in_a_loop_of_its_own,
    interrupt,
    on_asyncio,
    on_each_loop,
    turns,
)
from .threads import LONG, finish, start

type Run = Callable[[Main], None]

READ, WRITE = "read_async", "write_async"
SIDES = [READ, WRITE]


def is_free(lock: RWLock) -> bool:
    return repr(lock) == "<RWLock: free>"


async def enter(lock: RWLock, side: str, entered: list[str] | None = None) -> None:
    async with getattr(lock, side)():
        if entered is not None:
            entered.append(side)


# Who gets in.


@on_each_loop
def test_many_tasks_read_and_one_writes_alone(run: Run) -> None:
    async def main() -> None:
        lock, order = RWLock(), list[str]()
        together = asyncio.Barrier(3)

        async def read() -> None:
            async with lock.read_async():
                await together.wait()  # all of them have to be in at once
                order.append("read")

        async def write() -> None:
            async with lock.write_async():
                order.append("begin")
                await asyncio.sleep(0.001)
                order.append("end")

        async with lock.write_async():
            tasks = await asleep(write(), read(), read(), read(), write())
            assert repr(lock) == "<RWLock: held to write, 5 waiting>"
        await asyncio.gather(*tasks)
        # The readers that waited go first, and then one writer at a time.
        assert order == ["read"] * 3 + ["begin", "end"] * 2
        assert is_free(lock)

    run(main())


@on_each_loop
def test_tasks_and_threads_share_a_lock(run: Run) -> None:
    lock, pair, rounds = RWLock(), [0, 0], 200

    def write() -> None:
        for _ in range(rounds):
            with lock.write():
                pair[0] += 1
                time.sleep(0)  # let another thread run
                pair[1] += 1

    async def write_async() -> None:
        for _ in range(rounds):
            async with lock.write_async():
                pair[0] += 1
                await asyncio.sleep(0)
                pair[1] += 1

    def read() -> None:
        for _ in range(rounds):
            with lock.read():
                first = pair[0]
                time.sleep(0)
                assert first == pair[1]

    async def read_async() -> None:
        for _ in range(rounds):
            async with lock.read_async():
                first = pair[0]
                await asyncio.sleep(0)
                assert first == pair[1]

    async def main() -> None:
        await asyncio.gather(write_async(), read_async(), read_async())

    threads = [*start(write, read), in_a_loop_of_its_own(main)]
    run(main())
    finish(threads)
    assert pair == [3 * rounds] * 2
    assert is_free(lock)


def test_readers_get_in_once_no_writer_waits() -> None:
    async def main() -> None:
        lock = RWLock()
        async with lock.read_async():
            [writer] = await asleep(enter(lock, WRITE))
            [reader] = await asleep(enter(lock, READ))
            writer.cancel()
            await asyncio.wait_for(reader, LONG)
        assert is_free(lock)

    on_asyncio(main())


# Waits that end early.


@pytest.mark.parametrize("side", SIDES)
def test_a_timeout_ends_a_wait(side: str) -> None:
    async def wait(lock: RWLock, timeout: float) -> None:
        to = side.removesuffix("_async")
        began = time.perf_counter()
        with pytest.raises(
            TimeoutError, match=f"free to {to} within timeout={timeout}"
        ):
            async with getattr(lock, side)(timeout=timeout):
                pytest.fail("the block ran")
        assert time.perf_counter() - began >= timeout

    async def main() -> None:
        lock = RWLock()
        async with lock.write_async():
            for timeout in (0, 0.05):
                await asyncio.create_task(wait(lock, timeout))
            assert repr(lock) == "<RWLock: held to write>"
        async with getattr(lock, side)(timeout=0):
            pass
        assert is_free(lock)
        with pytest.raises(ValueError, match="timeout must be from 0"):
            getattr(lock, side)(timeout=-1)

    on_asyncio(main())


@on_each_loop
@pytest.mark.parametrize("is_woken", [False, True])
@pytest.mark.parametrize(
    ("first", "second"), [(READ, WRITE), (WRITE, READ), (WRITE, WRITE)]
)
def test_a_task_that_is_cancelled_gives_its_turn_to_the_next(
    run: Run, is_woken: bool, first: str, second: str
) -> None:
    async def main() -> None:
        lock, entered = RWLock(), list[str]()
        guard = lock.write_async()
        await guard.__aenter__()
        cancelled, waits = await asleep(
            enter(lock, first, entered), enter(lock, second, entered)
        )
        if is_woken:  # and has had no time to look
            await guard.__aexit__(None, None, None)
            cancelled.cancel()
        else:
            cancelled.cancel()
            await turns()
            assert repr(lock) == "<RWLock: held to write, 1 waiting>"
            await guard.__aexit__(None, None, None)
        await waits
        assert cancelled.cancelled()
        assert entered == [second]
        assert is_free(lock)

    run(main())


def test_waits_that_are_cut_short_lose_no_wake_up() -> None:
    lock, inside, guard = RWLock(), {"read": 0, "write": 0}, threading.Lock()
    entered: list[str] = []

    def come_in(side: str) -> None:
        with guard:
            inside[side] += 1
            assert inside["write"] == 0 or inside == {"read": 0, "write": 1}
            entered.append(side)

    def go_out(side: str) -> None:
        with guard:
            inside[side] -= 1

    async def once(side: str, timeout: float | None, pause: float) -> None:
        async with getattr(lock, f"{side}_async")(timeout=timeout):
            come_in(side)
            try:
                await asyncio.sleep(pause)
            finally:
                go_out(side)

    async def with_tasks(seed: int) -> None:
        numbers = random.Random(seed)
        for _ in range(60):
            tasks = []
            for _ in range(5):
                side = numbers.choice(["read", "write"])
                timeout = numbers.choice([None, 1e-4, 1e-3])
                pause = numbers.choice([0, 1e-4])
                tasks.append(asyncio.create_task(once(side, timeout, pause)))
            await asyncio.sleep(numbers.choice([0, 1e-4, 1e-3]))
            for task in tasks:
                if numbers.random() < 0.3:
                    task.cancel()
            for result in await asyncio.gather(*tasks, return_exceptions=True):
                kinds = (TimeoutError, asyncio.CancelledError)
                assert result is None or isinstance(result, kinds)

    def on_a_thread(seed: int) -> None:
        numbers = random.Random(seed)
        for _ in range(300):
            side = numbers.choice(["read", "write"])
            try:
                with getattr(lock, side)(timeout=numbers.choice([None, 0, 1e-4])):
                    come_in(side)
                    time.sleep(numbers.choice([0, 1e-4]))
                    go_out(side)
            except TimeoutError:
                pass

    loops = [in_a_loop_of_its_own(partial(with_tasks, seed)) for seed in range(2)]
    finish(loops + start(*[partial(on_a_thread, seed) for seed in range(2)]))
    assert is_free(lock)
    assert {"read", "write"} == set(entered)


def test_letting_go_that_is_interrupted_as_it_wakes_a_task_has_let_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Waking a task runs asyncio's Python code, where a signal's handler can
    # raise.
    errors = [Interrupted()]

    async def main() -> None:
        lock, loop = RWLock(), asyncio.get_running_loop()
        call_soon = loop.call_soon

        def interrupted(*arguments: Any, **options: Any) -> object:
            if errors:
                raise errors.pop()
            return call_soon(*arguments, **options)

        guard = lock.write_async()
        await guard.__aenter__()
        [reader] = await asleep(enter(lock, READ))
        with monkeypatch.context() as patched, pytest.raises(Interrupted):
            patched.setattr(loop, "call_soon", interrupted)
            await guard.__aexit__(None, None, None)
        await asyncio.wait_for(reader, LONG)
        assert is_free(lock)

    on_asyncio(main())


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a fine timer")
# It says so of the end of a block that was called and not begun. pytest keeps
# what it says, and with it what holds the lock.
@pytest.mark.filterwarnings("ignore:coroutine .* was never awaited")
@pytest.mark.parametrize("side", SIDES)
def test_an_interrupt_at_any_moment_leaves_no_lock_held(side: str) -> None:
    # `asyncio.run` cancels a task on Ctrl-C, but a handler of the program's own
    # can raise in the middle of one.
    lock = RWLock()

    async def take_it_again_and_again() -> None:
        while True:
            async with getattr(lock, side)():
                pass

    def on_a_task() -> None:
        assert is_free(lock)
        while True:
            # It comes back only to give way, which no task does here.
            task: Any = take_it_again_and_again()
            task.send(None)

    # With no event loop below it, only the code of the lock is interrupted.
    async def main() -> None:
        assert interrupt(on_a_task) == 200
        assert is_free(lock)

    on_asyncio(main())


def test_a_task_gets_in_once_what_took_the_lock_is_thrown_away() -> None:
    async def taken(lock: RWLock) -> object:
        guard = lock.write_async()
        await guard.__aenter__()
        return guard

    async def main() -> None:
        lock = RWLock()
        guard = await taken(lock)
        [reader] = await asleep(enter(lock, READ))
        del guard
        await asyncio.wait_for(reader, LONG)
        # An error is on its way as the list, and what is in it, goes.
        waits = asleep(enter(lock, WRITE))
        with pytest.raises(ZeroDivisionError):
            _ = [await taken(lock), await waits, 1 // 0]
        await turns()
        assert is_free(lock)

    on_asyncio(main())


# Mistakes.


@pytest.mark.parametrize("held", SIDES)
@pytest.mark.parametrize("asked", SIDES)
def test_a_task_cannot_take_a_lock_it_holds(held: str, asked: str) -> None:
    async def main() -> None:
        lock = RWLock()
        async with getattr(lock, held)():
            with pytest.raises(
                RuntimeError, match=rf"^{asked}\(\) would wait for ever"
            ):
                await enter(lock, asked)
            blocking = asked.removesuffix("_async")
            with (
                pytest.raises(RuntimeError, match=rf"^{blocking}\(\) would wait"),
                getattr(lock, blocking)(timeout=0),
            ):
                pytest.fail("the block ran")
        assert is_free(lock)

    on_asyncio(main())


def test_a_task_cannot_wait_for_the_thread_that_runs_it() -> None:
    lock = RWLock()
    with (
        lock.read(),
        pytest.raises(RuntimeError, match="this thread or task holds the RWLock"),
    ):
        on_asyncio(enter(lock, READ))
    on_asyncio(enter(lock, READ))
    assert is_free(lock)


def test_a_call_that_never_waits_holds_the_lock_for_its_task() -> None:
    async def main() -> None:
        lock = RWLock()

        async def look() -> None:
            with pytest.raises(TimeoutError), lock.read(timeout=0):
                pytest.fail("the block ran")

        with lock.write(timeout=0):
            await asyncio.create_task(look())
            [reader] = await asleep(enter(lock, READ))
        await reader
        assert is_free(lock)

    on_asyncio(main())


def test_a_generator_can_let_go_in_another_task() -> None:
    async def main() -> None:
        lock = RWLock()

        async def items() -> AsyncIterator[int]:
            async with lock.read_async():
                yield 1

        generator: Any = items()
        assert await anext(generator) == 1
        assert repr(lock) == "<RWLock: held to read by 1>"
        await asyncio.create_task(generator.aclose())
        assert is_free(lock)

    on_asyncio(main())


def test_what_it_returns_is_for_one_async_with_at_a_time() -> None:
    async def main() -> None:
        lock = RWLock()
        guard = lock.read_async()
        assert repr(guard) == "<`async with lock.read_async():` not held>"

        async def enter_too() -> None:
            async with guard:
                pytest.fail("the block ran")

        async with guard:
            assert repr(guard) == "<`async with lock.read_async():` held>"
            with pytest.raises(
                RuntimeError, match=r"call read_async\(\) anew for each"
            ):
                await asyncio.create_task(enter_too())
            assert repr(lock) == "<RWLock: held to read by 1>"
        with pytest.raises(
            RuntimeError, match=r"use it as `async with lock\.read_asyn"
        ):
            await guard.__aexit__(None, None, None)

    on_asyncio(main())


def test_the_calls_need_an_asyncio_event_loop() -> None:
    lock = RWLock()
    for side in SIDES:
        with pytest.raises(RuntimeError, match=rf"^{side}\(\) needs a running asyncio"):
            enter(lock, side).send(None)
    assert is_free(lock)


# Event loops, and the garbage collector.


@pytest.mark.parametrize("side", SIDES)
def test_a_loop_that_stands_still_holds_nobody_up_and_may_go_on(side: str) -> None:
    lock = RWLock()
    loop = asyncio.new_event_loop()
    task = loop.create_task(enter(lock, side))
    with lock.write():
        # Refused to a task of this thread, so it runs on another.
        finish(start(lambda: loop.run_until_complete(turns())))
        assert repr(lock) == "<RWLock: held to write, 1 waiting>"
    # It was the task's turn, and its loop is not running.
    assert is_free(lock)
    with lock.write(timeout=LONG):
        pass
    loop.run_until_complete(task)
    loop.close()
    assert is_free(lock)


@pytest.mark.parametrize("side", SIDES)
def test_a_loop_that_has_closed_passes_its_turn_on(side: str) -> None:
    lock = RWLock()
    loop = asyncio.new_event_loop()
    left: Any = loop.create_task(enter(lock, side))
    with lock.write():
        finish(start(lambda: loop.run_until_complete(turns())))
        loop.close()
    with lock.write(timeout=LONG):
        pass
    # The task was thrown away, and says so unless it is told not to.
    left._log_destroy_pending = False
    del left
    gc.collect()
    assert is_free(lock)


def test_a_waiting_task_goes_with_its_lock() -> None:
    async def main() -> None:
        class Shared(RWLock):
            taken: object

        lock = Shared()
        gone = weakref.ref(lock)
        # Nobody lets go, and only the lock itself knows of what took it.
        lock.taken = taken = lock.write_async()
        await taken.__aenter__()
        for side in SIDES:
            # Nobody keeps these tasks, and asyncio does not either.
            asyncio.create_task(enter(lock, side))  # noqa: RUF006
        await turns()
        gc.collect()
        assert repr(lock) == "<RWLock: held to write, 2 waiting>"
        asyncio.get_running_loop().set_exception_handler(lambda *_: None)
        del lock, taken
        await turns()
        gc.collect()
        await turns()
        assert gone() is None

    on_asyncio(main())
