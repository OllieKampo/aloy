"""Blocking calls on a thread that runs an event loop, which are an error."""

import asyncio
import time
from collections.abc import Callable
from typing import Any

import pytest

from aloy.concurrency import CancelToken, Channel, select, tick

from .tasks import on_asyncio, on_each_loop
from .threads import LONG, finish, start

type Call = Callable[..., object]


def ready() -> dict[str, Call]:
    """Make each call that can block, on sources that have something for it."""
    bounded: Channel[int] = Channel(capacity=5)
    values: Channel[int] = Channel()
    values.send(1)
    values.send(2)
    stop = CancelToken(timeout=0)
    return {
        "send": lambda **timeout: bounded.send(1, **timeout),
        "receive": values.receive,
        "receive_many": lambda **timeout: values.receive_many(1, **timeout),
        "wait": stop.wait,
        "select": lambda **timeout: select(values, stop, **timeout),
    }


@on_each_loop
@pytest.mark.parametrize("name", ready())
def test_a_call_that_can_block_the_event_loop_names_its_twin(
    run: Any, name: str
) -> None:
    calls = ready()

    async def main() -> None:
        # Nothing here would have to wait, and a test should still find it.
        for timeout in ({}, {"timeout": None}, {"timeout": 1}):
            with pytest.raises(
                RuntimeError, match=rf"^{name}\(\) can block .* await {name}_async\(\)"
            ):
                calls[name](**timeout)
        # A callback of the loop would block it too.
        failed = asyncio.get_running_loop().create_future()

        def call() -> None:
            with pytest.raises(RuntimeError, match=f"await {name}_async"):
                calls[name]()
            failed.set_result(True)

        asyncio.get_running_loop().call_soon(call)
        assert await failed
        # Another thread may block, and this one if it never waits.
        await asyncio.to_thread(calls[name])

    run(main())
    calls[name]()


def test_a_call_that_has_to_wait_is_refused_at_once() -> None:
    async def main() -> None:
        empty: Channel[int] = Channel()
        full: Channel[int] = Channel(capacity=1)
        full.send(1, timeout=0)
        stop = CancelToken()
        for call in (
            empty.receive,
            lambda: empty.receive_many(3),
            lambda: next(empty),
            lambda: full.send(2),
            stop.wait,
            lambda: select(empty, stop),
            tick(LONG).receive,
        ):
            began = time.perf_counter()
            with pytest.raises(RuntimeError, match="can block this thread"):
                call()
            # It waits for no more than the few looks that it takes first.
            assert time.perf_counter() - began < LONG / 2
        assert full.receive(timeout=0) == 1

    on_asyncio(main())


def test_a_call_that_never_waits_is_allowed() -> None:
    async def main() -> None:
        for call in ready().values():
            call(timeout=0)
        unbounded: Channel[int] = Channel()
        newest: Channel[int] = Channel(capacity=1, overflow="drop_oldest")
        for value in range(3):
            unbounded.send(value)
            newest.send(value, timeout=5)
        assert unbounded.receive_many(5, timeout=0) == [0, 1, 2]
        assert newest.receive_many(5, timeout=0) == [2]

    on_asyncio(main())


@on_each_loop
def test_a_plain_loop_over_a_channel_is_an_error(run: Any) -> None:
    async def main() -> None:
        channel: Channel[float] = Channel()
        channel.send(1.0)
        channel.close()
        for source in (channel, tick(1e-6)):
            for loop in (list, next, sorted):
                with pytest.raises(RuntimeError, match="use `async for` instead"):
                    loop(source)
        assert [value async for value in channel] == [1.0]

    run(main())


def test_the_calls_of_a_tick_are_an_error_too() -> None:
    async def main() -> None:
        heartbeat = tick(1e-6)
        with pytest.raises(RuntimeError, match=r"await receive_async\(\)"):
            heartbeat.receive()
        with pytest.raises(RuntimeError, match=r"await receive_many_async\(\)"):
            heartbeat.receive_many(1, timeout=1)
        assert len(heartbeat.receive_many(1, timeout=0)) == 1

    on_asyncio(main())


def test_a_refused_call_has_moved_nothing() -> None:
    channel: Channel[int] = Channel(capacity=2)
    channel.send(1)

    async def main() -> None:
        for call in (
            channel.receive,
            lambda: channel.send(2),
            lambda: channel.receive_many(2),
            lambda: select(channel),
        ):
            with pytest.raises(RuntimeError, match="can block this thread"):
                call()
        # A mistake in an argument is told first.
        with pytest.raises(ValueError, match="timeout must be"):
            channel.receive(timeout=-1)

    on_asyncio(main())
    assert channel.receive_many(5) == [1]


def test_a_thread_may_block_while_an_event_loop_runs_on_another() -> None:
    channel: Channel[int] = Channel(capacity=1)
    received: list[int] = []

    async def main() -> None:
        threads = start(lambda: received.extend(channel))
        for value in range(100):
            await channel.send_async(value)
        channel.close()
        await asyncio.to_thread(finish, threads)

    on_asyncio(main())
    assert received == list(range(100))
