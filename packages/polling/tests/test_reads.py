"""The calls that wait for a value, on threads and on asyncio."""

import asyncio
import itertools
import math
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import ManualClock, Poller, Source

from .worlds import (
    HOUR,
    LIMIT,
    AsyncUpstream,
    World,
    four_ways,
    time_of,
    wait_until,
)


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@four_ways
async def test_get_fetches_only_what_is_too_old(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, fresh_for=6.0)
    async with world.polling(source):
        first = await world.call(source, "get")  # with no advance
        assert (first.value, first.age, first.status) == (1, 0.0, "fresh")
        await world.advance(4.0)
        assert (await world.call(source, "get")).value == 1
        assert (await world.call(source, "get", max_age=4.0)).value == 1
        assert (await world.call(source, "get", max_age=3.9)).value == 2
        await world.advance(6.0)
        assert source.latest().status == "stale"
        assert (await world.call(source, "get", max_age=6.0)).value == 2
        assert (await world.call(source, "get", max_age=math.inf)).value == 2
        assert (await world.call(source, "get")).value == 3
        assert (await world.call(source, "get", max_age=0)).value == 3
        await world.advance(0.1)
        assert (await world.call(source, "get", max_age=0)).value == 4
    assert upstream.calls == [0.0, 4.0, 10.0, 10.1]


@four_ways
async def test_a_fetch_on_demand_restarts_the_count(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(14.0)
        assert (await world.call(source, "refresh")).value == 3
        await world.advance(9.9)
        assert upstream.calls == [0.0, 10.0, 14.0]
        await world.advance(10.1)
    assert upstream.calls == [0.0, 10.0, 14.0, 24.0, 34.0]


@four_ways
async def test_get_shares_a_fetch_that_is_running_and_refresh_does_not(
    world: World,
) -> None:
    upstream = world.upstream(takes=3.0)
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(1.0)
        gets = [world.begin(source, "get") for _ in range(3)]
        refreshes = [world.begin(source, "refresh") for _ in range(3)]
        await world.heard(source, 6)
        await world.advance(2.0)
        assert [(await world.result(get)).value for get in gets] == [1, 1, 1]
        await world.heard(source, 3)
        # The next begins as that one ends, and the count starts again there.
        assert upstream.calls == [0.0, 3.0]
        await world.advance(3.0)
        readings = [await world.result(refresh) for refresh in refreshes]
        assert [reading.value for reading in readings] == [2, 2, 2]
        await world.advance(7.0)
        assert upstream.calls == [0.0, 3.0, 13.0]


@four_ways
async def test_a_failed_fetch_ends_the_wait(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        assert (await world.call(source, "refresh")).value == 1
        await world.advance(5.0)
        upstream.fails = ConnectionError("no route")
        for name in ("refresh", "refresh"):
            reading = await world.call(source, name)
            assert (reading.value, reading.age) == (1, 5.0)
            assert reading.error is upstream.fails
        assert (await world.call(source, "get", max_age=1.0)).age == 5.0
    assert upstream.calls == [0.0, 5.0, 5.0, 5.0]


@four_ways
async def test_a_caller_whose_time_is_up_ends_no_fetch(world: World) -> None:
    upstream = world.upstream(takes=5.0)
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        calls = [
            world.begin(source, "get", timeout=2.0),
            world.begin(source, "refresh", timeout=2.0),
            world.begin(source, "get", timeout=5.1),
        ]
        await world.heard(source, 3)
        await world.advance(1.9)
        assert not any(call.done() for call in calls)
        await world.advance(0.1)
        for call in calls[:2]:
            assert (await world.result(call)).status == "empty"
        await world.advance(3.0)
        reading = await world.result(calls[2])
        assert (reading.value, reading.age) == (1, 0.0)
    assert upstream.calls[0] == 0.0


@four_ways
async def test_a_timeout_of_0_asks_for_a_fetch_and_does_not_wait(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(5.0)
        assert (await world.call(source, "refresh", timeout=0)).value == 1
        assert (await world.call(source, "get", max_age=1.0, timeout=0)).value in (1, 2)
        await world.advance(0)
        assert source.latest().value == 2
    assert upstream.calls == [0.0, 5.0]


@pytest.mark.parametrize("fails", [False, True])
def test_a_call_that_comes_as_a_fetch_ends_asks_for_no_other(
    fails: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = ManualClock()
    calls = 0
    began, go = threading.Event(), threading.Event()

    def fetch() -> int:
        nonlocal calls
        calls += 1
        if calls == 2:
            began.set()
            assert go.wait(LIMIT)
            if fails:
                raise OSError
        return calls

    source = Source(fetch, interval=10.0)
    enough = source._enough

    def slow(max_age: float | None) -> Callable[[], bool]:
        is_enough = enough(max_age)

        def look() -> bool:
            """Look at what is held, and give the fetch time to end after it."""
            came = is_enough()
            if began.is_set() and not go.is_set():
                go.set()
                time.sleep(0.05)
            return came

        return look

    monkeypatch.setattr(Source, "_enough", lambda _, max_age: slow(max_age))
    with Poller(source, clock=clock):
        clock.advance(5.0)
        source.refresh(timeout=0)
        assert began.wait(LIMIT)
        source.get(max_age=1.0, timeout=0)
        clock.advance(0)
    assert calls == 2


def test_a_timeout_of_0_returns_what_was_stored_however_quick_the_fetch() -> None:
    counts = itertools.count(1)
    source = Source(lambda: next(counts), interval=HOUR)

    class Quick:
        """What fetches the source, and has done so before it returns."""

        def ask(self, *call: Any) -> Any:
            before = source.latest().value
            ear = lane.ask(*call)
            wait_until(lambda: source.latest().value == before + 1)
            return ear

    with Poller(source) as poller:
        poller.wait_until_ready(LIMIT)
        lane: Any = source._fetcher
        source._fetcher = Quick()
        assert source.refresh(timeout=0).value == 1
        assert source.get(max_age=0, timeout=0).value == 2
        assert asyncio.run(source.refresh_async(timeout=0)).value == 3
        assert asyncio.run(source.get_async(max_age=0, timeout=0)).value == 4


def test_a_task_makes_its_call_before_time_moves(clock: ManualClock) -> None:
    async def main() -> None:
        source = Source(AsyncUpstream(clock, takes=5.0), interval=10.0)
        async with Poller(source, clock=clock):
            short = asyncio.create_task(source.get_async(timeout=2.0))
            full = asyncio.create_task(source.get_async())
            await clock.advance_async(2.0)
            assert short.done()
            assert short.result().status == "empty"
            await clock.advance_async(3.0)
            assert full.done()
            assert (full.result().value, full.result().age) == (1, 0.0)

    asyncio.run(main())


@four_ways
async def test_a_fetch_on_demand_cannot_advance_its_clock(world: World) -> None:
    def blocking() -> None:
        world.clock.advance(1.0)

    async def awaited() -> None:
        await world.clock.advance_async(1.0)

    fetch: Callable[[], Any] = awaited if world.is_async else blocking
    async with world.polling(source := Source(fetch, interval=10.0)):
        reading = await world.call(source, "get")
    assert str(reading.error) == (
        "time stands still while a fetch, a predicate or a callback runs, so none "
        "can advance its clock. A fetch that takes time calls clock.sleep"
    )


def test_a_cancelled_caller_ends_no_fetch(clock: ManualClock) -> None:
    async def main() -> None:
        source = Source(AsyncUpstream(clock, takes=5.0), interval=10.0)
        async with Poller(source, clock=clock):
            calls = [asyncio.create_task(source.get_async()) for _ in range(2)]
            await asyncio.sleep(0)
            await clock.advance_async(1.0)
            calls[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await calls[0]
            assert len(source._ears) == 1
            await clock.advance_async(4.0)
            assert (await calls[1]).value == 1

    asyncio.run(main())


@four_ways
async def test_a_thousand_callers_share_one_fetch(world: World) -> None:
    upstream = world.upstream(takes=1.0)
    source = Source(upstream, interval=HOUR)
    async with world.polling(source):
        calls = [world.begin(source, "get") for _ in range(1000)]
        await world.heard(source, 1000)
        await world.advance(1.0)
        assert {(await world.result(call)).value for call in calls} == {1}
        first = world.begin(source, "refresh")
        await world.until(lambda: len(upstream.calls) == 2)
        calls = [world.begin(source, "refresh") for _ in range(1000)]
        await world.heard(source, 1001)
        await world.advance(2.0)
        assert (await world.result(first)).value == 2
        assert {(await world.result(call)).value for call in calls} == {3}
    assert upstream.calls == [0.0, 1.0, 2.0]


@four_ways
async def test_stopping_the_poller_releases_every_caller(world: World) -> None:
    sources = [Source(world.upstream(takes=5.0), interval=10.0) for _ in range(2)]
    async with world.polling(*sources):
        await world.advance(6.0)
        calls = [
            world.begin(source, name)
            for source in sources
            for name in ("refresh", "refresh")
        ]
        for source in sources:
            await world.heard(source, 2)
        await world.advance(1.0)
    for call in calls:
        reading = await world.result(call)
        assert (reading.value, reading.age) == (1, 2.0)
    assert not any(source._ears for source in sources)


@four_ways
async def test_a_source_with_no_poller_answers_at_once(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    for name in ("get", "refresh"):
        assert (await world.call(source, name)).status == "empty"
    async with world.polling(source):
        await world.advance(0)
    await world.advance(50.0)
    for name in ("get", "refresh"):
        reading = await world.call(source, name)
        assert (reading.value, reading.age) == (1, 50.0)
    assert upstream.calls == [0.0]


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_no_caller_waits_for_a_blocking_fetch_that_hangs(program: str) -> None:
    world = World(program, "def")

    async def main() -> None:
        upstream = world.upstream(takes=23.0)
        source = Source(upstream, interval=10.0, timeout=4.0)
        async with world.polling(source):
            calls = [world.begin(source, name) for name in ("get", "refresh")]
            await world.heard(source, 2)
            late = world.begin(source, "refresh")
            await world.heard(source, 3)
            await world.advance(4.0)
            for call in [*calls, late]:
                reading = await world.result(call)
                assert isinstance(reading.error, TimeoutError)
            for name in ("get", "refresh"):
                assert (await world.call(source, name)).error is reading.error
            assert upstream.calls == [0.0]
            # Once it has ended, a caller can ask for the next.
            await world.advance(20.0)
            upstream.takes = 0.0
            assert (await world.call(source, "refresh")).value == 2
        assert upstream.calls == [0.0, 24.0]

    world.run(main())


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_refresh_waits_for_the_fetch_after_one_that_is_cancelled(program: str) -> None:
    world = World(program, "async def")

    async def main() -> None:
        upstream = world.upstream(takes=5.0)
        source = Source(upstream, interval=10.0, timeout=4.0)
        async with world.polling(source):
            await world.advance(1.0)
            get, refresh = (world.begin(source, name) for name in ("get", "refresh"))
            await world.heard(source, 2)
            upstream.takes = 1.0
            await world.advance(3.0)
            assert isinstance((await world.result(get)).error, TimeoutError)
            await world.advance(1.0)
            assert (await world.result(refresh)).value == 2
        assert upstream.calls == [0.0, 4.0]

    world.run(main())


def test_get_waits_for_the_fetch_after_one_that_is_over(clock: ManualClock) -> None:
    calls: list[float] = []

    async def fetch() -> int:
        calls.append(time_of(clock))
        if len(calls) == 1:
            try:
                await clock.sleep_async(HOUR)
            finally:
                await clock.sleep_async(2.0)  # it is slow to be cancelled
        return len(calls)

    async def main() -> None:
        source = Source(fetch, interval=10.0, timeout=4.0)
        async with Poller(source, clock=clock):
            await clock.advance_async(5.0)
            assert isinstance(source.latest().error, TimeoutError)
            get = asyncio.create_task(source.get_async())
            await clock.advance_async(1.0)
            assert get.result().value == 2

    asyncio.run(main())
    assert calls == [0.0, 6.0]


def test_a_value_that_came_since_get_looked_is_not_fetched_again() -> None:
    counts = itertools.count(1)
    source = Source(lambda: next(counts), interval=HOUR)

    class Late:
        """What fetches the source, once it has done so for someone else."""

        def ask(self, *call: Any) -> Any:
            source._fetcher = lane
            assert source.refresh().value == 2
            return lane.ask(*call)

    with Poller(source) as poller:
        poller.wait_until_ready(LIMIT)
        lane: Any = source._fetcher
        source._fetcher = Late()
        assert source.get(max_age=0).value == 2
        assert source.refresh().value == 3


@four_ways
async def test_a_fetch_waits_for_another_source(world: World) -> None:
    battery = Source(world.upstream(takes=2.0), interval=10.0)

    def blocking() -> tuple[int, float]:
        reading = battery.get(max_age=1.0)
        return reading.value, time_of(world.clock)

    async def awaited() -> tuple[int, float]:
        reading = await battery.get_async(max_age=1.0)
        return reading.value, time_of(world.clock)

    fetch: Callable[[], Any] = awaited if world.is_async else blocking
    robot = Source(fetch, interval=4.0)
    async with world.polling(robot, battery):
        await world.advance(1.9)
        assert robot.latest().status == "empty"
        await world.advance(0.1)
        assert robot.latest().value == (1, 2.0)
        await world.advance(4.0)  # its fetch at 4 s asked for one, which took 2
        assert robot.latest().value == (2, 6.0)


@four_ways
async def test_time_stands_still_for_a_task_of_a_fetch_that_has_waited(
    world: World,
) -> None:
    battery = Source(world.upstream(takes=1.0), interval=HOUR)
    times: list[float] = []

    async def read() -> None:
        await battery.get_async()
        for _ in range(5):
            await asyncio.sleep(0)
            times.append(time_of(world.clock))
        await world.clock.sleep_async(1.0)
        times.append(time_of(world.clock))

    async def fetch() -> None:
        await asyncio.gather(read(), *map(world.clock.sleep_async, [1.0, 1.5, 9.0]))

    async with world.polling(Source(fetch, interval=HOUR), battery):
        await world.advance(20.0)
    assert times == [1.0] * 5 + [2.0]


@four_ways
async def test_a_fetch_that_waits_for_its_own_source_is_told(world: World) -> None:
    source: Source[Any]

    def blocking() -> Any:
        return source.get()

    async def awaited() -> Any:
        return await source.refresh_async()

    source = Source(awaited if world.is_async else blocking, interval=10.0, name="arm")
    async with world.polling(source):
        reading = await world.call(source, "get")
    call = "refresh_async" if world.is_async else "get"
    assert isinstance(reading.error, RuntimeError)
    assert str(reading.error) == (
        f"the fetch of source 'arm' called {call} on its own source, and would wait "
        "for itself to end. Read the last value with source.latest()"
    )


def test_a_task_that_a_fetch_left_behind_may_wait_for_its_source(
    clock: ManualClock,
) -> None:
    async def main() -> None:
        left: list[asyncio.Task[Any]] = []

        async def later() -> Any:
            await clock.sleep_async(1.0)
            return await source.refresh_async()

        async def fetch() -> int:
            if not left:
                left.append(asyncio.create_task(later()))
                return 1
            return 2

        source = Source(fetch, interval=10.0)
        async with Poller(source, clock=clock):
            await clock.advance_async(1.0)
            assert (await asyncio.wait_for(left[0], LIMIT)).value == 2

    asyncio.run(main())


def test_a_blocking_call_on_an_event_loop_says_what_to_await() -> None:
    source = Source(lambda: 1, interval=10.0)

    async def main() -> None:
        for name, call in {
            "source.get": source.get,
            "source.refresh": source.refresh,
            "source.wait_for": lambda: source.wait_for(bool, timeout=1.0),
            "poller.wait_until_ready": lambda: Poller(source).wait_until_ready(1.0),
        }.items():
            with pytest.raises(RuntimeError) as caught:
                call()
            assert str(caught.value) == (
                f"{name} would block the event loop that is running here. "
                f"Use `await {name}_async(...)`"
            )

    asyncio.run(main())


@pytest.mark.parametrize(
    ("timeout", "message"),
    [
        (-1.0, "timeout must be from 0 to 1e+09 seconds, but was -1.0. Pass None to "),
        (math.inf, "timeout must be from 0 to 1e+09 seconds, but was inf. Pass None "),
        (math.nan, "timeout must be from 0 to 1e+09 seconds, but was nan. Pass None "),
        ("5", "timeout must be a number of seconds, such as 10.0, but was '5'"),
    ],
)
def test_a_timeout_that_nobody_can_wait_is_refused(timeout: Any, message: str) -> None:
    source = Source(lambda: 1, interval=10.0)
    poller = Poller(source)
    calls: list[tuple[Any, str, tuple[Any, ...]]] = [
        (source, "get", ()),
        (source, "refresh", ()),
        (source, "wait_for", (bool,)),
        (poller, "wait_until_ready", ()),
    ]
    for owner, name, arguments in calls:
        with pytest.raises((TypeError, ValueError)) as caught:
            getattr(owner, name)(*arguments, timeout=timeout)
        assert str(caught.value).startswith(message)
        with pytest.raises((TypeError, ValueError)) as caught:
            asyncio.run(getattr(owner, f"{name}_async")(*arguments, timeout=timeout))
        assert str(caught.value).startswith(message)


@pytest.mark.parametrize(
    ("max_age", "message"),
    [
        (
            math.nan,
            "max_age must be 0 or more seconds, but was nan. Pass the oldest that "
            "will do, as in max_age=5.0",
        ),
        (
            timedelta(seconds=1),
            "max_age must be a number of seconds, such as 10.0, but was "
            "datetime.timedelta(seconds=1). Pass its total_seconds()",
        ),
    ],
)
def test_an_age_that_no_reading_has_is_refused(max_age: Any, message: str) -> None:
    source = Source(lambda: 1, interval=10.0)
    with pytest.raises((TypeError, ValueError)) as caught:
        source.get(max_age=max_age)
    assert str(caught.value) == message
    with pytest.raises((TypeError, ValueError)) as caught:
        asyncio.run(source.get_async(max_age=max_age))
    assert str(caught.value) == message


@four_ways
async def test_wait_for_returns_the_first_value_that_will_do(world: World) -> None:
    source = Source(world.upstream(), interval=10.0)
    seen: list[int] = []

    def enough(value: int) -> bool:
        seen.append(value)
        return value >= 3

    async with world.polling(source):
        call = world.begin(source, "wait_for", enough, timeout=None)
        await world.heard(source, 1)
        await world.advance(19.0)
        assert not call.done()
        await world.advance(6.0)
        reading = await world.result(call)
        # It is the reading of 20 s, as it was then.
        assert (reading.value, reading.age, reading.status) == (3, 0.0, "fresh")
    assert seen == [1, 2, 3]
    assert source._ears == {}


@four_ways
async def test_wait_for_accepts_the_stored_value_only_while_it_is_fresh(
    world: World,
) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, fresh_for=15.0, name="arm")

    def some(value: int) -> bool:
        return True

    async with world.polling(source):
        await world.advance(5.0)
        reading = await world.call(source, "wait_for", some, timeout=0)
        assert (reading.value, reading.age) == (1, 5.0)
        upstream.fails = ConnectionError("no route")
        await world.advance(10.0)
        call = world.begin(source, "wait_for", some, timeout=None)
        await world.heard(source, 1)
        assert (await world.call(source, "refresh")).error is upstream.fails
        assert not call.done()
        with pytest.raises(TimeoutError) as caught:
            await world.call(source, "wait_for", some, timeout=0)
        assert str(caught.value) == (
            "no value of source 'arm' satisfied the predicate within 0 s: the "
            "last value was 15.0 s old"
        )
        assert caught.value.__cause__ is upstream.fails
        upstream.fails = None
        assert (await world.call(source, "refresh")).value == 4
        assert (await world.result(call)).value == 4


@four_ways
async def test_wait_for_gives_up_on_time(world: World) -> None:
    upstream = world.upstream()
    upstream.fails = ConnectionError("no route")
    source = Source(upstream, interval=10.0, name="arm")
    async with world.polling(source):
        call = world.begin(source, "wait_for", bool, timeout=30.0)
        await world.heard(source, 1)
        await world.advance(29.9)
        assert not call.done()
        await world.advance(0.1)
        with pytest.raises(TimeoutError) as caught:
            await world.result(call)
    assert str(caught.value) == (
        "no value of source 'arm' satisfied the predicate within 30.0 s: no fetch of "
        "source 'arm' has succeeded yet"
    )
    assert caught.value.__cause__ is upstream.fails


@four_ways
async def test_a_value_that_comes_as_the_time_runs_out_is_in_time(world: World) -> None:
    source = Source(world.upstream(takes=4.0), interval=10.0)
    polled = Source(world.upstream(), interval=10.0)
    async with world.polling(source, polled):
        call = world.begin(source, "get", timeout=4.0)
        await world.heard(source, 1)
        waits = world.begin(polled, "wait_for", lambda count: count > 1, timeout=10.0)
        await world.heard(polled, 1)
        await world.advance(10.0)
        assert (await world.result(call)).value == 1
        assert (await world.result(waits)).value == 2


@four_ways
async def test_a_poller_that_stops_ends_wait_for(world: World) -> None:
    source = Source(world.upstream(), interval=10.0, name="arm")
    async with world.polling(source):
        call = world.begin(source, "wait_for", lambda count: count > 9, timeout=None)
        await world.heard(source, 1)
        await world.advance(1.0)
    with pytest.raises(TimeoutError) as stopped:
        await world.result(call)
    with pytest.raises(TimeoutError) as none:
        await world.call(source, "wait_for", lambda count: count > 9, timeout=60.0)
    assert (await world.call(source, "wait_for", bool, timeout=60.0)).value == 1
    assert str(stopped.value) == str(none.value)
    assert str(none.value) == (
        "no value of source 'arm' satisfied the predicate, and none will come, since "
        "no poller is running it. Wait while a poller runs it, as inside the block "
        "of `with Poller(source):`"
    )


@four_ways
async def test_a_predicate_that_is_wrong_says_why(world: World) -> None:
    async def later(value: int) -> bool:
        return True

    def broken(value: int) -> bool:
        raise ZeroDivisionError

    source = Source(world.upstream(), interval=10.0)
    async with world.polling(source):
        await world.advance(0)
        if not world.on_loop:
            with pytest.raises(RuntimeError, match="none can advance its clock"):
                source.wait_for(lambda _: world.clock.advance(1.0), timeout=1.0)
        with pytest.raises(ZeroDivisionError):
            await world.call(source, "wait_for", broken, timeout=1.0)
        with pytest.raises(TypeError, match="returned an awaitable, <coroutine"):
            await world.call(source, "wait_for", later, timeout=1.0)
        with pytest.raises(TypeError, match=r"must be a function of the value, but"):
            await world.call(source, "wait_for", 30.0, timeout=1.0)
    assert source._ears == {}


@four_ways
async def test_a_poller_is_ready_once_every_source_has_a_value(world: World) -> None:
    slow = world.upstream(takes=3.0)
    failing = world.upstream()
    failing.fails = ConnectionError("no route")
    sources = [
        Source(slow, interval=10.0),
        Source(failing, interval=2.0),
        Source(world.upstream(), interval=5.0),
    ]
    async with world.polling(*sources) as poller:
        call = world.begin(poller, "wait_until_ready", timeout=None)
        for source in sources:
            await world.heard(source, 1)
        await world.advance(5.0)
        assert not call.done()
        assert not await world.call(poller, "wait_until_ready", 0)
        late = world.begin(poller, "wait_until_ready", 0.5)
        await world.heard(sources[1], 2)
        await world.advance(0.5)
        assert await world.result(late) is False
        failing.fails = None
        await world.advance(0.5)
        assert await world.result(call) is True
        failing.fails = ConnectionError("no route")
        await world.advance(10.0)
        # A source that fails keeps its value, and so is ready.
        assert await world.call(poller, "wait_until_ready", 0)
    assert await world.call(poller, "wait_until_ready", None)
    assert not any(source._ears for source in sources)


@four_ways
async def test_a_poller_that_does_not_run_gets_no_readier(world: World) -> None:
    source = Source(world.upstream(takes=5.0), interval=10.0)
    poller = Poller(source, clock=world.clock)
    assert await world.call(poller, "wait_until_ready", None) is False
    async with world.polling(source) as poller:
        call = world.begin(poller, "wait_until_ready", None)
        await world.heard(source, 1)
        await world.advance(1.0)
    assert await world.result(call) is False


@pytest.mark.parametrize("last", ["def", "async def"])
def test_a_wait_until_ready_ends_as_the_poller_begins_to_stop(last: str) -> None:
    begun, let_go = asyncio.Event(), asyncio.Event()

    async def lingers() -> None:
        begun.set()
        try:
            await asyncio.sleep(HOUR)
        finally:
            await let_go.wait()

    never = threading.Event()
    sources: list[Source[Any]] = [
        Source(lingers, interval=HOUR),
        Source(never.wait, interval=HOUR),
    ]
    if last == "async def":
        sources.reverse()

    async def main() -> None:
        async with Poller(*sources) as poller:

            async def wait() -> None:
                assert not await poller.wait_until_ready_async(None)
                # The poller waits for this before it has stopped.
                let_go.set()

            waiting = asyncio.create_task(wait())
            await begun.wait()
            while not all(source._ears for source in sources):
                await asyncio.sleep(0)
        await waiting

    try:
        asyncio.run(asyncio.wait_for(main(), LIMIT))
    finally:
        never.set()


@four_ways
async def test_a_poller_of_nothing_is_ready(world: World) -> None:
    async with world.polling() as poller:
        assert await world.call(poller, "wait_until_ready", None) is True


@four_ways
async def test_a_fetch_that_waits_for_its_own_poller_is_told(world: World) -> None:
    pollers: list[Poller] = []

    def blocking() -> bool:
        return pollers[0].wait_until_ready(None)

    async def awaited() -> bool:
        return await pollers[0].wait_until_ready_async(None)

    source = Source(awaited if world.is_async else blocking, interval=10.0)
    async with world.polling(source) as poller:
        pollers.append(poller)
        error = (await world.call(source, "refresh")).error
    assert isinstance(error, RuntimeError)
    call = "wait_until_ready_async" if world.is_async else "wait_until_ready"
    assert str(error) == (
        f"a fetch of this poller called {call} on it, and would wait for itself to "
        "end. Call it where the poller is started"
    )


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_a_predicate_slower_than_the_values_does_not_outlast_the_wait(
    program: str,
) -> None:
    tests = 0
    turns = 0

    def slow(value: int) -> bool:
        nonlocal tests
        tests += 1
        assert tests < 1000
        time.sleep(0.01)
        return False

    async def main() -> None:
        nonlocal turns
        waits = asyncio.create_task(source.wait_for_async(slow, timeout=0.2))
        while not waits.done():
            turns += 1
            await asyncio.sleep(0)
        assert turns >= tests > 1
        with pytest.raises(TimeoutError, match=r"within 0\.2 s"):
            await waits
        # Nor does it keep the event loop from ending it sooner.
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await source.wait_for_async(slow, timeout=None)

    source = Source(itertools.count().__next__, interval=0.002, timeout=LIMIT)
    with Poller(source):
        if program == "asyncio":
            asyncio.run(main())
        else:
            with pytest.raises(TimeoutError, match=r"within 0\.2 s"):
                source.wait_for(slow, timeout=0.2)


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_values_that_come_while_a_predicate_runs_are_tested_next(program: str) -> None:
    counts = itertools.count(1)
    source = Source(lambda: next(counts), interval=HOUR)
    seen: list[int] = []

    def last(value: int) -> bool:
        seen.append(value)
        if value == 1:
            for _ in range(3):
                pool.submit(source.refresh).result(LIMIT)
        return value == 4

    with Poller(source), ThreadPoolExecutor(1) as pool:
        # Nothing comes after those to wake it.
        if program == "asyncio":
            asyncio.run(source.wait_for_async(last, timeout=LIMIT))
        else:
            source.wait_for(last, timeout=LIMIT)
    assert seen == [1, 2, 3, 4]


def test_wait_for_misses_no_value_in_real_time() -> None:
    counts = itertools.count(1)
    source = Source(lambda: next(counts), interval=0.001, timeout=LIMIT)
    seen: list[list[int]] = [[] for _ in range(8)]

    def watch(on_loop: bool, values: list[int]) -> int:
        def enough(value: int) -> bool:
            values.append(value)
            return len(values) == 200

        if on_loop:
            return asyncio.run(source.wait_for_async(enough, timeout=LIMIT)).value
        return source.wait_for(enough, timeout=LIMIT).value

    with Poller(source) as poller, ThreadPoolExecutor(len(seen)) as pool:
        assert poller.wait_until_ready(LIMIT)
        last = list(pool.map(watch, [False, True] * 4, seen))
    for values, value in zip(seen, last, strict=True):
        assert values == list(range(value - 199, value + 1))


def modelled(
    steps: list[tuple[str, int]], interval: int, takes: int
) -> tuple[list[int], list[tuple[int, int] | None]]:
    """Work out one source's fetches, and what it holds after each step."""
    calls: list[int] = []
    held: tuple[int, int] | None = None
    now, due, ends, wanted = 0, 0, -1, False
    seen: list[tuple[int, int] | None] = []
    for step, amount in [("advance", 0), *steps]:
        end = now + (amount if step == "advance" else 0)
        needed = held is None or now - held[1] > amount
        wanted = wanted or step == "refresh" or (step == "get" and needed and ends < 0)
        while True:
            if ends < 0 and (wanted or due <= end):
                now = now if wanted else due
                calls.append(now)
                due, ends, wanted = now, now + takes, False
            elif 0 <= ends <= end:
                now, held = ends, (len(calls), ends)
                due += interval * max(1, -((due - ends) // interval))
                ends = -1
            else:
                break
        now = end
        seen.append(held)
    return calls, seen


@given(
    steps=st.lists(
        st.one_of(
            st.tuples(st.just("advance"), st.integers(0, 25)),
            st.tuples(st.just("get"), st.integers(0, 12)),
            st.tuples(st.just("refresh"), st.just(0)),
        ),
        max_size=12,
    ),
    interval=st.integers(1, 9),
    takes=st.integers(0, 12),
    program=st.sampled_from(["threads", "asyncio"]),
    fetches=st.sampled_from(["def", "async def"]),
)
@settings(deadline=None, max_examples=150)
def test_reads_match_a_model(
    steps: list[tuple[str, int]], interval: int, takes: int, program: str, fetches: str
) -> None:
    world = World(program, fetches)
    upstream = world.upstream(takes=float(takes))
    source = Source(upstream, interval=float(interval), timeout=1000.0)
    calls, seen = modelled(steps, interval, takes)

    async def main() -> None:
        async with world.polling(source):
            for (step, amount), held in zip(
                [("advance", 0), *steps], seen, strict=True
            ):
                if step == "advance":
                    await world.advance(float(amount))
                elif step == "get":
                    await world.call(source, "get", max_age=amount, timeout=0)
                else:
                    await world.call(source, "refresh", timeout=0)
                await world.advance(0)
                reading = source.latest()
                if held is None:
                    assert reading.status == "empty"
                else:
                    arrived = time_of(world.clock) - reading.age
                    assert (reading.value, arrived) == held

    world.run(main())
    assert upstream.calls == calls


@four_ways
async def test_a_wait_ends_on_time_in_real_time(world: World) -> None:
    free = threading.Event()

    def blocking() -> int:
        free.wait(LIMIT)
        return 1

    async def awaited() -> int:
        while not free.is_set():
            await asyncio.sleep(0.001)
        return 1

    source = Source(awaited if world.is_async else blocking, interval=HOUR)
    poller = Poller(source)
    if world.on_loop:
        await poller.__aenter__()
    else:
        poller.__enter__()
    try:
        # The clock of an event loop's timers. On Windows with Python 3.12 it moves
        # 16 ms at once, and a wait there may end that much early by any other.
        began = time.monotonic()
        for name in ("get", "refresh"):
            assert (await world.call(source, name, timeout=0.05)).status == "empty"
        assert 0.09 < time.monotonic() - began < LIMIT
        # The longest wait there is, which some platforms cannot do in one go.
        get, refresh = (
            world.begin(source, name, timeout=1e9) for name in ("get", "refresh")
        )
        await world.heard(source, 2)
        free.set()
        assert (await world.result(get)).value == 1
        assert (await world.result(refresh)).value == 1
    finally:
        if world.on_loop:
            await poller.__aexit__(None, None, None)
        else:
            poller.__exit__(None, None, None)


@pytest.mark.parametrize("fetches", ["def", "async def"])
def test_a_refresh_from_any_thread_starts_after_the_call(fetches: str) -> None:
    running = itertools.count()

    def blocking() -> float:
        began = time.perf_counter()
        assert next(running) % 2 == 0  # no other beside it
        time.sleep(random.random() / 2000)
        next(running)
        return began

    async def awaited() -> float:
        began = time.perf_counter()
        await asyncio.sleep(random.random() / 2000)
        return began

    fetch: Callable[[], Any] = blocking if fetches == "def" else awaited
    source = Source(fetch, interval=0.002, timeout=LIMIT)
    end = time.monotonic() + 0.5

    def read() -> int:
        count = 0
        while time.monotonic() < end:
            began = time.perf_counter()
            if random.random() < 0.5:
                assert source.refresh().value >= began
            else:
                reading = source.get(max_age=0.0005)
                assert reading.value >= began - 0.01 - reading.age or reading.age > 0
            count += 1
        return count

    async def read_async() -> int:
        count = 0
        while time.monotonic() < end:
            began = time.perf_counter()
            if random.random() < 0.3:
                await source.refresh_async(timeout=random.random() / 1000)
            else:
                assert (await source.refresh_async()).value >= began
            count += 1
        return count

    async def many() -> list[int]:
        return await asyncio.gather(*[read_async() for _ in range(20)])

    with Poller(source), ThreadPoolExecutor(7) as pool:
        counts = [pool.submit(read) for _ in range(6)]
        loops = pool.submit(asyncio.run, many())
        assert min(count.result(LIMIT) for count in counts) > 0
        assert min(loops.result(LIMIT)) > 0
    assert source._ears == {}


@pytest.mark.parametrize("by_hand", [False, True])
def test_a_caller_whose_event_loop_has_closed_harms_no_fetch(by_hand: bool) -> None:
    clock = ManualClock() if by_hand else None
    free = threading.Event()
    source = Source(lambda: free.wait(LIMIT), interval=HOUR)
    with Poller(source, clock=clock):
        loop = asyncio.new_event_loop()
        task = loop.create_task(source.get_async())
        while not source._ears:
            loop.run_until_complete(asyncio.sleep(0))
        loop.close()
        with ThreadPoolExecutor(1) as pool:
            get = pool.submit(source.get)
            wait_until(lambda: len(source._ears) == 2)
            free.set()
            reading = get.result(LIMIT)
        assert (reading.value, reading.error) == (True, None)
        assert not task.done()
        task._log_destroy_pending = False  # type: ignore[attr-defined]


def test_an_event_loop_of_one_call_does_not_hold_up_the_clock(
    clock: ManualClock,
) -> None:
    async def pose() -> int:
        await clock.sleep_async(1.0)
        return 1

    # Each fetch, and the test, has a loop that closes as soon as it can.
    slept = Source(lambda: asyncio.run(pose()), interval=10.0)
    waited = Source(lambda: asyncio.run(slept.refresh_async()).value, interval=10.0)
    with Poller(slept, waited, clock=clock):
        for count in range(1, 4):
            reading = asyncio.run(waited.refresh_async(timeout=0))
            clock.advance(4.0)
            assert (waited.latest().value, waited.latest().age) == (1, 3.0)
            assert reading.status == ("empty" if count == 1 else "fresh")


def test_a_source_asked_for_while_its_poller_starts_is_fetched() -> None:
    pose = Source(AsyncUpstream(ManualClock()), interval=HOUR)
    begun = threading.Event()

    def fetch() -> Any:
        begun.set()
        return pose.get().error

    # Its fetch, on a thread, starts before the event loop of the other does.
    robot = Source(fetch, interval=HOUR)
    with Poller(robot, pose):
        assert isinstance(robot.get().value, RuntimeError)
    assert begun.is_set()
