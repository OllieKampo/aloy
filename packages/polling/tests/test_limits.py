"""The limits a source can set: how often it fetches, however many ask."""

import asyncio
import itertools
import threading
import time
from datetime import timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import ManualClock, Poller, Source
from aloy.polling._lanes import MOMENT

from .worlds import HOUR, LIMIT, World, four_ways, time_of, wait_until


@four_ways
async def test_a_flood_of_calls_starts_one_fetch_for_each_cooldown(
    world: World,
) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=100.0, cooldown=10.0)
    async with world.polling(source):
        for step in range(70):
            await world.advance(0.5)
            for _ in range(3):
                reading = await world.call(source, "refresh", timeout=0.25)
                old = await world.call(source, "get", max_age=0.1, timeout=0.25)
            # Nobody waited for the next, and each got what there was.
            assert reading.value == old.value == 1 + (step + 1) // 20
    assert upstream.calls == [0.0, 10.0, 20.0, 30.0]


@four_ways
async def test_calls_within_the_cooldown_share_the_fetch_that_ends_it(
    world: World,
) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=100.0, cooldown=10.0)
    async with world.polling(source):
        await world.advance(4.0)
        calls = [
            world.begin(source, "refresh"),
            world.begin(source, "refresh", timeout=7.0),
            # The fetch comes just as its time runs out, and counts.
            world.begin(source, "refresh", timeout=6.0),
            world.begin(source, "get", max_age=1.0),
        ]
        await world.heard(source, 4)
        await world.advance(5.9)
        assert upstream.calls == [0.0]
        assert len(source._ears) == 4
        await world.advance(0.1)
        for call in calls:
            reading = await world.result(call)
            assert (reading.value, reading.age) == (2, 0.0)
        # It counts as a poll, so the next comes an interval later.
        await world.advance(100.0)
    assert upstream.calls == [0.0, 10.0, 110.0]


@four_ways
async def test_a_call_that_the_cooldown_outlasts_returns_at_once(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=100.0, cooldown=10.0)
    async with world.polling(source):
        await world.advance(4.0)
        # Time stands still here, so either would wait for ever.
        reading = await world.call(source, "refresh", timeout=5.9)
        assert (reading.value, reading.age) == (1, 4.0)
        reading = await world.call(source, "get", max_age=1.0, timeout=5.9)
        assert (reading.value, reading.age) == (1, 4.0)
        await world.advance(6.0)
        # What they asked for comes all the same.
        assert source.latest().age == 0.0
    assert upstream.calls == [0.0, 10.0]


@four_ways
async def test_the_cooldown_counts_from_the_start_of_a_slow_fetch(world: World) -> None:
    upstream = world.upstream(takes=6.0)
    source = Source(upstream, interval=100.0, cooldown=10.0)
    async with world.polling(source):
        await world.advance(1.0)
        joins = world.begin(source, "get")
        await world.heard(source, 1)
        # It began before this call, so another is needed.
        waits = world.begin(source, "refresh")
        await world.heard(source, 2)
        assert (await world.call(source, "refresh", timeout=8.9)).status == "empty"
        await world.advance(5.0)
        assert (await world.result(joins)).value == 1
        await world.advance(10.0)
        assert (await world.result(waits)).value == 2
        # A fetch that outlasts the cooldown is followed at once.
        upstream.takes = 12.0
        await world.advance(4.0)
        waits = world.begin(source, "refresh")
        await world.heard(source, 1)
        await world.advance(1.0)
        begun = world.begin(source, "refresh")
        await world.heard(source, 2)
        await world.advance(30.0)
        assert (await world.result(waits)).value == 3
        assert (await world.result(begun)).value == 4
    assert upstream.calls == [0.0, 10.0, 20.0, 32.0]


@four_ways
async def test_a_push_ends_a_get_that_waits_for_the_cooldown(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=100.0, cooldown=10.0)
    async with world.polling(source):
        await world.advance(4.0)
        begun = world.begin(source, "get", max_age=1.0)
        await world.heard(source, 1)
        source.push(-1)
        assert (await world.result(begun)).value == -1
        begun = world.begin(source, "refresh")
        await world.heard(source, 1)
    # So does the end of the poller.
    assert (await world.result(begun)).value == -1
    assert upstream.calls == [0.0]


@four_ways
async def test_a_call_whose_fetch_a_push_outdates_waits_only_if_it_helps(
    world: World,
) -> None:
    upstream = world.upstream(takes=5.0)
    source = Source(upstream, interval=100.0, cooldown=30.0)
    async with world.polling(source):
        await world.advance(2.0)
        begun = world.begin(source, "get", max_age=0.5, timeout=20.0)
        await world.heard(source, 1)
        await world.advance(1.0)
        # It is newer than what the fetch will bring, and too old for the call.
        source.push(-1, at=world.clock._hand.wall() - timedelta(seconds=2.0))
        await world.heard(source, 1)
        await world.advance(2.0)
        # The next fetch is at 30 s, which is too late, and is made for others.
        reading = await world.result(begun)
        assert (reading.value, reading.age) == (-1, 4.0)
        await world.advance(30.0)
        assert source.latest().value == 2
    assert upstream.calls == [0.0, 30.0]


@four_ways
async def test_a_source_that_wakes_waits_for_the_cooldown(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, idle_timeout=1.0, cooldown=10.0)
    async with world.polling(source):
        await world.advance(9.5)
        # What this asks for is made at 10 s, though nobody waits for it.
        await world.call(source, "refresh", timeout=0)
        await world.advance(20.0)
        assert upstream.calls == [0.0, 10.0]
        # It is asleep, and its cooldown was over long ago.
        source.latest()
        await world.advance(0)
        assert upstream.calls == [0.0, 10.0, 29.5]


@four_ways
async def test_the_cooldown_stays_with_the_source(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=100.0, cooldown=10.0)
    async with world.polling(source) as poller:
        await world.advance(3.0)
        poller.remove(source)
        poller.add(source)
        await world.advance(1.0)
        await world.call(source, "refresh", timeout=0)
        poller.remove(source)
        await world.advance(1.0)
    async with world.running(poller):
        await world.advance(1.0)
        assert upstream.calls == [0.0]
    async with world.polling(source):
        # A value is there, so the program can start on time.
        await world.advance(3.0)
        assert upstream.calls == [0.0]
        await world.advance(1.0)
        assert upstream.calls == [0.0, 10.0]
        await world.advance(3.0)
    # The rest of it is as long by another clock.
    clock = ManualClock()
    await world.advance(50.0, clock)
    async with world.polling(source, clock=clock):
        await world.advance(6.9, clock)
        assert len(upstream.calls) == 2
        await world.advance(0.2, clock)
        assert len(upstream.calls) == 3


@pytest.mark.parametrize("takes", [5.0, 15.0])
def test_a_fetch_left_running_holds_up_the_next_as_long_as_the_cooldown(
    takes: float,
) -> None:
    clock = ManualClock()
    begun: list[float] = []
    go = threading.Event()

    def fetch() -> None:
        begun.append(time_of(clock))
        if len(begun) == 1:
            assert go.wait(LIMIT)

    source = Source(fetch, interval=100.0, cooldown=10.0)
    # It ends in real time, since the first poller moves its clock no more.
    with Poller(source) as poller:
        wait_until(lambda: len(begun) == 1)
        poller.remove(source)
    with Poller(source, clock=clock):
        clock.advance(takes)
        go.set()
        wait_until(lambda: source._running is None or len(begun) > 1)
        clock.advance(0)
        assert len(begun) == (1 if takes < 10.0 else 2)
        clock.advance(20.0 - takes)
        assert len(begun) == 2


@settings(max_examples=150, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["wait", "refresh", "get", "restart", "move"]),
            st.integers(0, 9),
        ),
        max_size=25,
    ),
    st.integers(1, 8),
    st.integers(0, 8),
)
def test_fetches_match_a_model(
    steps: list[tuple[str, int]], cooldown: int, longer: int
) -> None:
    clock = ManualClock()
    calls: list[float] = []
    interval = cooldown + longer
    source = Source(
        lambda: calls.append(time_of(clock)),
        interval=float(interval),
        cooldown=float(cooldown),
    )
    expected: list[float] = []
    # When the next fetch is due, and whether a call has asked for it.
    now, due, asked = 0, 0, False

    def cooled() -> int:
        return max(now, int(expected[-1]) + cooldown if expected else 0)

    def advance(seconds: int) -> None:
        nonlocal now, due, asked
        clock.advance(float(seconds))
        now += seconds
        while due <= now:
            expected.append(due)
            due, asked = due + interval, False

    poller = Poller(source, clock=clock)
    poller.__enter__()
    try:
        for step, seconds in steps:
            if step == "wait":
                advance(seconds)
            elif step in ("restart", "move"):
                if step == "restart":
                    poller.__exit__(None, None, None)
                    poller.__enter__()
                else:
                    poller.remove(source)
                    poller.add(source)
                due, asked = cooled(), False
            else:
                # The first poll may not have been made yet.
                advance(0)
                if step == "refresh":
                    source.refresh(timeout=0)
                else:
                    source.get(max_age=0.5, timeout=0)
                if not asked and (step == "refresh" or expected[-1] < now):
                    due, asked = cooled(), True
                advance(0)
        advance(0)
    finally:
        poller.__exit__(None, None, None)
    assert calls == expected
    assert all(b - a >= cooldown for a, b in itertools.pairwise(calls))


@pytest.mark.parametrize("fetches", ["def", "async def"])
@pytest.mark.parametrize("interval", [HOUR, 0.02])
def test_no_two_fetches_start_too_close_in_real_time(
    interval: float, fetches: str
) -> None:
    calls = 0

    def fetch() -> int:
        nonlocal calls
        calls += 1
        return calls

    source: Source[int] = Source(
        World("threads", fetches).fetch(fetch),
        interval=interval,
        timeout=LIMIT,
        cooldown=0.02,
    )

    def flood() -> None:
        while calls < 10:
            source.refresh(timeout=0.001)

    start = time.perf_counter()
    with Poller(source):
        callers = [threading.Thread(target=flood) for _ in range(3)]
        for caller in callers:
            caller.start()
        for caller in callers:
            caller.join(LIMIT)
        assert source.refresh(timeout=LIMIT).value > 10
        made, took = calls, time.perf_counter() - start
    # However late each was, the next came a whole cooldown after.
    assert made - 1 <= took / 0.0199


def test_a_poll_that_starts_late_holds_up_the_next() -> None:
    begun: list[int] = []

    async def fetch() -> None:
        assert source._running is not None
        begun.append(source._running.began[0])

    source = Source(fetch, interval=0.05, cooldown=0.05)

    async def main() -> None:
        async with Poller(source):
            await source.refresh_async()
            # The event loop is busy when the next falls due, for 20 ms more.
            time.sleep(0.07)
            while len(begun) < 5:
                await asyncio.sleep(0.001)

    asyncio.run(main())
    gaps = [after - before for before, after in itertools.pairwise(begun)]
    assert min(gaps) >= 0.05e9 - MOMENT


def test_the_cooldown_is_checked() -> None:
    with pytest.raises(ValueError, match="cooldown must be more than 0 seconds"):
        Source(int, interval=1.0, cooldown=0)
    with pytest.raises(TypeError, match="cooldown must be a number of seconds"):
        Source(int, interval=1.0, cooldown="5")  # type: ignore[call-overload]
    with pytest.raises(ValueError, match=r"at most the interval, 1.0 s, but was 1.5"):
        Source(int, interval=1.0, cooldown=1.5)
    with pytest.raises(TypeError, match="cooldown are for a source that fetches"):
        Source(cooldown=5.0)  # type: ignore[call-overload]
    Source(int, interval=1.0, cooldown=1.0)
