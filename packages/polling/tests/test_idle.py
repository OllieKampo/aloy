"""The idle timeout: a source that nobody reads is not polled."""

import asyncio
import gc
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import ManualClock, Poller, Reading, Source

from .worlds import LIMIT, World, four_ways, time_of, wait_until


@four_ways
async def test_a_source_that_nobody_reads_stops_until_it_is_read(world: World) -> None:
    # As in the design's table.
    upstream = world.upstream()
    report = Source(upstream, interval=5.0, idle_timeout=10.0)
    async with world.polling(report):
        await world.advance(7.0)
        report.latest()
        await world.advance(5.0)
        report.latest()
        await world.advance(48.0)
        # It was last read at 12 s, and the poll due at 25 s was not made.
        assert upstream.calls == [0.0, 5.0, 10.0, 15.0, 20.0]
        # The one who wakes it is not kept waiting, and gets what there is.
        first = report.latest()
        assert (first.value, first.age) == (5, 40.0)
        await world.advance(0)
        assert (report.latest().value, report.latest().age) == (6, 0.0)
        await world.advance(5.0)
    assert upstream.calls[5:] == [60.0, 65.0]


@four_ways
async def test_a_poll_due_as_the_time_runs_out_is_not_made(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=5.0, idle_timeout=10.0)
    async with world.polling(source):
        await world.advance(9.0)
        assert upstream.calls == [0.0, 5.0]
        await world.advance(1.0)
        assert upstream.calls == [0.0, 5.0]


@four_ways
async def test_waking_polls_no_faster_than_the_interval(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, idle_timeout=4.0)
    async with world.polling(source):
        # Its time has run out each time, and no poll was missed.
        for _ in range(3):
            await world.advance(3.0)
            source.latest()
        await world.advance(1.0)
        assert upstream.calls == [0.0, 10.0]
        await world.advance(11.0)
        # This time one was, at 20 s. The count starts again from here.
        source.latest()
        await world.advance(0)
        assert upstream.calls == [0.0, 10.0, 21.0]
        await world.advance(9.0)
        source.latest()
        await world.advance(1.0)
        assert upstream.calls == [0.0, 10.0, 21.0, 31.0]


READS: dict[str, Callable[[World, Source[int]], Any]] = {
    "latest": lambda world, source: source.latest(),
    "get": lambda world, source: source.get(max_age=1e9),
    "get_async": lambda world, source: source.get_async(max_age=1e9),
    "refresh": lambda world, source: source.refresh(timeout=0),
    "refresh_async": lambda world, source: source.refresh_async(timeout=0),
    "wait_for": lambda world, source: source.wait_for(bool, timeout=None),
    "wait_for_async": lambda world, source: source.wait_for_async(bool, timeout=None),
    "subscribe": lambda world, source: source.subscribe(lambda _: None),
    "updates": lambda world, source: source.updates(),
}


@pytest.mark.parametrize("fetches", ["def", "async def"])
@pytest.mark.parametrize("read", READS)
def test_any_read_wakes_a_source(read: str, fetches: str) -> None:
    on_loop = read.endswith("_async")
    world = World("asyncio" if on_loop else "threads", fetches)
    upstream = world.upstream()
    source = Source(upstream, interval=5.0, idle_timeout=5.0)
    # Only a stored value that is fresh will do for `wait_for`.
    source._fresh_for = 1e9

    async def test() -> None:
        async with world.polling(source):
            await world.advance(60.0)
            assert upstream.calls == [0.0]
            begun = READS[read](world, source)
            if on_loop:
                begun = await begun
            await world.until(lambda: len(upstream.calls) == 2)
            assert upstream.calls == [0.0, 60.0]
            await world.advance(4.0)
            del begun

    world.run(test())


@four_ways
async def test_a_call_that_wakes_a_source_waits_for_one_fetch(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=5.0, idle_timeout=5.0)
    async with world.polling(source):
        await world.advance(60.0)
        reading = await world.call(source, "refresh")
        assert (reading.value, reading.age) == (2, 0.0)
        await world.advance(60.0)
        reading = await world.call(source, "get", max_age=1.0)
        assert (reading.value, reading.age) == (3, 0.0)
        assert upstream.calls == [0.0, 60.0, 120.0]


@four_ways
async def test_what_is_no_read_wakes_nothing(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, name="report", interval=5.0, idle_timeout=5.0)
    async with world.polling(source) as poller:
        await world.advance(60.0)
        source.push(-1)
        assert repr(source) == "<Source 'report', every 5.0 s, fresh>"
        # A probe that asks each few seconds must not keep it polled.
        assert await world.call(poller, "wait_until_ready", 0)
        await world.advance(60.0)
        assert upstream.calls == [0.0]


@four_ways
async def test_a_fetch_that_reads_its_own_source_keeps_it_not_awake(
    world: World,
) -> None:
    seen: list[str] = []

    def look() -> int:
        seen.append(source.latest().status)
        other.latest()
        return len(seen)

    upstream = world.upstream()
    other = Source(upstream, interval=5.0, idle_timeout=5.0)
    source: Source[int] = Source(world.fetch(look), interval=4.0, idle_timeout=10.0)
    async with world.polling(source, other):
        await world.advance(100.0)
    assert seen == ["empty", "fresh", "fresh"]
    # Another source's fetch is a reader like any other: the last was at 8 s.
    assert upstream.calls == [0.0, 5.0, 10.0]


@four_ways
async def test_a_subscription_keeps_a_source_awake_until_it_closes(
    world: World,
) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, idle_timeout=15.0)
    heard: list[Reading[int]] = []
    async with world.polling(source):
        with source.subscribe(heard.append):
            await world.advance(42.0)
        # The countdown starts here, and ends at 57 s.
        await world.advance(100.0)
        assert upstream.calls == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    assert [reading.value for reading in heard] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("end", ["close", "drop", "cycle"])
def test_a_stream_keeps_a_source_awake_until_it_is_closed_or_dropped(end: str) -> None:
    clock = ManualClock()
    world = World("asyncio", "def")
    world.clock = clock
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, idle_timeout=15.0)

    async def main() -> None:
        async with Poller(source, clock=clock):
            await clock.advance_async(0)
            stream = source.updates()
            assert (await anext(stream)).value == 1
            # Whoever reads it is busy for long, and has not left.
            await clock.advance_async(42.0)
            assert (await anext(stream)).value == 5
            await clock.advance_async(20.0)
            if end == "close":
                await stream.aclose()
            elif end == "cycle":
                loop = [stream]
                loop.append(loop)  # type: ignore[arg-type]
                stream._loop = loop  # type: ignore[attr-defined]
                del loop
            if end != "close":
                del stream
                gc.collect()
            await clock.advance_async(100.0)
            assert not source._streams

    asyncio.run(main())
    # The countdown starts as it goes, at 62 s.
    assert upstream.calls == [10.0 * k for k in range(8)]


def test_a_stream_made_before_the_poller_starts_keeps_a_source_awake() -> None:
    clock = ManualClock()
    calls: list[int] = []
    source = Source(lambda: calls.append(1), interval=1.0, idle_timeout=2.0)

    async def main() -> None:
        stream = source.updates()
        async with Poller(source, clock=clock):
            await clock.advance_async(0)
            await anext(stream)
            await clock.advance_async(10.0)
            assert len(calls) == 11

    asyncio.run(main())


def test_a_stream_that_has_ended_keeps_nothing_awake() -> None:
    clock = ManualClock()
    calls: list[int] = []
    source = Source(lambda: calls.append(1), interval=1.0, idle_timeout=2.0)
    poller = Poller(source, clock=clock)

    async def main() -> None:
        before = source.updates()
        async with poller:
            await clock.advance_async(0)
            during = source.updates()
            await anext(before)
            await anext(during)
        async with poller:
            await clock.advance_async(10.0)
            # Each had ended when the poller stopped, though none was told.
            assert len(calls) == 3
            assert [each.status async for each in before] == ["stale"]
            assert [each.status async for each in during] == ["stale"]
            await clock.advance_async(10.0)
            assert len(calls) == 3

    asyncio.run(main())


@four_ways
async def test_a_call_that_waits_keeps_a_source_awake(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=1.0, idle_timeout=2.0)
    async with world.polling(source):
        begun = world.begin(source, "wait_for", lambda n: n > 20, timeout=None)
        await world.heard(source, 1)
        await world.advance(20.0)
        assert (await world.result(begun)).value == 21
        await world.advance(20.0)
        assert len(upstream.calls) == 22


@four_ways
async def test_waiting_for_a_value_keeps_a_source_awake(world: World) -> None:
    upstream = world.upstream()
    upstream.fails = OSError()
    source = Source(upstream, interval=1.0, idle_timeout=2.0)
    async with world.polling(source) as poller:
        await world.advance(10.0)
        assert upstream.calls == [0.0, 1.0]
        begun = world.begin(poller, "wait_until_ready", None)
        await world.heard(source, 1)
        await world.advance(10.0)
        upstream.fails = None
        await world.advance(1.0)
        assert await world.result(begun)
        assert upstream.calls[1:4] == [1.0, 10.0, 11.0]


def test_time_stands_still_until_a_call_has_let_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock, calls = ManualClock(), []

    def fetch() -> int:
        calls.append(time_of(clock))
        return len(calls)

    source = Source(fetch, interval=1.0, idle_timeout=5.0)
    let_go = source._ignore

    def slowly(ear: Any) -> None:
        time.sleep(0.05)
        let_go(ear)

    monkeypatch.setattr(source, "_ignore", slowly)
    with Poller(source, clock=clock), ThreadPoolExecutor(1) as pool:
        clock.advance(0)
        waiting = pool.submit(source.wait_for, lambda count: count == 11, timeout=None)
        wait_until(lambda: bool(source._ears))
        clock.advance(100.0)
        assert waiting.result(LIMIT).value == 11
    # The last is from 4 s after it was let go, at 10 s.
    assert calls == [float(each) for each in range(15)]


@four_ways
async def test_a_slow_fetch_counts_from_when_its_caller_leaves(world: World) -> None:
    upstream = world.upstream(takes=5.0)
    source = Source(upstream, interval=6.0, idle_timeout=2.0)
    async with world.polling(source):
        await world.advance(5.0)
        begun = world.begin(source, "refresh")
        await world.heard(source, 1)
        await world.advance(5.0)
        assert (await world.result(begun)).value == 2
        # Its next poll is due 1 s after the call was answered.
        await world.advance(1.0)
        assert upstream.calls == [0.0, 5.0, 11.0]


def test_a_refresh_is_a_read_while_a_fetch_hangs() -> None:
    clock = ManualClock()
    calls: list[float] = []

    def fetch() -> None:
        calls.append(clock._hand.now() / 1e9)
        if len(calls) == 1:
            clock.sleep(20.5)

    source = Source(fetch, interval=1.0, timeout=1.0, idle_timeout=5.0)
    with Poller(source, clock=clock):
        for _ in range(20):
            clock.advance(1.0)
            # It returns at once, since no fetch can come.
            source.refresh()
        clock.advance(4.0)
    assert calls == [0.0, 21.0, 22.0, 23.0, 24.0]


@four_ways
async def test_a_source_starts_awake_each_time(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=5.0, idle_timeout=1.0)
    async with world.polling(source) as poller:
        await world.advance(20.0)
        poller.remove(source)
        await world.advance(20.0)
        assert source.latest().age == 40.0
        poller.add(source)
        await world.advance(20.0)
    async with world.running(poller):
        await world.advance(20.0)
    assert upstream.calls == [0.0, 40.0, 60.0]


@four_ways
async def test_a_source_that_sleeps_can_be_removed(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=5.0, idle_timeout=1.0)
    async with world.polling(source) as poller:
        await world.advance(20.0)
        poller.remove(source)
        # Nothing runs it, so a read wakes nothing.
        source.latest()
        await world.advance(20.0)
        assert upstream.calls == [0.0]


@pytest.mark.parametrize("fetches", ["def", "async def"])
@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_reads_race_with_falling_asleep(program: str, fetches: str) -> None:
    world = World(program, fetches)
    count = 0

    def fetch() -> int:
        nonlocal count
        count += 1
        return count

    source: Source[int] = Source(world.fetch(fetch), interval=0.002, idle_timeout=0.001)

    done = threading.Event()

    def read() -> None:
        while not done.is_set():
            source.latest()
            time.sleep(0)

    async def main() -> None:
        poller = Poller(source)
        async with world.running(poller):
            readers = [threading.Thread(target=read) for _ in range(3)]
            for reader in readers:
                reader.start()
            await world.until(lambda: count > 50)
            done.set()
            for reader in readers:
                reader.join()
            # It falls asleep, and one read is always enough to wake it.
            for _ in range(20):
                await world.until(lambda: source._asleep)
                seen = count
                source.latest()
                await world.until(lambda seen=seen: count > seen)

    world.run(main())


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.tuples(st.integers(0, 12), st.booleans()), min_size=1, max_size=12),
    st.integers(1, 6),
    st.integers(1, 9),
)
def test_polls_match_a_model(
    steps: list[tuple[int, bool]], interval: int, idle: int
) -> None:
    clock = ManualClock()
    calls: list[float] = []
    source = Source(
        lambda: calls.append(clock._hand.now() / 1e9),
        interval=float(interval),
        idle_timeout=float(idle),
    )
    expected: list[float] = []
    now, read, due, asleep = 0, 0, 0, False
    with Poller(source, clock=clock):
        for seconds, reads in steps:
            clock.advance(float(seconds))
            now += seconds
            while not asleep and due <= now:
                if due - read >= idle:
                    asleep = True
                else:
                    expected.append(due)
                    due += interval
            if reads:
                source.latest()
                read = now
                if asleep:
                    asleep, due = False, now + interval
                    expected.append(now)
        clock.advance(0)
    assert calls == expected


def test_the_idle_timeout_is_checked() -> None:
    with pytest.raises(ValueError, match="idle_timeout must be more than 0 seconds"):
        Source(int, interval=1.0, idle_timeout=0)
    with pytest.raises(TypeError, match="idle_timeout must be a number of seconds"):
        Source(int, interval=1.0, idle_timeout="5")  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="idle_timeout and cooldown are for a source"):
        Source(idle_timeout=5.0)  # type: ignore[call-overload]


def test_a_read_always_wakes_a_source_however_short_its_time() -> None:
    source = Source(time.monotonic, interval=0.01, timeout=LIMIT, idle_timeout=1e-9)
    with Poller(source) as poller:
        assert poller.wait_until_ready(LIMIT)
        for count in range(1, 5):
            wait_until(lambda: source._asleep)
            assert source._held.number == count
            source.latest()
            wait_until(lambda count=count: source._held.number > count)


def test_a_source_wakes_in_real_time() -> None:
    # A fetch can take longer than the interval on a machine that is busy.
    source = Source(time.monotonic, interval=0.02, timeout=LIMIT, idle_timeout=0.05)
    with Poller(source):
        wait_until(lambda: source._asleep)
        last = source._held.number
        time.sleep(0.05)
        assert source._held.number == last
        source.get(max_age=0.0, timeout=LIMIT)
        assert source._held.number > last
        source.wait_for(lambda _: source._held.number > last + 5, timeout=LIMIT)
        wait_until(lambda: source._asleep)
