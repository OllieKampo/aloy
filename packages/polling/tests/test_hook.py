"""What a poller tells its ``on_fetch`` hook, and when."""

import asyncio
import itertools
import threading
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from aloy.polling import FetchEvent, Poller, Source

from .worlds import HOUR, LIMIT, World, four_ways, wait_until

STEP = timedelta(microseconds=2)


@four_ways
async def test_the_hook_hears_of_each_fetch_once(world: World) -> None:
    events: list[FetchEvent] = []
    upstream = world.upstream(takes=2.0)
    source = Source(upstream, interval=10.0, timeout=5.0)
    poller = Poller(source, clock=world.clock, on_fetch=events.append)
    start = world.clock._hand.wall()

    async def heard(began: float, duration: float) -> FetchEvent:
        [event] = events
        events.clear()
        assert event.source is source
        assert abs(event.started - (start + timedelta(seconds=began))) < STEP
        assert event.duration == duration
        return event

    async with world.running(poller):
        await world.advance(1.0)
        assert events == []
        await world.advance(1.0)
        assert (await heard(0.0, 2.0)).error is None
        upstream.fails = ConnectionError("no route")
        await world.advance(10.0)
        assert (await heard(10.0, 2.0)).error is upstream.fails
        # What a push has made old news took as long all the same.
        await world.advance(9.0)
        source.push(-1)
        await world.advance(1.0)
        assert (await heard(20.0, 2.0)).error is upstream.fails
        # Out of time at 35 s, and a blocking one is at an end 2 s later.
        upstream.takes = 7.0
        await world.advance(17.0)
        assert isinstance((await heard(30.0, 5.0)).error, TimeoutError)
        # A call has its fetch told of too, but not one that brings nothing.
        upstream.takes, upstream.fails = 0.0, None
        await world.call(source, "refresh")
        await world.advance(0.0)
        assert (await heard(39.0, 0.0)).error is None
        await world.call(source, "get")
        await world.advance(0.0)
        assert events == []


@four_ways
async def test_a_fetch_cut_short_is_not_told_of(world: World) -> None:
    events: list[FetchEvent] = []
    gone = Source(world.upstream(takes=5.0), name="gone", interval=10.0)
    stays = Source(world.upstream(takes=5.0), name="stays", interval=10.0)
    poller = Poller(gone, stays, clock=world.clock, on_fetch=events.append)
    async with world.running(poller):
        await world.advance(1.0)
        poller.remove(gone)
        await world.advance(10.0)
        assert [event.source for event in events] == [stays]
    await world.advance(10.0)
    assert len(events) == 1


def test_a_fetch_left_running_is_told_of_as_its_time_runs_out() -> None:
    begun, end = threading.Event(), threading.Event()

    def fetch() -> None:
        begun.set()
        end.wait(LIMIT)

    source = Source(fetch, interval=HOUR, timeout=0.5)
    first: list[FetchEvent] = []
    then: list[FetchEvent] = []
    before = datetime.now(UTC)
    with Poller(source, on_fetch=first.append):
        assert begun.wait(LIMIT)
    after = datetime.now(UTC)
    with Poller(source, on_fetch=then.append):
        wait_until(lambda: len(then) == 1)
        end.set()
    assert first == []
    # The poll that it held up may have been told of too, by the end.
    event = then[0]
    assert isinstance(event.error, TimeoutError)
    # It counts from when the fetch began, under the first poller.
    slack = timedelta(seconds=0.1)
    assert before - slack <= event.started <= after + slack
    assert event.duration >= 0.5


@four_ways
async def test_a_hook_that_raises_stops_nothing(world: World) -> None:
    events: list[FetchEvent] = []

    def record(event: FetchEvent) -> None:
        events.append(event)
        raise ValueError(f"no metric for {event.source.name}")

    source = Source(world.upstream(), name="battery", interval=1.0)
    values: list[int] = []
    poller = Poller(source, clock=world.clock, on_fetch=record)
    async with world.running(poller):
        source.subscribe(lambda reading: values.append(reading.value))
        await world.advance(2.0)
    assert len(events) == 3
    assert values == [1, 2, 3]
    assert [each.getMessage() for each in world.log.records] == [
        "on_fetch raised for source 'battery'"
    ] * 3
    assert "no metric for battery" in world.log.text


@four_ways
async def test_a_hook_that_returns_an_awaitable_is_told_so(world: World) -> None:
    async def record(event: FetchEvent) -> None:
        raise AssertionError("nothing awaits this")

    source = Source(world.upstream(), interval=1.0)
    poller = Poller(source, clock=world.clock, on_fetch=lambda event: record(event))
    async with world.running(poller):
        await world.advance(0.0)
    assert "returned an awaitable" in world.log.text


@four_ways
async def test_the_hook_runs_where_callbacks_do_one_at_a_time(world: World) -> None:
    threads: set[int] = set()
    order: list[str] = []
    running = 0

    def note(what: str) -> None:
        nonlocal running
        assert running == 0
        running += 1
        threads.add(threading.get_ident())
        order.append(what)
        running -= 1

    names = ("a", "b", "c")
    sources = [
        Source(world.fetch(lambda: 1), name=name, interval=1.0) for name in names
    ]
    poller = Poller(
        *sources, clock=world.clock, on_fetch=lambda event: note(event.source.name)
    )
    async with world.running(poller):
        for source in sources:
            source.subscribe(lambda reading: note("callback"))
        await world.advance(3.0)
    counts = Counter(order)
    assert counts == {"a": 4, "b": 4, "c": 4, "callback": 12}
    assert len(threads) == 1
    assert (threading.get_ident() in threads) == world.on_loop


@four_ways
async def test_a_hook_can_use_what_it_is_told_of(world: World) -> None:
    source = Source(world.upstream(), interval=1.0)
    other = Source(world.upstream(), interval=1.0)
    seen: list[tuple[Any, str, bool]] = []

    def record(event: FetchEvent) -> None:
        reading = event.source.latest()
        seen.append((reading.value, event.source.health().state, poller.health().ok))
        poller.add(other)
        if len(seen) == 4:
            poller.remove(source)

    poller = Poller(source, clock=world.clock, on_fetch=record)
    async with world.running(poller):
        await world.advance(3.0)
        assert list(poller.health().sources) == ["Upstream"] or world.is_async
    assert len(poller.health().sources) == 1
    assert seen[0] == (1, "ok", True)
    # Another run tells the same hook.
    count = len(seen)
    async with world.running(poller):
        await world.advance(1.0)
    assert len(seen) == count + 2


def test_a_hook_that_is_far_behind_loses_the_oldest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    heard: list[int] = []
    goes_on = threading.Event()
    counts = itertools.count()

    def fetch() -> None:
        raise LookupError(next(counts))

    def record(event: FetchEvent) -> None:
        assert event.error is not None
        heard.append(event.error.args[0])
        goes_on.wait(LIMIT)

    source = Source(fetch, interval=HOUR)
    with Poller(source, on_fetch=record):
        wait_until(lambda: heard == [0])
        for _ in range(1010):
            source.refresh(timeout=LIMIT)
        goes_on.set()
        wait_until(lambda: heard == [0, *range(11, 1011)])
        # Once it has caught up, the next time is another.
        goes_on.clear()
        heard.clear()
        for _ in range(1002):
            source.refresh(timeout=LIMIT)
        goes_on.set()
    assert heard == [1011, *range(1013, 2013)]
    behind = [each.getMessage() for each in caplog.records if "behind" in each.msg]
    assert len(behind) == 2
    assert "on_fetch is 1000 fetches behind" in behind[0]


def test_every_fetch_is_told_of_in_real_time() -> None:
    calls = itertools.count()
    heard: Counter[Source[Any]] = Counter()
    last: dict[Source[Any], datetime] = {}
    began = datetime.now(UTC) - timedelta(seconds=1)

    def record(event: FetchEvent) -> None:
        heard[event.source] += 1
        # Those of one source come in order.
        assert event.started >= last.get(event.source, began) - timedelta(seconds=1)
        last[event.source] = event.started

    async def fetch() -> int:
        await asyncio.sleep(0)
        return next(calls)

    sources = [
        Source(fetch if place % 2 else lambda: next(calls), interval=0.005)
        for place in range(20)
    ]
    with Poller(*sources, on_fetch=record):
        wait_until(lambda: sum(heard.values()) > 1000)
    # All but those that the end cut short.
    assert 0 <= next(calls) - sum(heard.values()) <= len(sources)
    assert len(heard) == len(sources)


def test_with_no_hook_no_thread_is_started_for_one() -> None:
    def names() -> list[str]:
        return [thread.name for thread in threading.enumerate()]

    source = Source(lambda: 1, interval=HOUR)
    with Poller(source):
        source.refresh(timeout=LIMIT)
        assert "aloy-polling-callbacks" not in names()
    with Poller(source, on_fetch=lambda event: None):
        wait_until(lambda: "aloy-polling-callbacks" in names())


def test_the_hook_is_checked() -> None:
    async def record(event: FetchEvent) -> None: ...

    source = Source(lambda: 1, interval=1.0)
    with pytest.raises(TypeError, match="on_fetch is an async function"):
        Poller(source, on_fetch=record)
    with pytest.raises(TypeError, match="on_fetch must be a function"):
        Poller(source, on_fetch=[])  # type: ignore[arg-type]


def test_an_event_is_a_fixed_record() -> None:
    source = Source(lambda: 1, name="battery", interval=1.0)
    at = datetime(2026, 12, 31, tzinfo=UTC)
    event = FetchEvent(source=source, started=at, duration=0.5)
    assert event.error is None
    assert event == FetchEvent(source=source, started=at, duration=0.5)
    assert hash(event) == hash(FetchEvent(source=source, started=at, duration=0.5))
    assert "battery" in repr(event)
    failed, again, other = (
        FetchEvent(source=source, started=at, duration=0.5, error=ValueError(why))
        for why in ("no", "no", "yes")
    )
    assert failed == again != other
    assert hash(failed) == hash(again)
    assert failed not in (event, "battery")
    with pytest.raises(AttributeError):
        event.duration = 1.0  # type: ignore[misc]
