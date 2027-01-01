"""Callbacks that hear each reading, on threads and on asyncio."""

import asyncio
import contextlib
import contextvars
import copy
import functools
import gc
import logging
import pickle
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import ManualClock, Poller, Reading, Source

from .test_updates import Listener, Seen, brief
from .worlds import HOUR, LIMIT, World, four_ways, time_of, wait_until


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


class Heard(list[Seen]):
    """A callback that keeps what it is given."""

    def __call__(self, reading: Reading[Any]) -> None:
        self.append(brief(reading))

    def take(self) -> list[Seen]:
        taken = list(self)
        self.clear()
        return taken


@four_ways
async def test_a_callback_hears_each_reading(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    heard = Heard()
    async with world.polling(source):
        await world.advance(4.0)
        source.subscribe(heard)
        await world.advance(0)
        # First the one that is stored.
        assert heard.take() == [(1, 4.0, "fresh")]
        await world.advance(20.0)
        assert heard.take() == [(2, 0.0, "fresh"), (3, 0.0, "fresh")]
        for value in (-1, -2, -2):
            source.push(value)
        await world.advance(0)
        assert [value for value, *_ in heard.take()] == [-1, -2, -2]
        upstream.fails = ConnectionError("no route")
        await world.advance(26.0)
        failed = (-2, ConnectionError)
        assert heard.take() == [
            (failed, 6.0, "fresh"),
            (failed, 16.0, "fresh"),
            # Nothing was fetched, and yet its status is another.
            (failed, 20.0, "stale"),
            (failed, 26.0, "stale"),
        ]
        await world.advance(5.0)
        assert heard.take() == []


@four_ways
async def test_a_callback_hears_only_what_changed_if_asked(world: World) -> None:
    source: Source[Any] = Source(fresh_for=5.0)
    heard = Heard()
    source.subscribe(heard, changed=True)
    async with world.polling(source):
        for value in (1, 1, 1.0, 2, 1):
            source.push(value)
        await world.advance(7.0)
        source.push(1)
        await world.advance(1.0)
    assert heard == [
        (1, 0.0, "fresh"),
        (2, 0.0, "fresh"),
        (1, 0.0, "fresh"),
        (1, 5.0, "stale"),
        (1, 0.0, "fresh"),
    ]


@four_ways
async def test_a_poll_due_as_a_value_turns_stale_comes_first(world: World) -> None:
    source = Source(world.upstream(), interval=10.0, fresh_for=10.0)
    heard = Heard()
    source.subscribe(heard)
    async with world.polling(source):
        await world.advance(20.0)
    assert heard == [(1, 0.0, "fresh"), (2, 0.0, "fresh"), (3, 0.0, "fresh")]


@pytest.mark.parametrize("fresh_for", [0.1, 0.3, 0.7, 1.1, 1e-3, 123.456, 1e9])
def test_a_value_turns_stale_to_the_nanosecond(
    clock: ManualClock, fresh_for: float
) -> None:
    source: Source[int] = Source(fresh_for=fresh_for)
    heard = Heard()
    source.subscribe(heard)
    with Poller(source, clock=clock):
        source.push(1)
        clock.advance(fresh_for)
        assert [status for *_, status in heard.take()] == ["fresh", "stale"]
        source.push(2)
        clock.advance(fresh_for - 1e-6)
        assert [status for *_, status in heard.take()] == ["fresh"]
        clock.advance(1e-6)
        assert [status for *_, status in heard.take()] == ["stale"]


@four_ways
async def test_a_callback_does_not_hear_of_a_fetch_that_is_dropped(
    world: World,
) -> None:
    source = Source(world.upstream(takes=2.0), interval=10.0)
    heard = Heard()
    source.subscribe(heard)
    async with world.polling(source):
        listener = Listener(world, source)
        await world.heard(source, 1)
        await world.advance(1.0)
        source.push(-1)
        await world.advance(5.0)
        await listener.has((-1, 0.0, "fresh"))
    assert heard == [(-1, 0.0, "fresh")]


def test_what_waits_for_a_poller_is_called_for_in_order() -> None:
    for _ in range(100):
        sources: list[Source[int]] = [Source() for _ in range(5)]
        heard: list[Reading[int]] = []
        for source in sources:
            source.subscribe(heard.append)
        # The first to be taken by the poller has the last of them.
        for value in range(50):
            sources[-value % 5].push(value)
        with Poller(*sources):
            pass
        assert [reading.value for reading in heard] == list(range(50))


@four_ways
async def test_callbacks_run_one_at_a_time_in_the_order_readings_came(
    world: World,
) -> None:
    sources: list[Source[int]] = [Source(name=str(number)) for number in range(3)]
    heard: list[tuple[str, int]] = []
    running = threading.Lock()

    def note(name: str, reading: Reading[int]) -> None:
        assert running.acquire(blocking=False)
        heard.append((name, reading.value))
        time.sleep(0.0001)
        running.release()

    for source in sources:
        source.subscribe(functools.partial(note, source.name))
        source.subscribe(functools.partial(note, source.name + "b"))
    # What comes before the poller starts waits for it, in the same order.
    expected = []
    for value in range(30):
        source = sources[value * 7 % 3]
        source.push(value)
        expected += [(source.name, value), (source.name + "b", value)]
    async with world.polling(*sources):
        for value in range(30, 60):
            source = sources[value * 5 % 3]
            source.push(value)
            expected += [(source.name, value), (source.name + "b", value)]
        await world.advance(0)
        assert heard == expected


@four_ways
async def test_a_callback_that_raises_is_logged_and_skipped(world: World) -> None:
    source: Source[int] = Source(name="count")
    heard = Heard()

    def fails(reading: Reading[int]) -> None:
        raise ValueError(f"no {reading.value} here")

    async def is_awaited(reading: Reading[int]) -> None: ...

    source.subscribe(fails)
    source.subscribe(lambda reading: is_awaited(reading))
    source.subscribe(heard)
    async with world.polling(source):
        source.push(1)
        source.push(2)
        await world.advance(0)
        assert heard == [(1, 0.0, "fresh"), (2, 0.0, "fresh")]
    records = [
        record for record in world.log.records if record.levelno >= logging.ERROR
    ]
    assert [record.name for record in records] == ["aloy.polling"] * 4
    assert all("callback of source 'count' raised" in r.message for r in records)
    errors = [str(record.exc_info[1]) for record in records if record.exc_info]
    assert errors[0] == "no 1 here"
    assert "Iterate over source.updates() instead" in errors[1]


@four_ways
async def test_a_subscription_that_is_closed_hears_no_more(world: World) -> None:
    source: Source[int] = Source()
    heard, other = Heard(), Heard()
    async with world.polling(source):
        source.subscribe(other)
        with source.subscribe(heard) as subscription:
            source.push(1)
            await world.advance(0)
        source.push(2)
        await world.advance(0)
        assert heard == [(1, 0.0, "fresh")]
        assert other == [(1, 0.0, "fresh"), (2, 0.0, "fresh")]
        subscription.close()

        def once(reading: Reading[int]) -> None:
            heard(reading)
            itself.close()

        heard.clear()
        itself = source.subscribe(once)
        source.push(3)
        await world.advance(0)
        assert len(heard) == 1
    assert len(source._subscribers) == 1


@four_ways
async def test_one_that_is_closed_before_its_turn_is_not_called(world: World) -> None:
    source: Source[int] = Source()
    heard = Heard()
    first = source.subscribe(lambda _: (first.close(), second.close()))
    second = source.subscribe(heard)
    async with world.polling(source):
        source.push(1)
        source.push(2)
        await world.advance(0)
    assert heard == []
    assert not source._subscribers


@four_ways
async def test_leaving_the_block_first_calls_back_for_what_has_come(
    world: World,
) -> None:
    source: Source[int] = Source()
    heard: list[int] = []

    def slow(reading: Reading[int]) -> None:
        time.sleep(0.001)
        heard.append(reading.value)

    source.subscribe(slow)
    for _ in range(2):
        async with world.polling(source):
            for value in range(20):
                source.push(value)
        assert heard == list(range(20))
        heard.clear()
        # Nothing that has stopped holds its clock up.
        await world.advance(1.0)
        # What comes now waits for the next to start.
        source.push(20)
        assert heard == []
        async with world.polling(source):
            pass
        assert heard == [20]
        heard.clear()


@four_ways
async def test_a_callback_that_feeds_itself_does_not_keep_the_block_open(
    world: World,
) -> None:
    source: Source[int] = Source()
    source.subscribe(lambda reading: source.push(reading.value + 1))
    async with world.polling(source):
        source.push(0)
    # The last one waits for a poller to run.
    assert source.latest().value >= 1


def test_leaving_the_block_can_be_cut_short(clock: ManualClock) -> None:
    source: Source[int] = Source()
    heard: list[int] = []
    source.subscribe(lambda reading: heard.append(reading.value))

    async def main() -> None:
        async def poll() -> None:
            async with Poller(source):
                for value in range(50):
                    source.push(value)

        task = asyncio.create_task(poll())
        while not heard:
            await asyncio.sleep(0)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        count = len(heard)
        assert count < 50
        await asyncio.sleep(0.01)
        assert len(heard) == count
        # Nothing is lost, and the next poller goes on from there.
        async with Poller(source):
            pass

    asyncio.run(main())
    assert heard == list(range(50))


@four_ways
async def test_a_callback_far_behind_loses_the_oldest(world: World) -> None:
    source: Source[int] = Source(name="count")
    heard: list[int] = []
    begun, free = threading.Event(), threading.Event()
    free.set()

    def note(reading: Reading[int]) -> None:
        begun.set()
        assert free.wait(LIMIT)
        heard.append(reading.value)

    def warnings() -> int:
        return sum("is 1000 readings behind" in r.message for r in world.log.records)

    source.subscribe(note)
    for value in range(1500):
        source.push(value)
    async with world.polling(source):
        await world.advance(0)
        assert heard == list(range(500, 1500))
        assert warnings() == 1
        heard.clear()
        for value in range(900):
            source.push(value)
        await world.advance(0)
        assert (heard, warnings()) == (list(range(900)), 1)
        if world.on_loop:
            return
        # On threads, one that hangs is behind while the program goes on.
        heard.clear()
        begun.clear()
        free.clear()
        source.push(-1)
        assert begun.wait(LIMIT)
        for value in range(2500):
            source.push(value)
        free.set()
        await world.advance(0)
        assert heard == [-1, *range(1500, 2500)]
        assert warnings() == 2


@four_ways
async def test_a_value_that_turned_stale_before_the_start_is_told(
    world: World,
) -> None:
    source: Source[int] = Source(fresh_for=0.02)
    heard: list[str] = []
    source.push(1)
    source.subscribe(lambda reading: heard.append(reading.status))
    await world.until(lambda: source.latest().status == "stale")
    async with world.polling(source):
        await world.advance(0)
        assert heard == ["fresh", "stale"]
        await world.advance(1.0)
        # One who comes later is told once.
        late = Heard()
        source.subscribe(late)
        await world.advance(HOUR)
        assert [status for *_, status in late] == ["stale"]
        assert heard == ["fresh", "stale"]


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_a_value_turns_stale_in_real_time(program: str) -> None:
    quiet: Source[int] = Source(fresh_for=0.05)
    busy: Source[int] = Source(fresh_for=0.05)
    told: list[tuple[str, float]] = []
    began: list[float] = []
    quiet.subscribe(lambda reading: told.append((reading.status, time.perf_counter())))
    busy.subscribe(lambda reading: told.append((f"busy {reading.status}", 0.0)))

    async def main() -> None:
        async with Poller(quiet, busy):
            began.append(time.perf_counter())
            quiet.push(1)
            while len([status for status, _ in told if "busy" not in status]) < 2:
                busy.push(1)
                await asyncio.sleep(0.001)

    def run() -> None:
        with Poller(quiet, busy):
            began.append(time.perf_counter())
            quiet.push(1)
            while len([status for status, _ in told if "busy" not in status]) < 2:
                busy.push(1)
                time.sleep(0.001)

    if program == "asyncio":
        asyncio.run(asyncio.wait_for(main(), LIMIT))
    else:
        run()
    (first, _), (second, ended) = [each for each in told if "busy" not in each[0]]
    assert (first, second) == ("fresh", "stale")
    assert 0.05 <= ended - began[0] < LIMIT


@pytest.mark.parametrize("program", ["threads", "asyncio"])
@pytest.mark.parametrize("longest", [threading.TIMEOUT_MAX, 0.001])
def test_a_value_that_stays_fresh_for_ages_stops_no_callback(
    program: str, longest: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The longest that a thread can wait, which on Windows is 49 days.
    monkeypatch.setattr(threading, "TIMEOUT_MAX", longest)
    source: Source[int] = Source(fresh_for=1e300)
    heard: list[int] = []
    source.subscribe(lambda reading: heard.append(reading.value))

    async def main() -> None:
        async with Poller(source):
            for value in range(3):
                source.push(value)
                await asyncio.sleep(0.01)
                assert len(heard) == value + 1

    if program == "asyncio":
        asyncio.run(main())
        return
    with Poller(source):
        for value in range(3):
            source.push(value)
            wait_until(lambda value=value: len(heard) == value + 1)


@four_ways
async def test_a_callback_can_push_to_another_source(world: World) -> None:
    celsius = Source(world.upstream(), interval=5.0)
    doubled: Source[int] = Source()
    heard = Heard()
    celsius.subscribe(lambda reading: doubled.push(reading.value * 2, at=reading.at))
    doubled.subscribe(heard)
    async with world.polling(celsius, doubled):
        await world.advance(11.0)
    assert heard == [(2, 0.0, "fresh"), (4, 0.0, "fresh"), (6, 0.0, "fresh")]


def test_a_callback_can_wait_for_a_fetch_on_threads(clock: ManualClock) -> None:
    count = 0

    def fetch() -> int:
        nonlocal count
        count += 1
        clock.sleep(2.0)
        return count

    source = Source(fetch, interval=100.0)
    changed: Source[str] = Source()
    readings: list[Any] = []

    def look(_: object) -> None:
        readings.append((source.refresh().value, time_of(clock)))
        clock.sleep(1.0)
        readings.append(time_of(clock))

    changed.subscribe(look)
    with Poller(source, changed, clock=clock):
        clock.advance(50.0)
        changed.push("now")
        clock.advance(10.0)
        assert readings == [(2, 52.0), 53.0]
        assert time_of(clock) == 60.0


@four_ways
async def test_a_callback_cannot_advance_its_clock(world: World) -> None:
    source: Source[int] = Source()
    source.subscribe(lambda _: world.clock.advance(1.0))
    async with world.polling(source):
        source.push(1)
        await world.advance(0)
    (record,) = world.log.records
    assert record.exc_info is not None
    message = "would block the event loop" if world.on_loop else "or a callback runs"
    assert message in str(record.exc_info[1])


def test_a_callback_that_sleeps_does_not_outlast_its_poller(
    clock: ManualClock, caplog: pytest.LogCaptureFixture
) -> None:
    source: Source[int] = Source()
    heard: list[int] = []

    def slow(reading: Reading[int]) -> None:
        clock.sleep(10.0)
        heard.append(reading.value)

    source.subscribe(slow)
    with Poller(source, clock=clock):
        source.push(1)
        source.push(2)
        clock.advance(5.0)
    # The first was cut short, and the second had no time to sleep in.
    assert heard == [2]
    assert "while this was asleep" in str(caplog.records[0].exc_info)


@four_ways
async def test_a_callback_runs_with_no_trace_of_who_pushed(world: World) -> None:
    """A fetch that pushes must not seem to be what the callback runs in."""
    other: Source[int] = Source()
    upstream = world.upstream()
    found: list[bool] = []

    def fetch() -> int:
        other.push(1)
        return 1

    source = Source(world.fetch(fetch), interval=10.0)
    source.subscribe(lambda _: None)
    later = Source(upstream, interval=100.0)

    def look(_: object) -> None:
        # It would be refused in a fetch of this source.
        found.append(source.updates() is not None)

    other.subscribe(look)
    async with world.polling(source, other, later):
        await world.advance(0)
    assert found == [True]


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_a_callback_runs_in_the_context_that_its_poller_started_in(
    program: str,
) -> None:
    who = contextvars.ContextVar("who", default="nobody")
    source: Source[int] = Source()
    found: list[str] = []

    def note(_: object) -> None:
        found.append(who.get())
        who.set("callback")

    source.subscribe(note)

    async def main() -> None:
        async with Poller(source):
            who.set("pusher")
            source.push(1)
            source.push(2)

    who.set("poller")
    if program == "asyncio":
        asyncio.run(main())
    else:
        with Poller(source):
            who.set("pusher")
            source.push(1)
            source.push(2)
    assert found == ["poller", "poller"]


def test_sys_exit_in_a_callback_does_not_stop_the_others(
    clock: ManualClock, caplog: pytest.LogCaptureFixture
) -> None:
    source: Source[int] = Source()
    heard = Heard()

    def leave(_: object) -> None:
        raise SystemExit(1)

    source.subscribe(leave)
    source.subscribe(heard)
    with Poller(source, clock=clock):
        source.push(1)
        source.push(2)
        clock.advance(0)
        assert len(heard) == 2
    assert len(caplog.records) == 2


@pytest.mark.parametrize("callback", [None, "print", 3])
def test_what_is_no_callback_is_refused(callback: Any) -> None:
    source: Source[int] = Source()
    with pytest.raises(TypeError, match="callback must be a function of a reading"):
        source.subscribe(callback)


def test_an_async_callback_is_refused() -> None:
    async def note(reading: Reading[int]) -> None: ...

    source: Source[int] = Source()
    for callback in (note, functools.partial(note)):
        with pytest.raises(TypeError, match=r"async for reading in source\.updates"):
            source.subscribe(callback)
    assert not source._subscribers


def test_a_subscription_says_what_it_is_and_is_not_copied() -> None:
    source: Source[int] = Source(name="count")
    subscription = source.subscribe(lambda _: None)
    assert repr(subscription) == "<Subscription to 'count', open>"
    for copied in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError, match=r"Call source\.subscribe\(\.\.\.\) for"):
            copied(subscription)
    subscription.close()
    assert repr(subscription) == "<Subscription to 'count', closed>"


def test_a_poller_needs_no_thread_for_callbacks_until_one_is_called() -> None:
    def names() -> list[str]:
        return [thread.name for thread in threading.enumerate()]

    source: Source[int] = Source()
    with Poller(source):
        source.push(1)
        assert "aloy-polling-callbacks" not in names()
        source.subscribe(lambda _: None)
        assert "aloy-polling-callbacks" in names()
    assert "aloy-polling-callbacks" not in names()


def test_a_source_does_not_keep_its_poller(clock: ManualClock) -> None:
    source: Source[int] = Source(fresh_for=1.0)
    source.subscribe(lambda _: None)
    with Poller(source, clock=clock) as poller:
        source.push(1)
        gone = weakref.ref(poller._caller)
    del poller
    gc.collect()
    assert gone() is None


def expected(steps: list[tuple[str, int]]) -> list[list[Seen]]:
    """What a source with ``fresh_for=5`` tells in each step."""
    told, now, value = [], 0, None
    at, stale = 0, False
    for number, (step, amount) in enumerate(steps):
        news: list[Seen] = []
        if step == "advance":
            now += amount
            if value is not None and not stale and now - at >= 5:
                stale = True
                news.append((value, 5.0, "stale"))
        elif value is None or now - amount >= at:
            value, at, stale = number, now - amount, amount >= 5
            news.append((value, float(amount), "stale" if stale else "fresh"))
        told.append(news)
    return told


@given(
    steps=st.lists(
        st.one_of(
            st.tuples(st.just("advance"), st.integers(0, 9)),
            st.tuples(st.just("push"), st.integers(0, 7)),
        ),
        max_size=20,
    ),
    program=st.sampled_from(["threads", "asyncio"]),
)
@settings(deadline=None, max_examples=100)
def test_both_ways_to_listen_match_a_model(
    steps: list[tuple[str, int]], program: str
) -> None:
    world = World(program, "def")
    source: Source[int] = Source(fresh_for=5.0)
    heard = Heard()

    async def main() -> None:
        async with world.polling(source):
            source.subscribe(heard)
            listener = Listener(world, source)
            await world.heard(source, 1)
            for number, ((step, amount), news) in enumerate(
                zip(steps, expected(steps), strict=True)
            ):
                if step == "advance":
                    await world.advance(float(amount))
                else:
                    at = world.clock._hand.wall() - timedelta(seconds=amount)
                    source.push(number, at=at)
                    await world.advance(0)
                assert heard.take() == news
                await listener.has(*news)

    world.run(main())


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_no_reading_is_lost_or_out_of_order_between_threads(program: str) -> None:
    sources: list[Source[tuple[int, int]]] = [Source() for _ in range(2)]
    heard: list[list[tuple[int, int]]] = [[], []]
    for source, seen in zip(sources, heard, strict=True):
        source.subscribe(lambda reading, seen=seen: seen.append(reading.value))
    # Never more than a callback can be behind.
    room = threading.Semaphore(900)
    sources[0].subscribe(lambda _: room.release())
    sources[1].subscribe(lambda _: room.release())

    def push(name: int) -> None:
        for number in range(1000):
            assert room.acquire(timeout=LIMIT)
            sources[number % 2].push((name, number))

    async def main(pool: ThreadPoolExecutor) -> None:
        async with Poller(*sources):
            loop = asyncio.get_running_loop()
            await asyncio.gather(
                *(loop.run_in_executor(pool, push, name) for name in range(3))
            )

    with ThreadPoolExecutor(3) as pool:
        if program == "asyncio":
            asyncio.run(asyncio.wait_for(main(pool), LIMIT))
        else:
            with Poller(*sources):
                for pusher in [pool.submit(push, name) for name in range(3)]:
                    pusher.result(LIMIT)
    for parity, seen in enumerate(heard):
        for name in range(3):
            numbers = [number for pusher, number in seen if pusher == name]
            assert numbers == list(range(parity, 1000, 2))
