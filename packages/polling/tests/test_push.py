"""Values that are pushed into a source, with a fetch function or without."""

import asyncio
import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import EmptyReadingError, ManualClock, Poller, Source

from .worlds import HOUR, LIMIT, World, four_ways, time_of, wait_until


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


def ago(seconds: float) -> datetime:
    return datetime.now(UTC) - timedelta(seconds=seconds)


def wall(clock: ManualClock) -> datetime:
    """The date that a manual clock is at."""
    return clock._hand.wall()


def test_a_source_with_no_fetch_holds_what_is_pushed() -> None:
    source: Source[float] = Source(name="temperature")
    assert repr(source) == "<Source 'temperature', pushed, empty>"
    with pytest.raises(EmptyReadingError, match=r"nothing has been pushed to source"):
        source.latest().value  # noqa: B018
    before = datetime.now(UTC)
    source.push(21.5)
    reading = source.latest()
    assert (reading.value, reading.status, reading.error) == (21.5, "fresh", None)
    assert before <= reading.at <= datetime.now(UTC)
    assert 0 <= reading.age < LIMIT
    source.push(22.0)
    assert source.latest().value == 22.0
    assert repr(source) == "<Source 'temperature', pushed, fresh>"
    assert Source[int]().name == "pushed"


def test_a_pushed_value_turns_stale_only_if_the_source_says_when(
    clock: ManualClock,
) -> None:
    kept: Source[int] = Source(name="kept")
    watched: Source[int] = Source(name="watched", fresh_for=5.0)
    with Poller(kept, watched, clock=clock):
        kept.push(1)
        watched.push(1)
        clock.advance(4.9)
        assert watched.latest().status == "fresh"
        clock.advance(0.1)
        assert watched.latest().status == "stale"
        clock.advance(1000 * HOUR)
        assert kept.latest().status == "fresh"
        watched.push(2)
        assert (watched.latest().status, watched.latest().age) == ("fresh", 0.0)


@four_ways
async def test_a_source_with_no_fetch_answers_at_once(world: World) -> None:
    source: Source[int] = Source(fresh_for=1.0)
    for name in ("get", "refresh"):
        assert (await world.call(source, name)).status == "empty"
    async with world.polling(source):
        source.push(1)
        await world.advance(3.0)
        for name in ("get", "refresh"):
            reading = await world.call(source, name)
            assert (reading.value, reading.age, reading.status) == (1, 3.0, "stale")


@four_ways
async def test_a_push_reaches_the_calls_that_wait(world: World) -> None:
    upstream = world.upstream(takes=5.0)
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(0)
        waits = {
            "get": world.begin(source, "get"),
            "wait_for": world.begin(source, "wait_for", lambda v: v > 7, timeout=99.0),
            "refresh": world.begin(source, "refresh"),
        }
        await world.heard(source, 3)
        await world.advance(1.0)
        source.push(7)
        assert (await world.result(waits["get"])).value == 7
        source.push(8)
        reading = await world.result(waits["wait_for"])
        assert (reading.value, reading.age) == (8, 0.0)
        # A refresh was asked for a fetch, and waits for the one that began
        # after it was called.
        await world.advance(8.9)
        assert not waits["refresh"].done()
        await world.advance(0.1)
        assert (await world.result(waits["refresh"])).value == 2


@four_ways
async def test_get_takes_only_a_push_that_is_recent_enough(world: World) -> None:
    source = Source(world.upstream(takes=5.0), interval=100.0)
    async with world.polling(source):
        await world.advance(50.0)
        get = world.begin(source, "get", max_age=2.0)
        await world.heard(source, 1)
        source.push(-1, at=wall(world.clock) - timedelta(seconds=3))
        assert source.latest().value == -1
        await world.advance(4.0)
        assert not get.done()
        # Pushed after the call, so new enough for it whatever its age is now.
        source.push(-2, at=wall(world.clock) - timedelta(seconds=3))
        assert (await world.result(get)).value == -2


@four_ways
async def test_a_fetch_that_began_before_a_push_is_dropped(world: World) -> None:
    upstream = world.upstream(takes=2.0)
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(0)
        # At the very moment that the fetch began, and yet after it.
        source.push(-1)
        await world.advance(5.0)
        assert (source.latest().value, source.latest().age) == (-1, 5.0)

        upstream.fails = ConnectionError("no route")
        await world.advance(6.0)
        source.push(-2)
        await world.advance(4.0)
        reading = source.latest()
        assert (reading.value, reading.age, reading.error) == (-2, 4.0, None)

        # The next begins after it.
        await world.advance(7.0)
        assert source.latest().value == -2
        assert source.latest().error is upstream.fails
        upstream.fails = None
        await world.advance(10.0)
        assert (source.latest().value, source.latest().error) == (4, None)


@four_ways
async def test_a_fetch_that_runs_out_of_time_after_a_push_is_dropped(
    world: World,
) -> None:
    source = Source(world.upstream(takes=5.0), interval=10.0, timeout=3.0)
    async with world.polling(source):
        await world.advance(1.0)
        source.push(-1)
        await world.advance(3.0)
        assert (source.latest().value, source.latest().error) == (-1, None)
        await world.advance(10.0)
        assert isinstance(source.latest().error, TimeoutError)


@four_ways
async def test_get_does_not_share_a_fetch_that_a_push_made_old(world: World) -> None:
    upstream = world.upstream(takes=4.0)
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(1.0)
        source.push(-1)
        await world.advance(2.0)
        get = world.begin(source, "get", max_age=1.0)
        await world.heard(source, 1)
        await world.advance(1.0)
        assert not get.done()
        assert upstream.calls == [0.0, 4.0]
        await world.advance(4.0)
        assert (await world.result(get)).value == 2


@four_ways
async def test_get_goes_on_to_the_next_fetch_if_a_push_makes_its_own_old(
    world: World,
) -> None:
    upstream = world.upstream(takes=8.0)
    source = Source(upstream, interval=100.0)
    async with world.polling(source):
        await world.advance(5.0)
        get = world.begin(source, "get", max_age=1.0)
        await world.heard(source, 1)
        # Newer than what the fetch saw, and too old for the call.
        source.push(-1, at=wall(world.clock) - timedelta(seconds=4))
        await world.advance(3.0)
        assert source.latest().value == -1
        assert not get.done()
        assert upstream.calls == [0.0, 8.0]
        await world.advance(8.0)
        reading = await world.result(get)
        assert (reading.value, reading.age) == (2, 0.0)


@four_ways
async def test_polls_keep_their_rate_whatever_is_pushed(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        for _ in range(6):
            await world.advance(4.0)
            source.push(-1)
    assert upstream.calls == [0.0, 10.0, 20.0]


def test_at_says_how_old_a_value_is(clock: ManualClock) -> None:
    source = Source(lambda: 1, interval=10.0)
    source.push(-1, at=ago(HOUR))
    reading = source.latest()
    assert (reading.value, reading.status) == (-1, "stale")
    assert HOUR <= reading.age < HOUR + LIMIT
    with Poller(source, clock=clock) as poller:
        # It keeps its age on the poller's clock, and is ready.
        assert poller.wait_until_ready(timeout=0)
        assert HOUR <= source.latest().age < HOUR + LIMIT
        clock.advance(0)
        assert source.latest().value == 1
        # A seed that comes too late replaces nothing.
        source.push(-2, at=ago(HOUR))
        assert source.latest().value == 1


def test_values_are_ordered_by_when_they_were_obtained(clock: ManualClock) -> None:
    source: Source[str] = Source()
    with Poller(source, clock=clock):
        clock.advance(100.0)
        now = wall(clock)
        east = timezone(timedelta(hours=9))
        for value, seconds, held in [
            ("a", 50, "a"),
            ("b", 60, "a"),
            ("c", 40, "c"),
            ("d", 40, "d"),  # As new as the one held, and it came later.
            ("e", 40.000001, "d"),
            ("f", 0, "f"),
            ("g", 1, "f"),
        ]:
            source.push(value, at=(now - timedelta(seconds=seconds)).astimezone(east))
            assert source.latest().value == held, value
        assert (source.latest().at, source.latest().age) == (now, 0.0)
        assert source.latest().at.tzinfo is UTC


def test_a_value_from_the_future_is_new(clock: ManualClock) -> None:
    source: Source[int] = Source()
    with Poller(source, clock=clock):
        source.push(1, at=wall(clock) + timedelta(seconds=9))
        assert (source.latest().at, source.latest().age) == (wall(clock), 0.0)
        source.push(2)
        assert source.latest().value == 2


def test_values_with_one_time_are_all_stored() -> None:
    # In real time, where two reads of the clock differ.
    source: Source[int] = Source()
    at = ago(1.0)
    for value in range(1000):
        source.push(value, at=at)
        assert source.latest().value == value


def test_an_older_value_is_dropped_though_the_date_is_coarse(
    clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On Windows it can stand still for 16 ms, before Python 3.13.
    source: Source[int] = Source()
    with Poller(source, clock=clock):
        date = wall(clock)
        monkeypatch.setattr(clock._hand, "wall", lambda: date)
        source.push(1)
        clock.advance(0.01)
        source.push(2, at=date - timedelta(milliseconds=1))
        assert source.latest().value == 1


def test_a_clock_that_is_set_back_hides_no_value(
    clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    source: Source[int] = Source()
    with Poller(source, clock=clock):
        source.push(1)
        clock.advance(10.0)
        back = wall(clock) - timedelta(hours=1)
        monkeypatch.setattr(clock._hand, "wall", lambda: back)
        source.push(2, at=back - timedelta(seconds=0.5))
        assert (source.latest().value, source.latest().age) == (2, 0.5)


def test_an_error_stands_until_a_newer_value(clock: ManualClock) -> None:
    def fails() -> int:
        raise ConnectionError("no route")

    source = Source(fails, interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(5.0)
        # From before the fetch that failed, and still newer than nothing.
        source.push(1, at=wall(clock) - timedelta(seconds=6))
        assert source.latest().value == 1
        assert isinstance(source.latest().error, ConnectionError)
        source.push(2)
        assert (source.latest().value, source.latest().error) == (2, None)


@four_ways
async def test_wait_for_needs_no_poller_for_what_is_pushed(world: World) -> None:
    source: Source[int] = Source(name="count")
    with pytest.raises(TimeoutError, match=r"nothing has been pushed to source 'coun"):
        await world.call(source, "wait_for", bool, timeout=0.01)
    wait = world.begin(source, "wait_for", lambda value: value > 1, timeout=None)
    await world.heard(source, 1)
    source.push(1)
    source.push(2)
    assert (await world.result(wait)).value == 2

    # A poller that ran it releases the call, though more can be pushed.
    async with world.polling(source):
        wait = world.begin(source, "wait_for", lambda value: value > 2, timeout=None)
        await world.heard(source, 1)
    with pytest.raises(TimeoutError, match="before its poller stopped"):
        await world.result(wait)


@four_ways
async def test_wait_for_does_not_accept_a_push_that_is_stale(world: World) -> None:
    source: Source[int] = Source(fresh_for=10.0)
    async with world.polling(source):
        wait = world.begin(source, "wait_for", bool, timeout=20.0)
        await world.heard(source, 1)
        source.push(1, at=wall(world.clock) - timedelta(seconds=10))
        source.push(2, at=wall(world.clock) - timedelta(seconds=9))
        reading = await world.result(wait)
        assert (reading.value, reading.age) == (2, 9.0)


@four_ways
async def test_a_poller_is_ready_once_values_are_pushed(world: World) -> None:
    pushed: Source[int] = Source()
    fetched = Source(world.upstream(), interval=10.0)
    async with world.polling(pushed, fetched) as poller:
        await world.advance(0)
        assert not await world.call(poller, "wait_until_ready", 0)
        ready = world.begin(poller, "wait_until_ready", timeout=None)
        await world.heard(pushed, 1)
        pushed.push(1)
        assert await world.result(ready)

    empty: Source[int] = Source()
    async with world.polling(empty) as poller:
        ready = world.begin(poller, "wait_until_ready", timeout=None)
        await world.heard(empty, 1)
    assert not await world.result(ready)
    assert not await world.call(poller, "wait_until_ready", None)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Source(interval=1.0), "this one has no fetch function"),
        (lambda: Source(None, timeout=1.0), "Pass the function and not its result"),
        (lambda: Source(lambda: 1), "a source that fetches needs an interval"),
        (lambda: Source().push(asyncio.sleep(0)), "was pushed an awaitable"),
        (lambda: Source().push(1, at=12.5), "at must be a datetime"),
    ],
)
def test_a_mistake_says_what_to_write(make: Callable[[], Any], message: str) -> None:
    with pytest.raises(TypeError, match=message):
        make()


def test_a_time_with_no_zone_is_refused() -> None:
    source: Source[int] = Source()
    with pytest.raises(ValueError, match="at must have a time zone"):
        source.push(1, at=datetime(2026, 12, 27))
    assert source.latest().status == "empty"


Step = tuple[str, int]


@given(
    steps=st.lists(
        st.one_of(
            st.tuples(st.just("advance"), st.integers(0, 7)),
            # How long ago the value was obtained, or -1 to leave that out.
            st.tuples(st.just("push"), st.integers(-1, 9)),
            st.tuples(st.just("refresh"), st.just(0)),
        ),
        max_size=14,
    ),
    interval=st.integers(1, 6),
    takes=st.lists(st.integers(0, 6), min_size=1, max_size=4),
    fails=st.lists(st.booleans(), min_size=1, max_size=4),
    program=st.sampled_from(["threads", "asyncio"]),
)
@settings(deadline=None, max_examples=200)
def test_newer_never_loses_to_older(
    steps: list[Step], interval: int, takes: list[int], fails: list[bool], program: str
) -> None:
    world = World(program, "async def" if program == "asyncio" else "def")
    clock = world.clock
    # What is known, in the order it came: whether it was pushed, the value, and
    # the time from which it is known. A fetch is known by when it began.
    held: tuple[int, float] | None = None
    error: tuple[int, float] | None = None
    pushes: list[float] = []
    count = 0

    def end(value: int, began: float, before: int) -> None:
        nonlocal held, error
        # Each push with no time of its own came after what had begun by then.
        late = any(at > began for at in pushes) or len(news) > before
        if late:
            return
        if fails[value % len(fails)]:
            error = (value, began)
            return
        held, error = (value, time_of(clock)), None

    news: list[int] = []

    def begin() -> tuple[int, float, int]:
        nonlocal count
        count += 1
        return count, time_of(clock), len(news)

    def finish(begun: tuple[int, float, int]) -> int:
        end(*begun)
        if fails[begun[0] % len(fails)]:
            raise ConnectionError(begun[0])
        return begun[0]

    def fetch() -> int:
        begun = begin()
        clock.sleep(takes[begun[0] % len(takes)])
        return finish(begun)

    async def fetch_async() -> int:
        begun = begin()
        await clock.sleep_async(takes[begun[0] % len(takes)])
        return finish(begun)

    source: Source[int] = Source(
        fetch_async if world.is_async else fetch, interval=interval, timeout=1000.0
    )

    async def main() -> None:
        nonlocal held, error
        async with world.polling(source):
            await world.advance(0)
            for number, (step, amount) in enumerate(steps):
                if step == "advance":
                    await world.advance(amount)
                elif step == "refresh":
                    await world.call(source, "refresh", timeout=0)
                    await world.advance(0)
                else:
                    now = time_of(clock)
                    at = now - max(amount, 0)
                    if amount < 0:
                        source.push(-number)
                    else:
                        source.push(-number, at=wall(clock) - timedelta(seconds=amount))
                    if amount <= 0:
                        news.append(number)
                    pushes.append(at)
                    if held is None or at >= held[1]:
                        held = (-number, at)
                        if error is not None and (amount <= 0 or at > error[1]):
                            error = None
                reading = source.latest()
                if held is None:
                    assert reading.status == "empty"
                else:
                    assert (reading.value, reading.age) == (
                        held[0],
                        time_of(clock) - held[1],
                    )
                if error is None:
                    assert reading.error is None
                else:
                    assert reading.error is not None
                    assert reading.error.args == (error[0],)

    world.run(main())


def test_pushes_from_many_threads_are_never_undone() -> None:
    fetched = 0

    def fetch() -> tuple[str, int]:
        nonlocal fetched
        fetched += 1
        time.sleep(0.0005)
        return ("fetch", fetched)

    source: Source[tuple[Any, int]] = Source(fetch, interval=0.001)
    stop = threading.Event()

    def push(name: int) -> None:
        for number in range(300):
            source.push((name, number))

    def read() -> int:
        seen: dict[Any, int] = {}
        last = datetime.min.replace(tzinfo=UTC)
        ending = False
        while not ending:
            # Once more after the last push, for a thread that starts late.
            ending = stop.is_set()
            reading = source.latest()
            if reading.status == "empty":
                continue
            name, number = reading.value
            assert number >= seen.get(name, 0)
            assert reading.at >= last
            seen[name], last = number, reading.at
        return len(seen)

    with Poller(source), ThreadPoolExecutor(6) as pool:
        readers = [pool.submit(read) for _ in range(2)]
        waits = pool.submit(
            source.wait_for, lambda value: value[1] == 299, timeout=LIMIT
        )
        wait_until(lambda: bool(source._ears))
        pushers = [pool.submit(push, name) for name in range(3)]
        for pusher in pushers:
            pusher.result(LIMIT)
        assert waits.result(LIMIT).value[1] == 299
        stop.set()
        assert all(reader.result(LIMIT) for reader in readers)
    assert math.isfinite(source.latest().age)
