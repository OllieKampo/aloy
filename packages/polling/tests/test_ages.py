"""Values that are some seconds old as they come, from a fetch or a push."""

import asyncio
import copy
import math
import pickle
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import (
    EmptyReadingError,
    Fetched,
    FetchEvent,
    ManualClock,
    Poller,
    Reading,
    Source,
)

from .worlds import LIMIT, World, four_ways, time_of


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


class Replies:
    """What a fetch gives: each of these in turn, and then the last again."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)

    def __call__(self) -> Any:
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def old(value: int, age: float) -> Fetched[int]:
    return Fetched(value, age=age)


@four_ways
async def test_the_last_of_three_services_knows_the_age_of_the_first(
    world: World,
) -> None:
    dies = 3.0

    def device() -> float:
        now = time_of(world.clock)
        if now >= dies:
            raise ConnectionError("the device is down")
        return now

    def ask(upstream: Source[float]) -> Callable[[], Fetched[float]]:
        def fetch() -> Fetched[float]:
            reading = upstream.latest()
            return Fetched(reading.value, age=reading.age)

        return fetch

    first = Source(world.fetch(device), interval=0.5, fresh_for=2.0)
    second = Source(world.fetch(ask(first)), interval=0.4, fresh_for=2.0)
    third = Source(world.fetch(ask(second)), interval=0.3, fresh_for=2.0)
    # Each in a service of its own.
    async with world.polling(first), world.polling(second), world.polling(third):
        statuses = []
        for _ in range(60):
            await world.advance(0.1)
            reading = third.latest()
            if reading.status == "empty":
                continue
            # The value is the time at which the device gave it.
            now = time_of(world.clock)
            assert reading.age == pytest.approx(now - reading.value, abs=1e-6)
            assert reading.at == first_date(world, reading.value)
            statuses.append(reading.status)
        assert reading.value == 2.5
        assert first.latest().error is not None
        # No request to the second service has failed.
        assert reading.error is None
        assert set(statuses[:30]) == {"fresh"}
        assert set(statuses[-10:]) == {"stale"}


def first_date(world: World, seconds: float) -> Any:
    """The date at a time of the manual clock, give or take its last digit."""
    now = world.clock._hand.wall()
    date = now - timedelta(seconds=time_of(world.clock) - seconds)
    return pytest.approx(date, abs=timedelta(microseconds=2))


@four_ways
async def test_the_time_that_the_reply_took_adds_to_the_age(world: World) -> None:
    upstream = world.upstream(takes=2.0)
    upstream.end = lambda count: old(count, 3.0)  # type: ignore[assignment,method-assign,return-value]
    source = Source(upstream, interval=10.0, fresh_for=6.0)
    async with world.polling(source):
        await world.advance(1.9)
        assert source.latest().status == "empty"
        await world.advance(0.1)
        reading = source.latest()
        assert (reading.value, reading.age, reading.status) == (1, 5.0, "fresh")
        assert reading.at == world.clock._hand.wall() - timedelta(seconds=5)
        await world.advance(1.0)
        assert (source.latest().age, source.latest().status) == (6.0, "stale")


@four_ways
async def test_an_older_value_replaces_nothing(world: World) -> None:
    fails = ConnectionError("no route")
    replies = Replies(old(1, 2.0), old(2, 5.0), fails, old(3, 50.0), old(4, 22.0))
    events: list[FetchEvent] = []
    heard: list[Reading[int]] = []
    source = Source(world.fetch(replies), interval=1.0, fresh_for=100.0)
    source.subscribe(heard.append)
    poller = Poller(source, clock=world.clock, on_fetch=events.append)
    async with world.running(poller):
        await world.advance(0.0)
        assert (source.latest().value, source.latest().age) == (1, 2.0)
        await world.advance(1.0)
        # From a copy of the service that is behind. It answered all the same.
        assert (source.latest().value, source.latest().age) == (1, 3.0)
        assert source.health().state == "ok"
        await world.advance(1.0)
        assert source.latest().error is fails
        await world.advance(1.0)
        reading = source.latest()
        assert (reading.value, reading.age, reading.error) == (1, 5.0, None)
        assert source.health().state == "ok"
        # Obtained at the same time as the one held, or later, it is stored.
        replies.replies = [old(4, 6.0), old(5, 6.9)]
        await world.advance(1.0)
        assert (source.latest().value, source.latest().age) == (4, 6.0)
        await world.advance(1.0)
        assert (source.latest().value, source.latest().age) == (5, 6.9)
        await world.advance(0.0)
    assert [event.error for event in events] == [None, None, fails, None, None, None]
    # Only what changed is a new reading: a value, an error, or its end.
    assert [(each.value, each.error) for each in heard] == [
        (1, None),
        (1, fails),
        (1, None),
        (4, None),
        (5, None),
    ]


@four_ways
async def test_a_slow_reply_turns_no_newer_value_away(world: World) -> None:
    # A door that opens at 10 s, and shuts a moment after the first fetch.
    shuts = 10.02

    def answer() -> Fetched[str]:
        now = time_of(world.clock)
        if now >= shuts:
            return Fetched("shut", age=now - shuts)
        return Fetched("open", age=now - 10.0)

    legs = [0.0]

    def fetch() -> Fetched[str]:
        world.clock.sleep(legs[0])
        reply = answer()
        world.clock.sleep(legs[0])
        return reply

    async def fetch_async() -> Fetched[str]:
        await world.clock.sleep_async(legs[0])
        reply = answer()
        await world.clock.sleep_async(legs[0])
        return reply

    await world.advance(10.0)
    source = Source(fetch_async if world.is_async else fetch, interval=5.0)
    async with world.polling(source):
        await world.advance(0.0)
        assert source.latest().value == "open"
        # From now on each request and each reply takes its time.
        legs[0] = 1.5
        await world.advance(8.0)
        assert source.latest().value == "shut"


@four_ways
async def test_a_slow_reply_lets_nothing_older_in(world: World) -> None:
    upstream = world.upstream()
    ages = iter([0.0, 13.0, 22.0])
    upstream.end = lambda count: old(count, next(ages))  # type: ignore[assignment,method-assign,return-value]
    source: Source[int] = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(1.0)
        # Obtained between 3 s before the first one and the same time.
        upstream.takes = 3.0
        await world.advance(13.0)
        assert (source.latest().value, source.latest().age) == (2, 17.0)
        # Obtained 2 s before the first one.
        upstream.takes = 0.0
        await world.advance(6.0)
        assert upstream.calls == [0.0, 10.0, 20.0]
        assert source.latest().value == 2


def test_a_stream_tells_of_an_error_that_an_older_value_ends(
    clock: ManualClock,
) -> None:
    replies = Replies(old(1, 2.0), ConnectionError("no route"), old(2, 50.0))
    source = Source(replies, interval=1.0, fresh_for=100.0)

    async def main() -> None:
        async with Poller(source, clock=clock), source.updates() as readings:
            await clock.advance_async(0.0)
            for error in (type(None), ConnectionError, type(None)):
                reading = await asyncio.wait_for(anext(readings), LIMIT)
                assert reading.value == 1
                assert type(reading.error) is error
                await clock.advance_async(1.0)

    asyncio.run(main())


@pytest.mark.parametrize("rounded", [math.floor, round, math.ceil])
def test_ages_in_whole_seconds_hide_no_newer_value(
    clock: ManualClock, rounded: Callable[[float], int]
) -> None:
    opens, shuts = 0.9, 1.1

    def fetch() -> Fetched[str]:
        now = time_of(clock)
        since = opens if now < shuts else shuts
        return Fetched("open" if now < shuts else "shut", age=rounded(now - since))

    clock.advance(1.0)
    door = Source(fetch, interval=1.0, fresh_for=math.inf)
    with Poller(door, clock=clock):
        clock.advance(0.0)
        assert door.latest().value == "open"
        clock.advance(0.7)
        # The polls follow from here, each at the same part of a second.
        assert door.refresh().value == "shut"
        clock.advance(10.0)
        assert door.latest().value == "shut"


@four_ways
async def test_a_refresh_returns_the_newer_of_the_two(world: World) -> None:
    replies = Replies(old(1, 1.0), old(2, 9.0))
    source = Source(world.fetch(replies), interval=100.0)
    async with world.polling(source):
        await world.advance(0.0)
        reading = await world.call(source, "refresh")
        assert (reading.value, reading.age, reading.error) == (1, 1.0, None)
        # It was fetched for, once, and no fetch gives what is newer.
        reading = await world.call(source, "get", max_age=0.5)
        assert (reading.value, reading.age) == (1, 1.0)


@four_ways
async def test_a_value_that_comes_expired_is_not_kept(world: World) -> None:
    replies = Replies(old(1, 9.0), old(2, 30.0), old(3, 10.0), old(4, 1.0))
    heard: list[Reading[int]] = []
    source = Source(
        world.fetch(replies), name="fleet", interval=5.0, expires_after=10.0
    )
    source.subscribe(heard.append)
    async with world.polling(source) as poller:
        await world.advance(0.0)
        assert source.latest().value == 1
        for _ in range(2):
            await world.advance(5.0)
            reading = source.latest()
            assert (reading.status, reading.error) == ("empty", None)
            with pytest.raises(EmptyReadingError, match="'fleet' has expired, at an"):
                reading.value  # noqa: B018
            # Its fetches work, and there is nothing to serve.
            assert source.health().state == "ok"
            assert not await world.call(poller, "wait_until_ready", timeout=0)
        await world.advance(5.0)
        assert (source.latest().value, source.latest().age) == (4, 1.0)
        assert await world.call(poller, "wait_until_ready", timeout=0)
        await world.advance(0.0)
    statuses = [each.value_or(None) for each in heard]
    assert statuses[0] == 1 and statuses[-1] == 4
    assert set(statuses[1:-1]) == {None}


@four_ways
async def test_a_value_that_comes_expired_replaces_no_other(world: World) -> None:
    replies = Replies(ConnectionError("no route"), old(2, 50.0))
    source: Source[int] = Source(world.fetch(replies), interval=1.0, expires_after=10.0)
    async with world.polling(source) as poller:
        await world.advance(0.0)
        source.push(-1, age=0.5)
        await world.advance(2.0)
        # From a copy of the service that is far behind.
        reading = source.latest()
        assert (reading.value, reading.age, reading.error) == (-1, 2.5, None)
        assert poller.health().ready and source.health().state == "ok"


@four_ways
async def test_a_slow_reply_that_expires_on_its_way_replaces_no_other(
    world: World,
) -> None:
    upstream = world.upstream()
    ages = iter([0.5, 6.5])
    upstream.end = lambda count: old(count, next(ages))  # type: ignore[assignment,method-assign,return-value]
    source: Source[int] = Source(upstream, interval=5.0, expires_after=10.0)
    async with world.polling(source):
        await world.advance(1.0)
        upstream.takes = 4.0
        await world.advance(8.0)
        assert upstream.calls == [0.0, 5.0]
        assert (source.latest().value, source.latest().age) == (1, 9.5)


@four_ways
async def test_a_first_value_that_has_expired_says_so(world: World) -> None:
    source = Source(world.fetch(Replies(old(1, 9.0))), interval=5.0, expires_after=3.0)
    async with world.polling(source):
        await world.advance(0.0)
        with pytest.raises(EmptyReadingError, match=r"has expired, at an age of 3\.0"):
            source.latest().value  # noqa: B018
        assert source.health().state == "ok"


@four_ways
async def test_wait_for_does_not_accept_a_value_that_comes_stale(world: World) -> None:
    replies = Replies(old(1, 10.0), old(2, 10.5), old(3, 9.0))
    source = Source(world.fetch(replies), interval=1.0, fresh_for=10.0)
    async with world.polling(source):
        wait = world.begin(source, "wait_for", bool, timeout=20.0)
        await world.heard(source, 1)
        await world.advance(1.0)
        assert source.latest().status == "stale"
        assert not wait.done()
        await world.advance(1.0)
        reading = await world.result(wait)
        assert (reading.value, reading.age) == (3, 9.0)


@four_ways
async def test_a_wait_says_that_stale_values_do_not_count(world: World) -> None:
    source = Source(world.fetch(Replies(old(1, 3.0))), name="fleet", interval=1.0)
    async with world.polling(source):
        wait = world.begin(source, "wait_for", bool, timeout=2.5)
        await world.heard(source, 1)
        await world.advance(2.5)
        with pytest.raises(TimeoutError, match=r"the last was 3\.5 s old\. Give the"):
            await world.result(wait)
    # So it does if a fetch has failed since.
    fails = Replies(old(1, 3.0), ConnectionError("no route"))
    source = Source(world.fetch(fails), name="fleet", interval=1.0)
    async with world.polling(source):
        wait = world.begin(source, "wait_for", bool, timeout=2.5)
        await world.heard(source, 1)
        await world.advance(2.5)
        with pytest.raises(TimeoutError, match=r"the last was 5\.5 s old\. Give the"):
            await world.result(wait)
    # One that was fresh as it came did count, and would not do.
    pushed: Source[int] = Source(fresh_for=1.0)
    async with world.polling(pushed):
        wait = world.begin(pushed, "wait_for", bool, timeout=2.5)
        await world.heard(pushed, 1)
        pushed.push(0)
        await world.advance(2.5)
        with pytest.raises(TimeoutError, match=r"the last value was 2\.5 s old"):
            await world.result(wait)


@four_ways
async def test_a_value_with_an_age_turns_stale_in_time(world: World) -> None:
    heard: list[Reading[int]] = []
    source = Source(world.fetch(Replies(old(1, 3.0))), interval=100.0, fresh_for=5.0)
    source.subscribe(heard.append)
    async with world.polling(source):
        await world.advance(0.0)
        assert [each.status for each in heard] == ["fresh"]
        await world.advance(1.9)
        assert [each.status for each in heard] == ["fresh"]
        await world.advance(0.1)
        await world.advance(0.0)
        assert [(each.status, each.age) for each in heard] == [
            ("fresh", 3.0),
            ("stale", 5.0),
        ]


@four_ways
async def test_a_push_is_ordered_among_the_values_fetched(world: World) -> None:
    upstream = world.upstream(takes=2.0)
    ages = iter([8.0, 9.5, 1.0])
    upstream.end = lambda count: old(count, next(ages))  # type: ignore[assignment,method-assign,return-value]
    source: Source[int] = Source(upstream, interval=10.0, fresh_for=99.0)

    def push(value: int, age: float) -> None:
        source.push(value, at=world.clock._hand.wall() - timedelta(seconds=age))

    async with world.polling(source):
        await world.advance(5.0)
        assert (source.latest().value, source.latest().age) == (1, 13.0)
        # Obtained before the fetch began, and after the value it gave was.
        push(-1, 12.0)
        assert source.latest().value == -1
        push(-2, 12.5)
        assert source.latest().value == -1
        # So is this, of a fetch that runs already, which then gives no newer.
        await world.advance(6.0)
        push(-3, 6.5)
        await world.advance(1.0)
        assert (source.latest().value, source.latest().age) == (-3, 7.5)
        await world.advance(10.0)
        assert (source.latest().value, source.latest().age) == (3, 3.0)
    assert upstream.calls == [0.0, 10.0, 20.0]


def test_a_push_says_how_old_its_value_is(clock: ManualClock) -> None:
    source: Source[int] = Source(fresh_for=5.0)
    with Poller(source, clock=clock):
        source.push(1, age=2.5)
        reading = source.latest()
        assert (reading.value, reading.age, reading.status) == (1, 2.5, "fresh")
        assert reading.at == clock._hand.wall() - timedelta(seconds=2.5)
        clock.advance(2.5)
        assert source.latest().status == "stale"
        source.push(2, age=0)
        assert (source.latest().value, source.latest().age) == (2, 0.0)
        source.push(3, age=None)
        assert (source.latest().value, source.latest().age) == (3, 0.0)


def test_pushes_with_an_age_are_taken_in_their_order(clock: ManualClock) -> None:
    door: Source[str] = Source()
    with Poller(door, clock=clock):
        # Two messages that were held up on their way, and came together. The
        # second waited a moment longer in the service that sent them.
        door.push("open", age=0.0)
        door.push("shut", age=0.001)
        assert door.latest().value == "shut"
        clock.advance(10.0)
        door.push("open", age=0.5)
        door.push("shut", age=4.0)
        assert (door.latest().value, door.latest().age) == ("shut", 4.0)


def test_a_push_with_an_age_gives_way_to_what_is_newer(clock: ManualClock) -> None:
    source = Source(Replies(1, old(2, 1.0)), interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(4.0)
        source.push(-1, age=5.5)
        assert source.latest().value == 1
        source.push(-1, age=3.5)
        assert source.latest().value == -1
        # What this machine pushed is as new as it says.
        source.push(-2)
        clock.advance(1.0)
        source.push(-3, age=2.5)
        assert source.latest().value == -2
        clock.advance(5.0)
        assert source.latest().value == 2
        source.push(-4, age=2.5)
        assert source.latest().value == 2
        # A seed that comes too late replaces nothing.
        source.push(-5, age=0.5)
        source.push(-6, at=clock._hand.wall() - timedelta(seconds=9))
        assert source.latest().value == -5


def test_a_push_with_an_age_is_ordered_after_one_with_a_time(
    clock: ManualClock,
) -> None:
    source: Source[int] = Source()
    with Poller(source, clock=clock):
        source.push(1, at=clock._hand.wall() - timedelta(seconds=9))
        source.push(2, age=10.5)
        assert source.latest().value == 1
        source.push(3, age=8.0)
        assert (source.latest().value, source.latest().age) == (3, 8.0)


def test_a_push_with_a_time_lets_nothing_older_in(clock: ManualClock) -> None:
    source = Source(Replies(old(1, 0.0), old(2, 11.75)), interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(1.0)
        source.push(-1, age=1.875)
        source.push(-2, at=clock._hand.wall() - timedelta(seconds=1.875))
        assert source.latest().value == -2
        # From 1.75 s before the first, and 0.875 s before the last.
        clock.advance(9.0)
        assert source.latest().value == -2


def test_a_value_from_just_one_second_before_is_stored(clock: ManualClock) -> None:
    source = Source(Replies(old(1, 0.0), old(2, 11.0)), interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(10.0)
        assert source.latest().value == 2
    pushed: Source[int] = Source()
    with Poller(pushed, clock=clock):
        pushed.push(1)
        pushed.push(2, age=1.0)
        assert pushed.latest().value == 2


@four_ways
async def test_a_push_with_no_age_to_speak_of_is_newer_than_a_fetch(
    world: World,
) -> None:
    source: Source[int] = Source(world.upstream(takes=2.0), interval=10.0)
    async with world.polling(source):
        await world.advance(0.0)
        # At the very moment that the fetch began, and yet after it.
        source.push(-1, age=0.0)
        await world.advance(5.0)
        assert (source.latest().value, source.latest().age) == (-1, 5.0)


def test_a_push_with_an_age_lets_nothing_older_in(clock: ManualClock) -> None:
    source = Source(Replies(old(1, 1.0), old(2, 90.0), old(3, 21.5)), interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(5.0)
        source.push(-1, age=0.5)
        # The second fetch gives a value from before the first one's.
        clock.advance(5.0)
        assert source.latest().value == -1
        # The third is from before what was pushed, as far as its age can say,
        # and may yet be the newer, as the push could have been on its way for
        # long. It is no older than the first by more than a second.
        clock.advance(10.0)
        assert (source.latest().value, source.latest().age) == (3, 21.5)


@four_ways
async def test_a_push_with_an_age_and_a_fetch_that_runs(world: World) -> None:
    source: Source[int] = Source(world.upstream(takes=2.0), interval=10.0)
    async with world.polling(source):
        await world.advance(1.0)
        # Obtained before the fetch began, which may thus give a newer value.
        source.push(-1, age=1.5)
        assert source.latest().value == -1
        await world.advance(1.0)
        assert source.latest().value == 1
        await world.advance(9.0)
        source.push(-2, age=0.5)
        await world.advance(1.0)
        assert (source.latest().value, source.latest().age) == (-2, 1.5)
        # Once it has ended, its value can be from any moment of that time.
        source.push(-3)
        await world.advance(10.0)
        assert source.latest().value == 3
        source.push(-4, age=1.75)
        assert source.latest().value == -4


def test_an_error_stands_after_a_push_from_before_it(clock: ManualClock) -> None:
    source: Source[int] = Source(Replies(ConnectionError("no route")), interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(5.0)
        source.push(1, age=6.0)
        assert source.latest().value == 1
        assert isinstance(source.latest().error, ConnectionError)
        assert source.health().state == "failing"
        source.push(2, age=4.0)
        assert source.latest().error is None
        assert source.health().state == "ok"


@four_ways
async def test_a_push_can_come_too_old_to_use(world: World) -> None:
    source: Source[int] = Source(fresh_for=10.0, expires_after=20.0)
    async with world.polling(source):
        wait = world.begin(source, "wait_for", bool, timeout=20.0)
        await world.heard(source, 1)
        source.push(1, age=10.0)
        assert source.latest().status == "stale"
        source.push(2, age=20.0)
        assert source.latest().value == 1
        source.push(3, age=9.0)
        reading = await world.result(wait)
        assert (reading.value, reading.age) == (3, 9.0)


def test_a_value_keeps_its_age_on_another_clock(clock: ManualClock) -> None:
    source = Source(Replies(old(1, 3.0)), interval=100.0)
    with Poller(source, clock=clock):
        clock.advance(4.0)
    later = ManualClock()
    later.advance(50.0)
    with Poller(source, clock=later):
        assert source.latest().age == 7.0
        # And its place among others.
        source.push(-1, age=8.5)
        assert source.latest().value == 1
        source.push(-2, age=6.5)
        assert source.latest().value == -2


def test_an_age_is_counted_in_real_time() -> None:
    source = Source(Replies(old(1, 3.0)), interval=100.0, fresh_for=3.0)
    before = datetime.now(UTC)
    with Poller(source) as poller:
        assert poller.wait_until_ready(timeout=LIMIT)
        reading = source.latest()
    assert reading.status == "stale"
    assert 3.0 < reading.age < 3.0 + LIMIT
    assert before - timedelta(seconds=3.1) < reading.at
    assert reading.at <= datetime.now(UTC) - timedelta(seconds=3)


@pytest.mark.parametrize("age", [-1, -1e-9, math.inf, math.nan, 1e11])
def test_an_age_that_cannot_be_fails_the_fetch(clock: ManualClock, age: float) -> None:
    source = Source(lambda: Fetched(1, age=age), interval=1.0)
    with Poller(source, clock=clock):
        clock.advance(0)
        error = source.latest().error
    assert isinstance(error, ValueError)
    assert "age must be from 0 to 1e+10 seconds, but was" in str(error)
    with pytest.raises(ValueError, match="age must be from 0 to"):
        source.push(1, age=age)
    assert source.latest().status == "empty"


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Fetched(1), "missing 1 required keyword-only argument: 'age'"),
        (lambda: Fetched(1, 2.0), "takes 2 positional arguments but 3"),
        (lambda: Fetched(1, age=None), "age must be a number of seconds"),
        (lambda: Fetched(1, age=timedelta(seconds=2)), "Pass its total_seconds"),
        (lambda: Fetched(no_value(), age=1.0), "Await it first"),
        (lambda: Fetched(old(1, 2.0), age=1.0), "Fetched was given a Fetched"),
        (
            lambda: Source().push(1, at=datetime.now(UTC), age=1.0),
            "at or age, and was given both",
        ),
        (lambda: Source().push(old(1, 2.5)), r"source\.push\(value, age=2\.5\)"),
        (lambda: Source().push(1, age="2"), "age must be a number of seconds"),
    ],
)
def test_a_mistake_says_what_to_write(make: Callable[[], Any], message: str) -> None:
    with pytest.raises(TypeError, match=message):
        make()


async def no_value() -> int:
    return 1


@pytest.mark.parametrize("age", [0, 1e10, 2, 0.25])
def test_an_age_is_a_float(age: float, clock: ManualClock) -> None:
    fetched = Fetched("docked", age=age)
    assert type(fetched.age) is float
    source = Source(lambda: fetched, interval=1.0)
    with Poller(source, clock=clock):
        clock.advance(0)
        assert (source.latest().value, source.latest().age) == ("docked", age)


def test_a_fetched_value_is_plain_data() -> None:
    fetched = Fetched("docked", age=2)
    assert repr(fetched) == "Fetched(value='docked', age=2.0)"
    assert eval(repr(fetched)) == fetched
    assert fetched != Fetched("docked", age=3.0)
    assert fetched != Fetched("moving", age=2.0)
    assert hash(fetched) == hash(Fetched("docked", age=2.0))
    assert pickle.loads(pickle.dumps(fetched)) == fetched
    assert copy.deepcopy(fetched) == copy.copy(fetched) == fetched
    with pytest.raises(AttributeError):
        fetched.age = 1.0  # type: ignore[misc]


Step = tuple[str, int]


@given(
    steps=st.lists(
        st.one_of(
            st.tuples(st.just("advance"), st.integers(0, 6)),
            # How old the value is, or -1 to leave that out.
            st.tuples(st.just("push"), st.integers(-1, 12)),
            st.tuples(st.just("refresh"), st.just(0)),
        ),
        max_size=14,
    ),
    interval=st.integers(1, 6),
    takes=st.lists(st.integers(0, 4), min_size=1, max_size=3),
    # How old each fetched value is, None for one that does not say, and a word
    # for a fetch that fails.
    gives=st.lists(
        st.one_of(st.integers(0, 12), st.none(), st.just("fails")),
        min_size=1,
        max_size=4,
    ),
    fresh_for=st.integers(1, 9),
    expires_after=st.integers(1, 12),
    program=st.sampled_from(["threads", "asyncio"]),
)
@settings(deadline=None, max_examples=300)
def test_a_reading_is_what_the_newest_value_says(
    steps: list[Step],
    interval: int,
    takes: list[int],
    gives: list[Any],
    fresh_for: int,
    expires_after: int,
    program: str,
) -> None:
    world = World(program, "async def" if program == "asyncio" else "def")
    clock = world.clock
    # The value that is held, and when it was obtained. No value from a second
    # before the earliest is the newest. And the fetch that failed, by its start.
    value, latest, earliest = 0, -math.inf, -math.inf
    failed: float | None = None
    # When each push was obtained, and the time at which one with no age came.
    pushes: list[tuple[float, int]] = []
    count = 0

    def begin() -> tuple[int, float, int]:
        nonlocal count
        count += 1
        return count, time_of(clock), len(pushes)

    def end(number: int, began: float, before: int) -> Any:
        nonlocal value, latest, earliest, failed
        now = time_of(clock)
        gave = gives[number % len(gives)]
        # A push from after this began is the newer. One that came at the same
        # moment and has no age, or none to speak of, counts as from after.
        dropped = any(
            at > began or (at == began and place >= before and is_new)
            for place, (at, is_new) in enumerate(pushes)
        )
        if gave == "fails":
            if not dropped:
                failed = began
            raise ConnectionError(number)
        if not dropped:
            failed = None
            if gave is None:
                value, latest, earliest = number, now, began
            elif now - gave >= earliest - 1:
                obtained = began - gave
                # One that has expired takes the place of no other.
                if now - obtained < expires_after or now - latest >= expires_after:
                    value, latest = number, obtained
                    earliest = max(earliest, obtained)
        return number if gave is None else Fetched(number, age=gave)

    def fetch() -> Any:
        begun = begin()
        clock.sleep(takes[begun[0] % len(takes)])
        return end(*begun)

    async def fetch_async() -> Any:
        begun = begin()
        await clock.sleep_async(takes[begun[0] % len(takes)])
        return end(*begun)

    source: Source[int] = Source(
        fetch_async if world.is_async else fetch,
        interval=interval,
        timeout=1000.0,
        fresh_for=fresh_for,
        expires_after=expires_after,
    )

    async def main() -> None:
        nonlocal value, latest, earliest, failed
        async with world.polling(source):
            await world.advance(0)
            for number, (step, amount) in enumerate(steps, 1):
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
                        source.push(-number, age=amount)
                    if at >= earliest - 1 and now - at < expires_after:
                        value, latest = -number, at
                        if amount < 0:
                            earliest = now
                        pushes.append((at, amount <= 0))
                        if failed is not None and (amount <= 0 or at > failed):
                            failed = None
                reading = source.latest()
                assert (reading.error is None) == (failed is None)
                age = time_of(clock) - latest
                if age >= expires_after:
                    assert reading.status == "empty"
                else:
                    assert (reading.value, reading.age) == (value, age)
                    assert reading.status == ("fresh" if age < fresh_for else "stale")

    world.run(main())


@given(
    steps=st.lists(
        st.tuples(
            st.sampled_from(
                ["advance", "advance", "change", "refresh", "send", "deliver"]
            ),
            st.integers(0, 5),
        ),
        max_size=20,
    ),
    interval=st.integers(1, 6),
    # How long each request takes to get there, and its reply to get back. Here
    # and for the steps that is in quarters of a second.
    legs=st.lists(
        st.tuples(st.integers(0, 4), st.integers(0, 4)), min_size=1, max_size=4
    ),
    rounded=st.sampled_from([float, math.floor, round, math.ceil]),
    ends=st.sampled_from(["fetch", "push"]),
    program=st.sampled_from(["threads", "asyncio"]),
)
@settings(deadline=None, max_examples=300)
def test_the_last_change_always_arrives(
    steps: list[Step],
    interval: int,
    legs: list[tuple[int, int]],
    rounded: Callable[[float], float],
    ends: str,
    program: str,
) -> None:
    """One service whose value changes, and is both polled and streamed.

    It knows when its value last changed, and a source of it does not. However
    the network holds a message up, and however the service rounds the age, the
    source ends with the last value.
    """
    world = World(program, "async def" if program == "asyncio" else "def")
    clock = world.clock
    version, changed = 0, 0.0
    sent: list[Fetched[int]] = []
    count = 0

    def answer() -> Fetched[int]:
        return Fetched(version, age=rounded(time_of(clock) - changed))

    def leg() -> tuple[float, float]:
        nonlocal count
        count += 1
        there, back = legs[count % len(legs)]
        return there / 4, back / 4

    def fetch() -> Fetched[int]:
        there, back = leg()
        clock.sleep(there)
        reply = answer()
        clock.sleep(back)
        return reply

    async def fetch_async() -> Fetched[int]:
        there, back = leg()
        await clock.sleep_async(there)
        reply = answer()
        await clock.sleep_async(back)
        return reply

    source: Source[int] = Source(
        fetch_async if world.is_async else fetch, interval=interval, timeout=1000.0
    )

    def deliver() -> None:
        if sent:
            message = sent.pop(0)
            source.push(message.value, age=message.age)

    async def main() -> None:
        nonlocal version, changed
        async with world.polling(source):
            await world.advance(0)
            for step, amount in steps:
                if step == "advance":
                    await world.advance(amount / 4)
                elif step == "change":
                    version, changed = version + 1, time_of(clock)
                elif step == "refresh":
                    # The polls follow from here, at another part of a second.
                    await world.call(source, "refresh", timeout=0)
                    await world.advance(0)
                elif step == "send":
                    sent.append(answer())
                else:
                    deliver()
            if ends == "push":
                sent.append(answer())
            while sent:
                deliver()
            if ends == "fetch":
                # One that runs began before the last change, or so it may be.
                await world.advance(20.0)
            reading = source.latest()
            assert reading.value == version
            if ends == "fetch" and rounded is float:
                assert reading.age >= time_of(clock) - changed

    world.run(main())
