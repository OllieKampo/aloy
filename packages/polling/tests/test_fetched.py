"""Values that are some seconds old as they come, from a fetch."""

import copy
import math
import pickle
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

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
    ages = iter([8.0, 8.0, 1.0])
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
        push(-3, 7.0)
        await world.advance(1.0)
        assert (source.latest().value, source.latest().age) == (-3, 8.0)
        await world.advance(10.0)
        assert (source.latest().value, source.latest().age) == (3, 3.0)
    assert upstream.calls == [0.0, 10.0, 20.0]


def test_a_value_keeps_its_age_on_another_clock(clock: ManualClock) -> None:
    source = Source(Replies(old(1, 3.0)), interval=100.0)
    with Poller(source, clock=clock):
        clock.advance(4.0)
    later = ManualClock()
    later.advance(50.0)
    with Poller(source, clock=later):
        assert source.latest().age == 7.0


def test_an_age_is_counted_in_real_time() -> None:
    source = Source(Replies(old(1, 3.0)), interval=100.0, fresh_for=3.0)
    before = datetime.now(UTC)
    with Poller(source) as poller:
        assert poller.wait_until_ready(timeout=LIMIT)
        reading = source.latest()
    assert reading.status == "stale"
    assert 3.0 < reading.age < 3.0 + LIMIT
    assert before - timedelta(seconds=3.1) < reading.at
    assert reading.at < datetime.now(UTC) - timedelta(seconds=3)


@pytest.mark.parametrize("age", [-1, -1e-9, math.inf, math.nan, 1e11])
def test_an_age_that_cannot_be_fails_the_fetch(clock: ManualClock, age: float) -> None:
    source = Source(lambda: Fetched(1, age=age), interval=1.0)
    with Poller(source, clock=clock):
        clock.advance(0)
        error = source.latest().error
    assert isinstance(error, ValueError)
    assert "age must be from 0 to 1e+10 seconds, but was" in str(error)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Fetched(1), "missing 1 required keyword-only argument: 'age'"),
        (lambda: Fetched(1, 2.0), "takes 2 positional arguments but 3"),
        (lambda: Fetched(1, age=None), "age must be a number of seconds"),
        (lambda: Fetched(1, age=timedelta(seconds=2)), "Pass its total_seconds"),
        (lambda: Fetched(no_value(), age=1.0), "Await it first"),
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
