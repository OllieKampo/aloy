"""What becomes of a value that is too old to be of use."""

import asyncio
import gc
import threading
import time
import weakref
from datetime import timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import EmptyReadingError, ManualClock, Poller, Reading, Source

from .test_subscribe import Heard
from .test_updates import Listener, Seen, brief
from .worlds import HOUR, LIMIT, World, four_ways, wait_until

EMPTY: Seen = (type(None), None, "empty")


class Value:
    """Something that a weak reference can follow."""


@four_ways
async def test_every_call_reads_an_expired_source_as_empty(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, expires_after=25.0, name="keys")
    async with world.polling(source) as poller:
        await world.advance(1.0)
        upstream.fails = ConnectionError("no route")
        await world.advance(23.9)
        assert brief(source.latest()) == ((1, ConnectionError), 24.9, "stale")
        assert await world.call(poller, "wait_until_ready", timeout=0)
        await world.advance(0.1)
        for reading in (
            source.latest(),
            await world.call(source, "get", timeout=0),
            await world.call(source, "get", max_age=HOUR, timeout=0),
            await world.call(source, "refresh"),
            await world.call(source, "get", max_age=HOUR),
        ):
            assert (reading.status, reading.error) == ("empty", upstream.fails)
            assert reading.value_or(-1) == -1
            with pytest.raises(EmptyReadingError, match=r"'keys' has expired, at an"):
                assert reading.value
        with pytest.raises(TimeoutError, match=r"within 0 s: the last value .* exp"):
            await world.call(source, "wait_for", lambda _: True, timeout=0)
        assert not await world.call(poller, "wait_until_ready", timeout=0)
        # A new value makes it as good as new.
        upstream.fails = None
        reading = await world.call(source, "get")
        assert (reading.value, reading.status) == (len(upstream.calls), "fresh")
        assert await world.call(poller, "wait_until_ready", timeout=0)


@four_ways
async def test_the_first_call_after_an_expiry_sees_it(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=HOUR, expires_after=20.0)
    async with world.polling(source) as poller:
        await world.advance(20.0)
        assert (await world.call(source, "get", max_age=HOUR)).value == 2
        await world.advance(20.0)
        with pytest.raises(TimeoutError, match="within 0 s: the last value of source"):
            await world.call(source, "wait_for", lambda _: True, timeout=0)
        assert (await world.call(source, "refresh")).value == 3
        await world.advance(20.0)
        assert not await world.call(poller, "wait_until_ready", timeout=0)


def test_an_expired_reading_says_what_to_do() -> None:
    clock = ManualClock()

    def why(source: Source[Any]) -> str:
        with pytest.raises(EmptyReadingError) as raised:
            assert source.latest().value
        return str(raised.value)

    pushed: Source[int] = Source(expires_after=5.0)
    fails: list[Exception] = []

    def fetch() -> None:
        if fails:
            raise fails[0]

    fetched = Source(fetch, interval=HOUR, expires_after=5.0)
    with Poller(pushed, fetched, clock=clock):
        pushed.push(1)
        clock.advance(5.0)
        assert "at an age of 5.0 s. Give it a new one with source.push" in why(pushed)
        assert "or ask for one with source.refresh()" in why(fetched)
        fails.append(ConnectionError())
        fetched.refresh()
        assert "The reading's error says why the last fetch gave" in why(fetched)
    assert "Run a poller to fetch a new one" in why(fetched)


def test_a_value_expires_with_no_poller_and_in_real_time() -> None:
    source: Source[int] = Source(expires_after=0.05)
    began = time.perf_counter()
    source.push(1)
    while source.latest().status == "fresh":
        assert time.perf_counter() - began < LIMIT
    assert time.perf_counter() - began >= 0.05
    assert source.latest().status == "empty"


@pytest.mark.parametrize("way", ["read", "told", "failed", "subscribed"])
def test_an_expired_value_is_let_go(way: str) -> None:
    clock = ManualClock()
    source: Source[Value] = Source(expires_after=5.0)
    made: list[weakref.ref[Value]] = []

    def fetch() -> Value:
        if made:
            raise ConnectionError
        value = Value()
        made.append(weakref.ref(value))
        return value

    if way == "failed":
        source = Source(fetch, interval=4.0, expires_after=5.0)
    if way == "told":
        # It does not keep the reading that it is given.
        source.subscribe(lambda _: None)
    with Poller(source, clock=clock):
        if way == "failed":
            clock.advance(4.0)
        else:
            source.push(fetch())
        gc.collect()
        assert made[0]() is not None
        clock.advance(5.0)
        if way == "subscribed":
            source.subscribe(lambda _: None)
        if way == "read":
            source.latest()
        gc.collect()
        assert made[0]() is None


@four_ways
async def test_subscribers_and_streams_hear_of_an_expiry(world: World) -> None:
    source: Source[int] = Source(fresh_for=5.0, expires_after=20.0)
    heard, changes = Heard(), Heard()
    async with world.polling(source):
        source.subscribe(heard)
        source.subscribe(changes, changed=True)
        listeners = [Listener(world, source), Listener(world, source, changed=True)]
        await world.heard(source, 2)

        async def told(*news: Seen) -> None:
            await world.advance(0)
            assert heard.take() == changes.take() == list(news)
            for listener in listeners:
                await listener.has(*news)

        source.push(1)
        await told((1, 0.0, "fresh"))
        await world.advance(5.0)
        await told((1, 5.0, "stale"))
        await world.advance(14.9)
        await told()
        await world.advance(0.1)
        await told(EMPTY)
        await world.advance(100.0)
        await told()
        # A value that is replaced in time does not expire.
        source.push(2)
        await told((2, 0.0, "fresh"))
        await world.advance(4.0)
        source.push(3)
        await told((3, 0.0, "fresh"))
        await world.advance(4.0)
        await told()
        await world.advance(1.0)
        await told((3, 5.0, "stale"))
        # The next turns stale sooner than this one would have expired.
        source.push(4)
        await told((4, 0.0, "fresh"))
        await world.advance(5.0)
        await told((4, 5.0, "stale"))
        await world.advance(15.0)
        await told(EMPTY)


@four_ways
async def test_a_value_can_expire_while_it_is_fresh(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, fresh_for=HOUR, expires_after=15.0)
    heard = Heard()
    async with world.polling(source):
        source.subscribe(heard)
        listener = Listener(world, source)
        await world.heard(source, 1)
        await world.advance(1.0)
        assert heard.take() == [(1, 0.0, "fresh")]
        await listener.has((1, 0.0, "fresh"))
        upstream.fails = ConnectionError("no route")
        await world.advance(9.0)
        failed: Seen = ((1, ConnectionError), 10.0, "fresh")
        assert heard.take() == [failed]
        await listener.has(failed)
        await world.advance(5.0)
        gone: Seen = (ConnectionError, None, "empty")
        assert heard.take() == [gone]
        await listener.has(gone)


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_an_expiry_is_told_on_time_in_real_time(program: str) -> None:
    source: Source[int] = Source(fresh_for=0.03, expires_after=0.06)
    told: list[str] = []
    times: list[float] = []
    streamed: list[str] = []

    @source.subscribe
    def hear(reading: Reading[int]) -> None:
        times.append(time.perf_counter())
        told.append(reading.status)

    async def stream() -> None:
        async for reading in source.updates():
            streamed.append(reading.status)

    async def main() -> None:
        async with Poller(source):
            streaming = asyncio.create_task(stream())
            await asyncio.sleep(0)
            source.push(1)
            while told[-1:] != ["empty"] or streamed[-1:] != ["empty"]:
                await asyncio.sleep(0.001)
        await streaming

    began = time.perf_counter()
    if program == "asyncio":
        asyncio.run(asyncio.wait_for(main(), LIMIT))
    else:
        with Poller(source):
            source.push(1)
            wait_until(lambda: told[-1:] == ["empty"])
    # A machine that wakes it 30 ms late, as a Mac may, finds it expired already.
    whole = ["fresh", "stale", "empty"]
    assert told in (whole, ["fresh", "empty"])
    if program == "asyncio":
        assert streamed in (whole, ["fresh", "empty"])
    for status, at in zip(told, times, strict=True):
        assert at - began >= {"fresh": 0.0, "stale": 0.03, "empty": 0.06}[status]


@four_ways
async def test_a_poller_tells_what_expired_while_none_ran(world: World) -> None:
    source: Source[int] = Source(fresh_for=5.0, expires_after=20.0)
    heard = Heard()
    source.subscribe(heard)
    async with world.polling(source) as poller:
        source.push(1)
        await world.advance(1.0)
        assert heard.take() == [(1, 0.0, "fresh")]
        poller.remove(source)
        await world.advance(6.0)
        assert heard == []
        poller.add(source)
        await world.advance(0)
        assert heard.take() == [(1, 7.0, "stale")]
        poller.remove(source)
        await world.advance(13.0)
        poller.add(source)
        await world.advance(0)
        assert heard.take() == [EMPTY]
        poller.remove(source)
        poller.add(source)
        await world.advance(0)
        assert heard == []


@four_ways
async def test_a_push_that_is_too_old_is_ignored(world: World) -> None:
    source: Source[int] = Source(expires_after=20.0)
    heard = Heard()
    source.subscribe(heard)
    async with world.polling(source):
        now = world.clock._hand.wall()
        source.push(1, at=now - timedelta(seconds=20.0))
        source.push(2, at=now - timedelta(days=9000))
        assert source.latest().status == "empty"
        with pytest.raises(EmptyReadingError, match="nothing has been pushed"):
            assert source.latest().value
        source.push(3, at=now - timedelta(seconds=19.0))
        await world.advance(0)
        assert heard.take() == [(3, 19.0, "fresh")]
        await world.advance(1.0)
        assert heard.take() == [EMPTY]
        source.push(4, at=now - timedelta(seconds=19.5))
        await world.advance(0)
        assert heard == []


@four_ways
async def test_a_poller_waits_again_for_a_value_that_expired(world: World) -> None:
    source: Source[int] = Source(expires_after=20.0)
    slow: Source[int] = Source()
    async with world.polling(source, slow) as poller:
        source.push(1)
        begun = world.begin(poller, "wait_until_ready", timeout=HOUR)
        await world.heard(slow, 1)
        assert not source._ears
        await world.advance(20.0)
        # Now both are waited for.
        slow.push(1)
        await world.heard(source, 1)
        await world.advance(10.0)
        source.push(2)
        assert await world.result(begun)
        assert not source._ears
        assert not slow._ears
        # An error is no value.
        await world.advance(20.0)
        begun = world.begin(poller, "wait_until_ready", timeout=HOUR)
        await world.heard(source, 1)
    assert not await world.result(begun)


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_a_poller_that_was_ready_for_a_moment_was_ready(
    program: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source: Source[int] = Source()
    looks = 0

    def expires_next(source: Source[Any], held: object) -> bool:
        nonlocal looks
        looks += 1
        return looks > 1

    monkeypatch.setattr(Source, "_is_empty", expires_next)
    world = World(program, "def")

    async def main() -> None:
        async with world.running(Poller(source)) as poller:
            assert await world.call(poller, "wait_until_ready", timeout=0)
        assert looks == 1

    world.run(main())


@four_ways
async def test_wait_for_never_gives_an_expired_value(world: World) -> None:
    source: Source[int] = Source(fresh_for=HOUR, expires_after=20.0)
    tested: list[int] = []

    def will_do(value: int) -> bool:
        tested.append(value)
        return True

    async with world.polling(source):
        source.push(1)
        await world.advance(20.0)
        begun = world.begin(source, "wait_for", will_do, timeout=100.0)
        await world.heard(source, 1)
        assert tested == []
        source.push(3)
        assert (await world.result(begun)).value == 3
        assert tested == [3]


def test_wait_for_goes_on_if_values_expire_while_one_is_tested() -> None:
    source: Source[int] = Source(expires_after=0.05)
    tested: list[int] = []
    expired, found = threading.Event(), threading.Event()

    def will_do(value: int) -> bool:
        tested.append(value)
        if value == 1:
            source.push(2)
            wait_until(lambda: source.latest().status == "empty")
            expired.set()
        return True

    def push() -> None:
        assert expired.wait(LIMIT)
        # One of them is tested in time, however slow the machine is.
        while not found.wait(0.01):
            source.push(3)

    source.push(1)
    pusher = threading.Thread(target=push)
    pusher.start()
    reading = source.wait_for(will_do, timeout=LIMIT)
    found.set()
    pusher.join(LIMIT)
    assert reading.value == 3
    assert set(tested) == {1, 3}


@four_ways
async def test_a_source_that_expired_asleep_wakes_at_the_next_read(
    world: World,
) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, idle_timeout=5.0, expires_after=30.0)
    async with world.polling(source):
        await world.advance(60.0)
        assert upstream.calls == [0.0]
        assert (await world.call(source, "get", max_age=HOUR)).value == 2
        assert upstream.calls == [0.0, 60.0]


@four_ways
async def test_an_age_goes_with_a_value_to_another_clock(world: World) -> None:
    source: Source[int] = Source(expires_after=20.0)
    clock = ManualClock()
    async with world.polling(source):
        source.push(1)
        await world.advance(15.0)
    await world.advance(500.0, clock)
    async with world.polling(source, clock=clock):
        # Some real time may pass between the two.
        await world.advance(4.0, clock)
        assert source.latest().status == "fresh"
        await world.advance(1.0, clock)
        assert source.latest().status == "empty"


@settings(max_examples=150, deadline=None)
@given(
    steps=st.lists(
        st.tuples(st.sampled_from(["advance", "push", "fail"]), st.integers(0, 9)),
        max_size=20,
    ),
    fresh_for=st.integers(1, 9),
    expires_after=st.integers(1, 9),
    program=st.sampled_from(["threads", "asyncio"]),
)
def test_what_is_read_and_told_matches_a_model(
    steps: list[tuple[str, int]], fresh_for: int, expires_after: int, program: str
) -> None:
    world = World(program, "def")
    failing = False

    def fetch() -> int:
        if failing:
            raise ConnectionError
        return 0

    source = Source(
        fetch,
        interval=HOUR,
        fresh_for=float(fresh_for),
        expires_after=float(expires_after),
    )
    heard = Heard()

    async def main() -> None:
        nonlocal failing
        async with world.polling(source):
            await world.advance(0)
            failing = True
            source.subscribe(heard)
            value, age = 0, 0
            # How long ago the last fetch failed, if no value has come since.
            failed: int | None = None

            def now() -> Seen:
                error = type(None) if failed is None else ConnectionError
                if age >= expires_after:
                    return (error, None, "empty")
                what = value if failed is None else (value, error)
                return (what, float(age), "stale" if age >= fresh_for else "fresh")

            told = [now()]
            for number, (step, amount) in enumerate(steps, 1):
                if step == "advance":
                    # Ages at which it changes, each of which is told.
                    until = age + amount
                    before = now()[2]
                    while age < until:
                        age += 1
                        if now()[2] != before:
                            told.append(now())
                            before = now()[2]
                    failed = None if failed is None else failed + amount
                    await world.advance(float(amount))
                elif step == "fail":
                    await world.call(source, "refresh")
                    failed = 0
                    told.append(now())
                elif amount < expires_after and (amount <= age or now()[2] == "empty"):
                    at = world.clock._hand.wall() - timedelta(seconds=amount)
                    source.push(number, at=at)
                    value, age = number, amount
                    # An error from then or since is still news, unless it came
                    # before a value of this moment.
                    if failed is not None and (failed > amount or amount == 0):
                        failed = None
                    told.append(now())
                await world.advance(0)
                assert brief(source.latest()) == now()
                assert heard.take() == told
                told = []

    world.run(main())


def test_expires_after_is_checked() -> None:
    with pytest.raises(ValueError, match="expires_after must be more than 0 seconds"):
        Source(int, interval=1.0, expires_after=0)
    with pytest.raises(TypeError, match="expires_after must be a number of seconds"):
        Source(expires_after="5")  # type: ignore[call-overload]
    # It can be less than both of the others.
    Source(int, interval=5.0, fresh_for=9.0, expires_after=1.0)
