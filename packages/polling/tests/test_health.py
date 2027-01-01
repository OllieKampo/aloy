"""What ``source.health()`` and ``poller.health()`` say of how sources are doing."""

import copy
import datetime as dates
import json
import pickle
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import Health, ManualClock, Poller, Source, SourceHealth

from .worlds import HOUR, LIMIT, World, four_ways, wait_until

NOON = datetime(2026, 12, 31, 12, tzinfo=UTC)


def no_route() -> Any:
    raise ConnectionError("no route")


def told(source: Source[Any]) -> tuple[str, int, float | None]:
    health = source.health()
    return health.state, health.consecutive_failures, health.last_duration


@four_ways
async def test_a_source_goes_through_each_state(world: World) -> None:
    began = datetime.now(UTC)
    upstream = world.upstream(takes=2.0)
    source = Source(upstream, interval=10.0, idle_timeout=100.0, timeout=5.0)
    made = source.health()
    assert (made.state, made.last_error, made.last_duration) == ("stopped", None, None)
    assert began <= made.since <= datetime.now(UTC)
    wall = world.clock._hand.wall

    async def check(state: str, since: float, failures: int = 0) -> None:
        health = source.health()
        assert (health.state, health.consecutive_failures) == (state, failures)
        assert abs(health.since - (start + timedelta(seconds=since))) < STEP

    start = wall()
    async with world.polling(source):
        await check("starting", 0.0)
        await world.advance(2.0)
        await check("ok", 2.0)
        assert source.health().last_duration == 2.0
        await world.advance(20.0)
        await check("ok", 2.0)
        upstream.fails = error = ConnectionError("no route")
        await world.advance(10.0)
        await check("failing", 32.0, 1)
        await world.advance(20.0)
        await check("failing", 32.0, 3)
        assert source.health().last_error is error
        # A fetch that runs out of time took that long.
        upstream.takes = 7.0
        await world.advance(13.0)
        await check("failing", 32.0, 4)
        assert source.health().last_duration == 5.0
        assert isinstance(source.health().last_error, TimeoutError)
        upstream.fails, upstream.takes = None, 1.0
        await world.advance(6.0)
        await check("ok", 71.0)
        # What went wrong last is kept.
        assert isinstance(source.health().last_error, TimeoutError)
        await world.advance(29.0)
        await check("idle", 100.0)
        await world.advance(50.0)
        await check("idle", 100.0)
        source.latest()
        await world.until(lambda: source.health().state != "idle")
        await check("ok", 150.0)
        await world.advance(5.0)
    await check("stopped", 155.0)
    await world.advance(5.0)
    await check("stopped", 155.0)


STEP = timedelta(microseconds=2)


@four_ways
async def test_a_source_that_fails_from_the_start_was_never_ok(world: World) -> None:
    source = Source(world.fetch(no_route), interval=1.0, idle_timeout=3.5)
    async with world.polling(source):
        await world.advance(1.0)
        assert told(source) == ("failing", 2, 0.0)
        await world.advance(9.0)
        # It keeps its count as it sleeps, and fails still once it is awake.
        assert told(source) == ("idle", 4, 0.0)
        source.latest()
        await world.advance(0.0)
        assert told(source) == ("failing", 5, 0.0)
        source.push(1)
        assert told(source) == ("ok", 0, 0.0)
        assert isinstance(source.health().last_error, ConnectionError)


@four_ways
async def test_reading_health_is_no_read(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=1.0, idle_timeout=5.0)
    async with world.polling(source) as poller:
        for _ in range(20):
            await world.advance(1.0)
            source.health()
            poller.health().as_dict()
        assert upstream.calls == [0.0, 1.0, 2.0, 3.0, 4.0]
        assert source.health().state == "idle"
        await world.advance(HOUR)
        assert len(upstream.calls) == 5


@pytest.mark.parametrize("timeout", [4.0, 10.0, 15.0])
def test_each_poll_that_a_stuck_fetch_holds_up_is_a_failure(timeout: float) -> None:
    clock = ManualClock()
    source = Source(lambda: clock.sleep(95.0), interval=10.0, timeout=timeout)
    with Poller(source, clock=clock):
        clock.advance(timeout - 1.0)
        assert told(source) == ("starting", 0, None)
        clock.advance(1.0)
        assert told(source) == ("failing", 1, timeout)
        # Those that it held up while it had time to run do not count.
        first = timeout // 10.0 * 10.0 + 10.0
        clock.advance(first - timeout - 1.0)
        assert told(source) == ("failing", 1, timeout)
        clock.advance(1.0)
        assert told(source) == ("failing", 2, timeout)
        clock.advance(90.0 - first)
        failures = 2 + int(90.0 - first) // 10
        assert told(source) == ("failing", failures, timeout)
        # It ends at 95 s, and what comes of it is ignored.
        clock.advance(9.0)
        assert told(source) == ("failing", failures, timeout)
        # The next runs out of time in turn.
        clock.advance(1.0 + timeout)
        assert told(source) == ("failing", failures + 1, timeout)


@four_ways
async def test_a_fetch_whose_time_is_the_interval_fails_once_a_poll(
    world: World,
) -> None:
    source = Source(world.upstream(takes=HOUR), interval=10.0)
    async with world.polling(source):
        for failures in range(1, 5):
            await world.advance(10.0)
            assert told(source) == ("failing", failures, 10.0)


def test_a_push_ends_the_count_of_a_stuck_fetch() -> None:
    clock = ManualClock()
    takes = [55.0, 0.0]
    source = Source(lambda: clock.sleep(takes.pop(0)), interval=10.0, timeout=5.0)
    with Poller(source, clock=clock):
        clock.advance(25.0)
        assert told(source) == ("failing", 3, 5.0)
        # One that is older than the failure takes nothing back.
        source.push(None, at=clock._hand.wall() - timedelta(seconds=26.0))
        assert told(source) == ("failing", 3, 5.0)
        clock.advance(10.0)
        assert told(source) == ("failing", 4, 5.0)
        source.push(None)
        assert told(source) == ("ok", 0, 5.0)
        clock.advance(15.0)
        assert told(source) == ("ok", 0, 5.0)
        clock.advance(10.0)
        assert told(source) == ("ok", 0, 0.0)


def test_a_stuck_fetch_counts_in_the_next_poller_too() -> None:
    clock = ManualClock()
    end = threading.Event()
    calls: list[int] = []

    def fetch() -> int:
        calls.append(1)
        if len(calls) == 1:
            end.wait(LIMIT)
        return len(calls)

    # In real time, since time by hand stands still while it runs.
    source = Source(fetch, interval=0.5, timeout=0.01)
    with Poller(source):
        wait_until(lambda: source.health().consecutive_failures == 2)
    assert source.health().state == "stopped"
    count = source.health().consecutive_failures
    time.sleep(0.6)
    # Nothing is missed while no poller runs it.
    assert source.health().consecutive_failures == count
    with Poller(source):
        assert source.health().state == "failing"
        assert source.health().consecutive_failures == count + 1
        wait_until(lambda: source.health().consecutive_failures == count + 2)
        end.set()
        wait_until(lambda: source.health().state == "ok")
        assert source.health().consecutive_failures == 0
    assert len(calls) == 2
    with Poller(source, clock=clock):
        assert source.health().state == "ok"


def test_a_fetch_left_running_can_still_run_out_of_time() -> None:
    begun, end = threading.Event(), threading.Event()

    def fetch() -> None:
        begun.set()
        end.wait(LIMIT)

    source = Source(fetch, interval=HOUR, timeout=0.5)
    with Poller(source):
        assert begun.wait(LIMIT)
    assert told(source) == ("stopped", 0, None)
    with Poller(source):
        assert source.health().state in ("starting", "failing")
        wait_until(lambda: source.health().state == "failing")
        health = source.health()
        end.set()
    assert health.consecutive_failures == 1
    # Its time began to run under the first poller.
    assert health.last_duration is not None
    assert health.last_duration >= 0.5


@four_ways
async def test_a_source_keeps_its_counts_from_one_poller_to_the_next(
    world: World,
) -> None:
    upstream = world.upstream()
    upstream.fails = error = ConnectionError("no route")
    source = Source(upstream, interval=10.0, timeout=5.0)
    async with world.polling(source):
        await world.advance(10.0)
    assert told(source) == ("stopped", 2, 0.0)
    assert source.health().last_error is error
    upstream.takes = 1.0
    async with world.polling(source) as poller:
        assert told(source) == ("failing", 2, 0.0)
        await world.advance(1.0)
        assert told(source) == ("failing", 3, 1.0)
        upstream.fails = None
        await world.advance(10.0)
        assert told(source) == ("ok", 0, 1.0)
        poller.remove(source)
        assert source.health().state == "stopped"
        poller.add(source)
        # It has a value, so it does not start anew.
        assert source.health().state == "ok"


@four_ways
async def test_a_fetch_that_a_push_outdates_counts_for_nothing(world: World) -> None:
    upstream = world.upstream(takes=2.0)
    upstream.fails = ConnectionError("no route")
    source = Source(upstream, interval=10.0, timeout=5.0)
    async with world.polling(source):
        await world.advance(1.0)
        source.push(-1)
        assert told(source) == ("ok", 0, None)
        since = source.health().since
        await world.advance(1.0)
        assert told(source) == ("ok", 0, 2.0)
        # Still, it is the latest to have failed.
        assert source.health().last_error is upstream.fails
        upstream.takes = 25.0
        await world.advance(9.0)
        source.push(-2)
        await world.advance(12.0)
        assert told(source) == ("ok", 0, 5.0)
        assert source.health().since == since


@four_ways
async def test_a_source_whose_value_has_expired_is_still_ok(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, expires_after=5.0)
    async with world.polling(source) as poller:
        await world.advance(9.0)
        assert source.latest().status == "empty"
        assert source.health().state == "ok"
        assert not poller.health().ready
    upstream.takes = 1.0
    async with world.polling(source):
        assert source.health().state == "ok"


def test_a_source_with_no_fetch_is_ok_once_pushed_to() -> None:
    clock = ManualClock()
    source: Source[int] = Source(name="door")
    assert told(source) == ("stopped", 0, None)
    with Poller(source, clock=clock) as poller:
        assert told(source) == ("starting", 0, None)
        assert not poller.health().ready
        source.push(1)
        assert told(source) == ("ok", 0, None)
        assert poller.health().ready
    assert told(source) == ("stopped", 0, None)
    source.push(2)
    assert told(source) == ("stopped", 0, None)
    with Poller(source, clock=clock):
        assert told(source) == ("ok", 0, None)


def test_a_call_that_a_fetch_ends_sees_its_health() -> None:
    fails = False

    def fetch() -> int:
        if fails:
            no_route()
        return 1

    source = Source(fetch, interval=HOUR)
    with Poller(source):
        for _ in range(200):
            fails = not fails
            reading = source.refresh(timeout=LIMIT)
            state = source.health().state
            assert state == ("ok" if reading.error is None else "failing")


@given(
    interval=st.integers(1, 5),
    timeout=st.integers(1, 7),
    takes=st.lists(st.tuples(st.integers(0, 12), st.booleans()), max_size=12),
    steps=st.lists(st.tuples(st.integers(1, 9), st.booleans()), max_size=12),
)
@settings(max_examples=150, deadline=None)
def test_health_matches_a_model(
    interval: int,
    timeout: int,
    takes: list[tuple[int, bool]],
    steps: list[tuple[int, bool]],
) -> None:
    clock = ManualClock()
    left = iter(takes)

    def fetch() -> None:
        lasts, works = next(left, (0, True))
        clock.sleep(lasts)
        if not works:
            no_route()

    # What is to happen, each with when its fetch began. All of it is on the
    # second, but for a push, which comes half a second before a step ends.
    events: list[tuple[float, str, float]] = []
    end = 0.0
    for step, is_pushed in steps:
        end += step
        if is_pushed:
            events.append((end - 0.5, "pushed", end - 0.5))
    begins = 0
    for lasts, works in [*takes, *[(0, True)] * 200]:
        ends = begins + lasts
        if lasts <= timeout:
            events.append((ends, "works" if works else "fails", begins))
        else:
            late = begins + timeout
            events.append((late, "fails", begins))
            due = (late // interval + 1) * interval
            events += [(at, "missed", begins) for at in range(due, ends, interval)]
        # The next poll is the first that is due once it has ended.
        begins = max(begins + interval, -(-ends // interval) * interval)
    events.sort(key=lambda event: event[0])

    source = Source(fetch, interval=float(interval), timeout=float(timeout))
    now, state, count, is_stuck, pushed = 0.0, "starting", 0, False, -1.0
    with Poller(source, clock=clock) as poller:
        for step, is_pushed in steps:
            for part, pushes in ((step - 0.5, is_pushed), (0.5, False)):
                clock.advance(part)
                now += part
                if pushes:
                    source.push(None)
                while events[0][0] <= now:
                    at, kind, began = events.pop(0)
                    if kind == "pushed":
                        state, count, is_stuck, pushed = "ok", 0, False, at
                    elif kind == "missed":
                        count += is_stuck
                    elif began > pushed:
                        is_stuck = kind == "fails"
                        state = "failing" if is_stuck else "ok"
                        count = count + 1 if is_stuck else 0
                health = source.health()
                assert (health.state, health.consecutive_failures) == (state, count)
                assert poller.health().ok == (state != "failing")


@four_ways
async def test_ready_agrees_with_wait_until_ready(world: World) -> None:
    upstream = world.upstream(takes=1.0)
    slow = Source(upstream, name="slow", interval=10.0, expires_after=30.0)
    door: Source[int] = Source(name="door")
    async with world.polling(slow, door) as poller:

        async def ready() -> bool:
            is_ready = poller.health().ready
            assert is_ready == await world.call(poller, "wait_until_ready", 0)
            return is_ready

        assert not await ready()
        await world.advance(1.0)
        assert not await ready()
        door.push(1)
        assert await ready()
        # One that fails still serves its value, until that has expired.
        upstream.fails = ConnectionError("no route")
        await world.advance(25.0)
        assert await ready()
        assert not poller.health().ok
        await world.advance(5.0)
        assert not await ready()
        poller.remove(slow)
        assert await ready()
        assert list(poller.health().sources) == ["door"]
    assert await ready()
    assert poller.health().sources["door"].state == "stopped"


def test_sources_of_one_name_are_told_apart() -> None:
    names = ["a", "b", "a", "a (2)", "a", "b"]
    sources: list[Source[int]] = [Source(name=name) for name in names]
    sources[2].push(1)
    with Poller(*sources) as poller:
        named = poller.health().sources
    assert list(named) == ["a", "b", "a (2)", "a (2) (2)", "a (3)", "b (2)"]
    assert [name for name, each in named.items() if each.state == "ok"] == ["a (2)"]
    assert Poller().health() == Health(ready=True, sources={})
    # One that is called so already keeps its name.
    sources = [Source(name=name) for name in ("a (2)", "a", "a", "a")]
    assert list(Poller(*sources).health().sources) == ["a (2)", "a", "a (3)", "a (4)"]
    # However many there are.
    many = Poller(*(Source[int](name="a") for _ in range(5000)))
    began = time.monotonic()
    assert len(many.health().sources) == 5000
    assert time.monotonic() - began < 5.0


def test_health_is_plain_as_a_dict() -> None:
    clock = ManualClock()
    battery = Source(lambda: 81.5, name="battery", interval=10.0)
    pose = Source(no_route, name="pose", interval=10.0)
    with Poller(battery, pose, clock=clock) as poller:
        clock.advance(0.0)
        health = poller.health()
    since = health.sources["pose"].since
    assert json.loads(json.dumps(health.as_dict(), allow_nan=False)) == {
        "ready": False,
        "ok": False,
        "sources": {
            "battery": {
                "state": "ok",
                "since": since.isoformat(),
                "consecutive_failures": 0,
                "last_error": None,
                "last_duration": 0.0,
            },
            "pose": {
                "state": "failing",
                "since": since.isoformat(),
                "consecutive_failures": 1,
                "last_error": {"type": "ConnectionError", "message": "no route"},
                "last_duration": 0.0,
            },
        },
    }


def test_health_is_a_fixed_record() -> None:
    health = SourceHealth(
        state="failing",
        since=NOON,
        consecutive_failures=2,
        last_error=ConnectionError("no route", 5),
        last_duration=0.25,
    )
    overall = Health(ready=False, sources={"pose": health})
    assert overall.ok is False
    assert Health(ready=False, sources={}).ok is True
    names = {"SourceHealth": SourceHealth, "Health": Health, "datetime": dates}
    for record in (health, overall):
        for twin in (
            pickle.loads(pickle.dumps(record)),
            copy.deepcopy(record),
            eval(repr(record), names),
        ):
            assert twin == record
    with pytest.raises(AttributeError, match="cannot assign to field 'state'"):
        health.state = "ok"  # type: ignore[misc]
    with pytest.raises(AttributeError, match="cannot assign to field 'ready'"):
        overall.ready = True  # type: ignore[misc]
    assert hash(pickle.loads(pickle.dumps(health))) == hash(health)
    assert health != SourceHealth(state="failing", since=NOON)
    assert health != SourceHealth(
        state="failing",
        since=NOON,
        consecutive_failures=2,
        last_error=ConnectionError("no route", 6),
        last_duration=0.25,
    )
    assert health != "failing"
