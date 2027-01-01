"""Several sources read together, with or without a wait."""

import asyncio
import copy
import pickle
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy import polling
from aloy.polling import (
    EmptyReadingError,
    ManualClock,
    Poller,
    Reading,
    Snapshot,
    Source,
    derive,
    snapshot,
    snapshot_async,
)

from .worlds import LIMIT, World, four_ways

NOON = datetime(2027, 1, 1, 12, tzinfo=UTC)


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


def pushed(value: Any, name: str = "pushed", **settings: Any) -> Source[Any]:
    source: Source[Any] = Source(name=name, **settings)
    source.push(value)
    return source


@four_ways
async def test_a_snapshot_has_a_reading_of_each_source(world: World) -> None:
    slow = Source(world.upstream(), interval=10.0, fresh_for=12.0)
    quick = Source(world.upstream(), interval=3.0)
    broken = world.upstream()
    third = Source(broken, interval=4.0)
    async with world.polling(slow, quick, third):
        await world.advance(0)
        broken.fails = ConnectionError("no route")
        await world.advance(5.0)
        snap = snapshot(slow, third, quick)
        assert snap[slow] == slow.latest()
        assert snap[quick] == quick.latest()
        assert snap[third] == third.latest()
        assert snap[third].error is broken.fails
        assert [snap[each].age for each in (slow, third, quick)] == [5.0, 5.0, 2.0]
        assert (snap.oldest_age, snap.skew) == (5.0, 3.0)
        # It is fixed, whatever comes next.
        await world.advance(30.0)
        assert (snap[quick].value, snap.oldest_age, snap.skew) == (2, 5.0, 3.0)


def test_it_is_a_mapping_in_the_order_given() -> None:
    a, b, c = pushed(1, "a"), pushed(2, "b"), pushed(3, "c")
    snap = snapshot(c, a)
    assert list(snap) == list(snap.keys()) == [c, a]
    assert [reading.value for reading in snap.values()] == [3, 1]
    assert {source.name: reading.value for source, reading in snap.items()} == {
        "c": 3,
        "a": 1,
    }
    assert len(snap) == 2
    assert a in snap
    assert b not in snap
    assert snap.get(b) is None
    with pytest.raises(KeyError, match=r"'b' is not in this snapshot.*has 'c', 'a'"):
        snap[b]
    with pytest.raises(KeyError, match=r"'a' is not a source.*as in snap\[pose\]"):
        snap["a"]  # type: ignore[index]


def test_an_empty_reading_leaves_no_oldest_age(clock: ManualClock) -> None:
    lost = ConnectionError("no route")

    def fetch() -> int:
        raise lost

    there = pushed(1, "there")
    never: Source[int] = Source(name="never")
    broken = Source(fetch, name="broken", interval=1.0)
    with Poller(there, never, broken, clock=clock):
        clock.advance(0)
        snap = snapshot(there, broken, never)
    for member in ("oldest_age", "skew"):
        with pytest.raises(EmptyReadingError) as caught:
            getattr(snap, member)
        assert str(caught.value) == (
            f"this snapshot has no {member}, since it has no value of 'broken', "
            "'never': no fetch of source 'broken' has succeeded yet. Check the "
            "status of each reading first"
        )
        assert caught.value.__cause__ is lost
    # The rest is there all the same.
    assert snap[there].value == 1
    assert snap[broken].error is lost
    assert snap[never] == Reading()


def test_one_of_no_sources_is_empty() -> None:
    snap = snapshot()
    assert len(snap) == 0
    with pytest.raises(EmptyReadingError, match="of no sources"):
        assert snap.oldest_age
    assert len(snapshot(max_age=0.0, timeout=1.0)) == 0
    assert repr(snap) == "<Snapshot of no sources>"


def test_a_source_given_twice_is_read_and_fetched_once(clock: ManualClock) -> None:
    calls: list[None] = []
    state = Source(lambda: calls.append(None), interval=10.0)
    with Poller(state, clock=clock):
        clock.advance(5.0)
        snap = snapshot(state, state, max_age=1.0)
        assert list(snap) == [state]
        assert snap.oldest_age == 0.0
        assert len(calls) == 2


@four_ways
async def test_with_a_max_age_it_fetches_what_is_older_and_waits_once(
    world: World,
) -> None:
    a, b = world.upstream(takes=2.0), world.upstream(takes=3.0)
    c = world.upstream()
    sources = [Source(each, interval=100.0) for each in (a, b, c)]
    first, second, third = sources
    async with world.polling(*sources):
        await world.advance(10.0)
        # All of it is recent enough.
        snap = await world.call(polling, "snapshot", *sources, max_age=10.0)
        assert [snap[each].value for each in sources] == [1, 1, 1]
        third.push(5)
        asked = world.begin(polling, "snapshot", *sources, max_age=1.0)
        await world.heard(first, 1)
        await world.heard(second, 1)
        await world.advance(2.9)
        assert not asked.done()
        await world.advance(0.1)
        snap = await world.result(asked)
        assert [snap[each].value for each in sources] == [2, 2, 5]
        assert [snap[each].age for each in sources] == [1.0, 0.0, 3.0]
        assert (snap.oldest_age, snap.skew) == (3.0, 3.0)
        assert a.calls[1:] == b.calls[1:] == [10.0]
        assert len(c.calls) == 1
        assert not any(source._ears for source in sources)


@four_ways
async def test_its_timeout_is_for_all_of_them(world: World) -> None:
    a, b = world.upstream(takes=1.0), world.upstream(takes=4.0)
    first, second = Source(a, interval=100.0), Source(b, interval=100.0)
    async with world.polling(first, second):
        await world.advance(10.0)
        asked = world.begin(polling, "snapshot", first, second, max_age=0, timeout=2.0)
        await world.heard(first, 1)
        await world.heard(second, 1)
        await world.advance(2.0)
        snap = await world.result(asked)
        # What came in time is there, and what did not is as it was.
        assert [snap[first].value, snap[first].age] == [2, 1.0]
        assert [snap[second].value, snap[second].age] == [1, 8.0]
        # The fetch goes on for the others.
        await world.advance(2.0)
        assert second.latest().value == 2
        # It asks, and does not wait.
        snap = await world.call(
            polling, "snapshot", first, second, max_age=1.0, timeout=0
        )
        assert snap[first].value == 2
        await world.advance(4.0)
        # The second was new enough.
        assert [len(a.calls), len(b.calls)] == [3, 2]


@four_ways
async def test_a_fetch_that_fails_leaves_the_stored_reading(world: World) -> None:
    broken, works = world.upstream(), world.upstream()
    a, b = Source(broken, interval=100.0), Source(works, interval=100.0)
    async with world.polling(a, b):
        await world.advance(10.0)
        broken.fails = ConnectionError("no route")
        snap = await world.call(polling, "snapshot", a, b, max_age=1.0)
        assert (snap[a].value, snap[a].age) == (1, 10.0)
        assert snap[a].error is broken.fails
        assert (snap[b].value, snap[b].age) == (2, 0.0)
        assert snap.skew == 10.0


def test_it_does_not_wait_for_what_cannot_come(clock: ManualClock) -> None:
    fast, stopped = Source(lambda: 1, interval=10.0), Source(lambda: 2, interval=10.0)
    given = pushed(3)
    assert snapshot(stopped, given, max_age=0.0)[stopped] == Reading()
    with Poller(stopped, clock=clock):
        clock.advance(0)
    with Poller(fast, given, clock=clock):
        given.push(4)
        clock.advance(25.0)
        snap = snapshot(stopped, given, fast, max_age=1.0)
        assert [reading.age for reading in snap.values()] == [25.0, 25.0, 0.0]


def test_the_sources_are_fetched_at_the_same_time() -> None:
    both = threading.Barrier(2)

    def fetch() -> int:
        # Neither ends before the other has begun.
        both.wait(LIMIT)
        return 1

    a, b = Source(fetch, interval=100.0), Source(fetch, interval=100.0)
    with Poller(a, b) as poller:
        assert poller.wait_until_ready(timeout=LIMIT)
        snap = snapshot(a, b, max_age=0.0, timeout=LIMIT)
        assert [reading.error for reading in snap.values()] == [None, None]
        assert a._held.number == b._held.number == 2


@four_ways
async def test_it_shares_a_fetch_that_is_running(world: World) -> None:
    upstream = world.upstream(takes=3.0)
    source, other = Source(upstream, interval=100.0), pushed(1)
    async with world.polling(source, other):
        await world.advance(1.0)
        asked = world.begin(polling, "snapshot", other, source, max_age=5.0)
        await world.heard(source, 1)
        await world.advance(2.0)
        assert (await world.result(asked))[source].age == 0.0
        assert upstream.calls == [0.0]


@four_ways
async def test_its_timeout_goes_by_the_clock_of_what_is_polled(world: World) -> None:
    upstream = world.upstream(takes=5 * LIMIT)
    source, unpolled = Source(upstream, interval=10 * LIMIT), pushed(1)
    async with world.polling(source):
        asked = world.begin(
            polling, "snapshot", unpolled, source, max_age=0.0, timeout=3 * LIMIT
        )
        await world.heard(source, 1)
        await world.advance(3 * LIMIT)
        assert (await world.result(asked))[source] == Reading()


def test_each_age_is_by_the_clock_of_its_poller() -> None:
    clocks = [ManualClock(), ManualClock()]
    a, b = pushed(1), pushed(2)
    both = derive(max, a, b)
    with Poller(a, clock=clocks[0]), Poller(b, clock=clocks[1]):
        a.push(1)
        b.push(2)
        clocks[0].advance(5.0)
        clocks[1].advance(50.0)
        assert [each.age for each in snapshot(a, both, b).values()] == [5.0, 50.0, 50.0]


def test_a_task_that_is_cancelled_leaves_the_fetches_to_others() -> None:
    async def main() -> None:
        clock = ManualClock()
        begun: list[None] = []

        async def fetch() -> int:
            begun.append(None)
            await clock.sleep_async(5.0)
            return len(begun)

        a, b = Source(fetch, interval=100.0), Source(fetch, interval=100.0)
        async with Poller(a, b, clock=clock):
            task = asyncio.create_task(snapshot_async(a, b, max_age=1.0))
            while not (a._ears and b._ears):
                await asyncio.sleep(0)
            await clock.advance_async(1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not a._ears and not b._ears
            await clock.advance_async(4.0)
            assert a.latest().status == b.latest().status == "fresh"
            assert len(begun) == 2

    asyncio.run(main())


def test_derived_sources_are_fetched_by_what_they_start_from(
    clock: ManualClock,
) -> None:
    calls: list[None] = []

    def read_state() -> dict[str, float]:
        calls.append(None)
        return {"charge": 0.8, "speed": float(len(calls))}

    state = Source(read_state, interval=10.0)
    speed = derive(lambda message: message["speed"], state, name="speed")
    load = pushed(1.0, "load")
    ratio = derive(lambda speed, load: speed / load, speed, load, name="ratio")
    with Poller(state, load, clock=clock):
        load.push(1.0)
        clock.advance(4.0)
        snap = snapshot(ratio, state, speed)
        assert snap[ratio] == ratio.latest()
        assert snap[speed] == speed.latest()
        assert snap[state] == state.latest()
        assert snap[ratio].value == snap[speed].value == 1.0
        # One fetch, though three of them need it.
        snap = snapshot(ratio, state, speed, max_age=1.0)
        assert len(calls) == 2
        assert snap[ratio].value == snap[speed].value == 2.0
        # As old as the load, which nothing fetches.
        assert [reading.age for reading in snap.values()] == [4.0, 0.0, 0.0]


def test_parts_of_one_message_are_never_mixed_with_the_next() -> None:
    state: Source[tuple[int, int]] = Source(name="state")
    left = derive(lambda message: message[0], state)
    right = derive(lambda message: message[1], state)
    state.push((0, 0))
    done = threading.Event()

    def read() -> int:
        reads = 0
        while not done.is_set():
            snap = snapshot(left, state, right)
            assert snap[left].value == snap[right].value == snap[state].value[0]
            assert snap.skew == 0.0
            reads += 1
        return reads

    with ThreadPoolExecutor(3) as pool:
        readers = [pool.submit(read) for _ in range(3)]
        try:
            end, count = time.monotonic() + 0.5, 0
            while time.monotonic() < end:
                count += 1
                state.push((count, count))
        finally:
            done.set()
        assert all(reader.result(LIMIT) for reader in readers)


def test_all_ages_are_of_one_moment(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0]

    def tick() -> int:
        now[0] += 1_000_000_000
        return now[0]

    a, b = pushed(1), pushed(2)
    both = derive(max, b, a)
    between = (b._held.arrived - a._held.arrived) / 1e9
    now[0] = b._held.arrived
    # A clock that is a second further on each time that it is asked.
    monkeypatch.setattr(a._held.clock, "now", tick, raising=False)
    snap = snapshot(a, b, both)
    assert snap[b].age == 1.0
    assert snap.skew == pytest.approx(between)
    assert snap[both].age == snap[a].age == snap.oldest_age


def test_a_snapshot_counts_as_a_read(clock: ManualClock) -> None:
    calls: list[None] = []
    asleep = Source(lambda: calls.append(None), interval=1.0, idle_timeout=3.0)
    other = pushed(1)
    part = derive(lambda *values: values, asleep, other)
    with Poller(asleep, other, clock=clock):
        for source in (asleep, part):
            other.push(1)
            for count in range(1, 6):
                clock.advance(2.0)
                assert snapshot(other, source).oldest_age == 2.0 * count
            assert not asleep._asleep
            clock.advance(20.0)
            assert asleep._asleep
            other.push(1)
            # It wakes the source, and the next has what that fetches.
            assert snapshot(other, source)[source].age > 15.0
            clock.advance(0)
            assert snapshot(other, source)[source].age == 0.0


def test_so_does_one_that_finds_no_need_to_fetch(clock: ManualClock) -> None:
    source = Source(lambda: None, interval=1.0, idle_timeout=3.0)
    with Poller(source, clock=clock):
        for _ in range(5):
            clock.advance(2.0)
            snapshot(source, max_age=100.0)
        assert not source._asleep


def test_what_makes_no_sense_is_refused(clock: ManualClock) -> None:
    a = pushed(1, "a")
    with pytest.raises(TypeError, match=r"given \[.*snapshot\(\*sources\)"):
        snapshot([a])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="given 1"):
        snapshot(a.latest().value)
    with pytest.raises(TypeError, match=r"no max_age.*max_age=1.0, timeout=0.5"):
        snapshot(a, timeout=1.0)
    with pytest.raises(ValueError, match="max_age must be 0 or more"):
        snapshot(a, max_age=-1.0)
    with pytest.raises(ValueError, match="max_age must be 0 or more"):
        snapshot(max_age=-1.0)
    with pytest.raises(TypeError, match=r"Pass its total_seconds\(\)"):
        snapshot(a, max_age=timedelta(seconds=1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timeout must be from 0"):
        snapshot(a, max_age=1.0, timeout=-1.0)
    with pytest.raises(ValueError, match="timeout must be from 0"):
        snapshot(max_age=1.0, timeout=-1.0)

    async def main() -> None:
        # What never waits is for an event loop too.
        assert snapshot(a)[a].value == 1
        with pytest.raises(RuntimeError, match=r"await snapshot_async\("):
            snapshot(a, max_age=1.0)
        with pytest.raises(TypeError, match="max_age"):
            await snapshot_async(a)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="max_age must be a number"):
            await snapshot_async(a, max_age=None)  # type: ignore[arg-type]
        assert (await snapshot_async(a, max_age=0.0, timeout=0))[a].value == 1

    asyncio.run(main())


def test_a_fetch_that_would_wait_for_itself_is_told(clock: ManualClock) -> None:
    sources: list[Source[Any]] = []

    def fetch() -> Any:
        # To look at it is fine.
        assert snapshot(*sources)[sources[1]] == Reading()
        return snapshot(*sources, max_age=1.0)

    sources.append(pushed(1))
    sources.append(Source(fetch, name="state", interval=10.0))
    with Poller(*sources, clock=clock):
        clock.advance(0)
        assert str(sources[1].latest().error) == (
            "the fetch of source 'state' called snapshot on its own source, and "
            "would wait for itself to end. Read the last value with source.latest()"
        )


def test_one_can_be_made_by_hand() -> None:
    a, b = pushed(1, "a"), pushed(2, "b")
    readings = {a: Reading(5, at=NOON, age=3.0), b: Reading(6, at=NOON, age=0.5)}
    snap = Snapshot(readings)
    assert (snap[a].value, snap.oldest_age, snap.skew) == (5, 3.0, 2.5)
    assert snap == Snapshot(dict(reversed(readings.items()))) == readings
    assert snap != Snapshot({a: readings[a]})
    del readings[b]
    assert b in snap
    assert repr(Snapshot(readings)) == f"<Snapshot of 'a': {readings[a]!r}>"
    for wrong in ({"a": readings[a]}, {a: 5}, [a], a):
        with pytest.raises(TypeError, match=r"call snapshot\(pose, battery\)"):
            Snapshot(wrong)  # type: ignore[arg-type]


def test_it_cannot_be_changed_hashed_or_copied() -> None:
    a = pushed(1, "a")
    snap = snapshot(a)
    with pytest.raises(AttributeError):
        snap.skew = 1.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        snap[a] = Reading()  # type: ignore[index]
    with pytest.raises(TypeError, match="unhashable"):
        hash(snap)
    for copied in (pickle.dumps, copy.copy, copy.deepcopy):
        with pytest.raises(TypeError, match=r"as in list\(snap\.values\(\)\)"):
            copied(snap)
    assert pickle.loads(pickle.dumps(list(snap.values()))) == [snap[a]]


Step = tuple[str, int]


@given(
    steps=st.lists(
        st.one_of(
            st.tuples(st.just("advance"), st.integers(0, 4)),
            st.tuples(st.just("fails"), st.integers(0, 1)),
            st.tuples(st.just("push"), st.integers(0, 6)),
        ),
        max_size=12,
    ),
    chosen=st.lists(st.integers(0, 4), max_size=6),
    max_age=st.none() | st.integers(0, 8),
)
@settings(deadline=None, max_examples=200)
def test_it_has_what_a_read_of_each_would_give(
    steps: list[Step], chosen: list[int], max_age: int | None
) -> None:
    def make(clock: ManualClock) -> tuple[list[Source[Any]], Callable[[], None]]:
        fails, count = False, 0

        def fetch() -> int:
            nonlocal count
            count += 1
            if fails:
                raise ConnectionError("no route")
            return count

        a = Source(fetch, interval=3.0, fresh_for=4.0, expires_after=9.0)
        b: Source[int] = Source(fresh_for=5.0, expires_after=11.0)
        half = derive(lambda a: a // 2, a)
        ratio = derive(lambda a, b: a / b, half, b)
        both = derive(lambda *values: values, ratio, a)

        def go() -> None:
            nonlocal fails
            for step, by in steps:
                if step == "advance":
                    clock.advance(by)
                elif step == "fails":
                    fails = bool(by)
                else:
                    b.push(by)

        return [a, b, half, ratio, both], go

    # Two programs that do the same, one of which reads each source on its own.
    clock, other = ManualClock(), ManualClock()
    sources, go = make(clock)
    alone, go_alone = make(other)
    with Poller(*sources[:2], clock=clock), Poller(*alone[:2], clock=other):
        go()
        go_alone()
        snap = snapshot(*[sources[i] for i in chosen], max_age=max_age)
        for i in chosen:
            if max_age is not None:
                alone[i].get(max_age=max_age)
        want = {i: alone[i].latest() for i in chosen}
    for i, reading in want.items():
        got = snap[sources[i]]
        assert got._members()[:2] == reading._members()[:2]
        assert got.value_or(None) is None or got.age == reading.age
        assert type(got.error) is type(reading.error)
    if want and all(reading.status != "empty" for reading in want.values()):
        ages = [reading.age for reading in want.values()]
        assert snap.oldest_age == max(ages)
        assert snap.skew == max(ages) - min(ages)
