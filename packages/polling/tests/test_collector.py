"""A window of a source's past values, under either limit or both."""

import asyncio
import copy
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

from aloy.polling import Collector, Fetched, ManualClock, Poller, Source, derive

from .worlds import LIMIT, World, four_ways, time_of, wait_until


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


def values(history: Collector[Any]) -> list[Any]:
    return [reading.value for reading in history.readings()]


@four_ways
async def test_it_has_each_value_and_nothing_for_what_failed(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0, fresh_for=15.0)
    async with world.polling(source):
        with Collector(source, max_len=3) as history:
            assert history.readings() == []
            await world.advance(0)
            first = source.latest()
            await world.advance(10.0)
            second = source.latest()
            upstream.fails = ConnectionError("no route")
            # It fails, turns stale and fails again.
            await world.advance(25.0)
            assert source.latest().status == "stale"
            assert history.readings() == [first, second]
            upstream.fails = None
            await world.advance(20.0)
            # Each is as it was when it came.
            window = history.readings()
            assert [reading.value for reading in window] == [2, 5, 6]
            assert [reading.age for reading in window] == [0.0, 0.0, 0.0]
            assert {(each.status, each.error) for each in window} == {("fresh", None)}
            assert window[0] == second
            # The list is the caller's own.
            window.clear()
            assert len(history.readings()) == 3


def test_a_value_is_there_as_soon_as_the_source_has_it() -> None:
    door: Source[int] = Source(name="door")
    with Collector(door, max_len=5) as history:
        for count in range(20):
            # With no poller, and nothing to wait for with one.
            door.push(count)
            assert values(history)[-1] == count
        with Poller(door):
            for count in range(20, 200):
                door.push(count)
                assert values(history)[-1] == count
        assert values(history) == [195, 196, 197, 198, 199]


@four_ways
async def test_a_call_that_fetches_comes_back_after_its_value_is_there(
    world: World,
) -> None:
    source = Source(world.upstream(), interval=100.0)
    async with world.polling(source):
        with Collector(source, max_len=5) as history:
            for count in range(1, 9):
                reading = await world.call(source, "refresh")
                assert history.readings()[-1] == reading
                assert reading.value >= count


def test_it_starts_with_the_value_that_is_stored(clock: ManualClock) -> None:
    source: Source[str] = Source(expires_after=20.0)
    source.push("there")
    with Poller(source, clock=clock):
        source.push("newer")
        clock.advance(10.0)
        history = Collector(source, max_len=5)
        assert history.readings() == [source.latest()]
        assert history.readings()[0].age == 10.0
        assert Collector(source, max_age=10.0).readings() == [source.latest()]
        # Not if that is too old by now, for either.
        assert Collector(source, max_age=9.0).readings() == []
        clock.advance(10.0)
        assert Collector(source, max_len=5).readings() == []
        # What was collected stays.
        assert values(history) == ["newer"]


def test_the_window_of_a_quiet_source_empties(clock: ManualClock) -> None:
    source: Source[int] = Source()
    with Poller(source, clock=clock), Collector(source, max_age=10.0) as history:
        for count in range(5):
            source.push(count)
            clock.advance(3.0)
        # It is 15 s, and a value may be 10 s old and no more.
        assert values(history) == [2, 3, 4]
        clock.advance(1.0)
        assert values(history) == [2, 3, 4]
        clock.advance(0.001)
        assert values(history) == [3, 4]
        clock.advance(30.0)
        assert history.readings() == history.drain() == []


def test_a_value_is_as_old_as_it_says(clock: ManualClock) -> None:
    ages = iter([8.0, 2.0, 1.0])
    source = Source(lambda: Fetched(0, age=next(ages)), interval=5.0, fresh_for=60.0)
    with Poller(source, clock=clock), Collector(source, max_age=10.0) as history:
        clock.advance(0)
        assert [reading.age for reading in history.readings()] == [8.0]
        clock.advance(5.0)
        # It was obtained 13 s ago, though it came 5 s ago.
        assert [reading.age for reading in history.readings()] == [2.0]
        source.push(1, age=9.5)
        source.push(2, at=source.latest().at + timedelta(seconds=9.0))
        # One that leaves before another that came first.
        clock.advance(1.0)
        assert values(history) == [0, 2]


def test_memory_does_not_grow_while_nobody_looks(
    clock: ManualClock, caplog: pytest.LogCaptureFixture
) -> None:
    source: Source[int] = Source()
    part = derive(lambda count: count, source)
    with Poller(source, clock=clock):
        kept = [
            Collector(each, max_age=5.0, changed=changed)
            for each in (source, part)
            for changed in (False, True)
        ]
        for count in range(50):
            source.push(count)
            clock.advance(1.0)
        assert [len(each._window) + len(each._waiting) for each in kept] == [6] * 4
    # With no poller, some wait to be computed or compared.
    unpolled: Source[int] = Source()
    with Collector(unpolled, max_age=0.001, changed=True) as history:
        for count in range(1500):
            unpolled.push(count)
        time.sleep(0.002)
        unpolled.push(0)
        assert len(history._waiting) == 1000
    limited = [Collector(part, max_len=3), Collector(part, max_len=2000)]
    for count in range(3000):
        source.push(count)
    assert [len(each._waiting) for each in limited] == [1000, 2000]
    assert values(limited[0]) == [2997, 2998, 2999]
    assert values(limited[1]) == list(range(1000, 3000))
    # Those had made way for the next in any case.
    assert caplog.records == []


@pytest.mark.parametrize("kind", ["plain", "derived", "changed"])
@pytest.mark.parametrize("polled", [True, False])
def test_drain_loses_and_repeats_nothing(kind: str, polled: bool) -> None:
    source: Source[int] = Source()
    other = derive(lambda count: count, source) if kind == "derived" else source
    history = Collector(other, max_len=10**6, changed=kind == "changed")
    count, done = 0, threading.Event()

    def take() -> list[int]:
        taken: list[int] = []
        while not done.is_set():
            batch = [reading.value for reading in history.drain()]
            assert batch == sorted(batch)
            taken += batch
            history.readings()
            time.sleep(0.0001)
        return taken

    def run() -> list[int]:
        nonlocal count
        with ThreadPoolExecutor(2) as pool:
            takers = [pool.submit(take) for _ in range(2)]
            try:
                end = time.monotonic() + 0.4
                while time.monotonic() < end:
                    for _ in range(50):
                        source.push(count)
                        count += 1
                    time.sleep(0.0005)
            finally:
                done.set()
            return [each for taker in takers for each in taker.result(LIMIT)]

    if polled:
        with Poller(source):
            taken = run()
    else:
        taken = run()
    taken += [reading.value for reading in history.drain()]
    assert sorted(taken) == list(range(count))
    assert history.readings() == []


def test_an_open_one_keeps_its_source_awake(clock: ManualClock) -> None:
    calls: list[float] = []
    source = Source(
        lambda: calls.append(time_of(clock)), interval=1.0, idle_timeout=3.0
    )
    part = derive(lambda value: value, source)
    with Poller(source, clock=clock):
        for each in (source, part):
            clock.advance(20.0)
            assert source._asleep
            # It wakes the source, as an open subscription does.
            with Collector(each, max_len=5) as history:
                before = len(calls)
                clock.advance(20.0)
                assert len(calls) == before + 21
                assert len(history.readings()) == 5
            clock.advance(2.0)
            assert not source._asleep
            clock.advance(20.0)
            assert source._asleep
            assert not source._ears


def test_a_closed_one_keeps_what_it_has(clock: ManualClock) -> None:
    source: Source[int] = Source()
    part = derive(lambda count: count, source)
    with Poller(source, clock=clock):
        source.push(1)
        kept = [Collector(source, max_age=5.0), Collector(part, max_len=5)]
        other = Collector(part, max_len=5)
        source.push(2)
        for history in kept:
            assert repr(history).endswith(", open>")
            history.close()
            history.close()
            assert repr(history).endswith(", closed>")
        source.push(3)
        assert [values(history) for history in kept] == [[1, 2], [1, 2]]
        # The other goes on, whose inputs are followed still.
        assert values(other) == [1, 2, 3]
        clock.advance(6.0)
        # Its limit holds all the same.
        assert values(kept[0]) == []
        assert [reading.value for reading in kept[1].drain()] == [1, 2]
        assert kept[1].readings() == []
        other.close()
        assert not source._ears
        assert part._followers == 0  # type: ignore[attr-defined]


def test_it_goes_on_when_its_poller_stops_and_another_starts() -> None:
    counts = iter(range(1, 100))
    source = Source(lambda: next(counts), interval=10.0)
    part = derive(lambda count: -count, source)
    histories = [Collector(source, max_age=25.0), Collector(part, max_age=25.0)]
    for _ in range(2):
        clock = ManualClock()
        with Poller(source, clock=clock):
            clock.advance(10.0)
    # The clock that it goes by now has moved on by 10 s, twice.
    assert [values(each) for each in histories] == [[1, 2, 3, 4], [-1, -2, -3, -4]]
    with Poller(source, clock=(clock := ManualClock())):
        clock.advance(6.0)
        # The first is 26 s old, and so is no more there.
        assert values(histories[0]) == [2, 3, 4, 5]
        assert values(histories[1]) == [-2, -3, -4, -5]


def test_a_value_from_before_the_poller_ages_by_its_clock(clock: ManualClock) -> None:
    source: Source[str] = Source()
    with Collector(source, max_age=10.0) as history:
        source.push("seed")
        with Poller(source, clock=clock):
            clock.advance(9.0)
            assert values(history) == ["seed"]
            clock.advance(2.0)
            assert values(history) == []


def test_a_derived_value_is_computed_on_the_poller_once() -> None:
    threads: list[str] = []

    def double(count: int) -> int:
        threads.append(threading.current_thread().name)
        return 2 * count

    source: Source[int] = Source()
    part = derive(double, source)
    with Poller(source), Collector(part, max_len=5) as history:
        source.push(1)
        # Without a look at the window.
        wait_until(lambda: len(history._window) == 1)
        assert threads == ["aloy-polling-callbacks"]
        assert values(history) == [2]
        assert part.latest().value == 2
        assert len(threads) == 1


def test_it_does_not_hold_on_to_what_a_value_is_computed_from(
    clock: ManualClock,
) -> None:
    class Message:
        count = 1

    source: Source[Message] = Source()
    part = derive(lambda message: message.count, source)
    with Poller(source, clock=clock), Collector(part, max_len=5) as history:
        messages = []
        for _ in range(4):
            message = Message()
            messages.append(weakref.ref(message))
            source.push(message)
        del message
        clock.advance(0)
        gc.collect()
        # The source has the last one still.
        assert [each() is None for each in messages] == [True, True, True, False]
        assert values(history) == [1, 1, 1, 1]


def test_no_thread_is_needed_for_a_source_that_is_not_derived() -> None:
    source = Source(lambda: 1, interval=0.01)
    with Poller(source) as poller, Collector(source, max_len=5) as history:
        wait_until(lambda: len(history.readings()) == 5)
        assert poller._run is not None
        names = {thread.name for thread in threading.enumerate()}
        assert "aloy-polling-callbacks" not in names


def test_a_function_that_raises_adds_nothing(clock: ManualClock) -> None:
    source: Source[int] = Source()
    inverse = derive(lambda count: 12 // count, source)
    with Collector(inverse, max_len=3) as history:
        for count in (1, 2, 3, 0, 0, 4, 0):
            source.push(count)
        # None of the three made way for what never was a value.
        assert values(history) == [6, 4, 3]
        with Poller(source, clock=clock):
            for count in (0, 6, 0):
                source.push(count)
            clock.advance(0)
            assert values(history) == [4, 3, 2]


def test_one_input_with_no_value_adds_nothing(clock: ManualClock) -> None:
    a: Source[int] = Source(expires_after=5.0)
    b: Source[int] = Source()
    total = derive(lambda a, b: a + b, a, b)
    with Poller(a, b, clock=clock), Collector(total, max_len=5) as history:
        b.push(1)
        assert history.readings() == []
        a.push(10)
        b.push(2)
        clock.advance(5.0)
        b.push(3)
        assert values(history) == [11, 12]
        a.push(20)
        assert values(history) == [11, 12, 23]


def test_changed_leaves_out_what_is_equal(clock: ManualClock) -> None:
    source: Source[float] = Source(fresh_for=5.0)
    with Poller(source, clock=clock):
        history = Collector(source, max_len=10, changed=True)
        for value in (1, 1, 1.0, 2, 1, 1):
            source.push(value)
            clock.advance(6.0)
        assert values(history) == [1, 2, 1]
        # It is the first of each, with the time at which it changed.
        window = history.readings()
        assert (window[1].at - window[0].at, window[2].at - window[1].at) == (
            timedelta(seconds=18.0),
            timedelta(seconds=6.0),
        )
        history.drain()
        source.push(1)
        assert history.readings() == []
        source.push(3)
        assert values(history) == [3]


def test_what_cannot_be_compared_is_a_change() -> None:
    class Array:
        def __eq__(self, other: object) -> bool:
            raise ValueError("the truth of an array is ambiguous")

        __hash__ = None  # type: ignore[assignment]

    source: Source[Array] = Source()
    with Collector(source, max_len=10, changed=True) as history:
        array = Array()
        for each in (array, array, Array()):
            source.push(each)
        assert len(history.readings()) == 2


def test_too_many_to_compare_are_told_of(caplog: pytest.LogCaptureFixture) -> None:
    source: Source[int] = Source(name="door")
    with Collector(source, max_len=10, changed=True) as history:
        for count in range(1000):
            source.push(count)
        assert values(history) == list(range(990, 1000))
        assert caplog.records == []
        for count in range(1005):
            source.push(count)
        history.readings()
        history.readings()
    assert [(each.levelname, each.getMessage()) for each in caplog.records] == [
        (
            "WARNING",
            "a collector of source 'door' has lost 5 values, which came before the "
            "last was compared. Run a poller for the source, or look more often",
        )
    ]


def test_a_log_handler_that_raises_fails_no_look(clock: ManualClock) -> None:
    class Broken(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            raise OSError("the disk is full")

    def leave(count: int) -> int:
        if count == 1:
            raise SystemExit
        return count

    source: Source[int] = Source()
    handler = Broken()
    logger = logging.getLogger("aloy.polling")
    logger.addHandler(handler)
    try:
        with Collector(source, max_len=10, changed=True) as history:
            for count in range(1001):
                source.push(count)
            assert values(history) == list(range(991, 1001))
        history = Collector(derive(leave, source), max_len=5)
        with Poller(source, clock=clock):
            for count in range(3):
                source.push(count)
            clock.advance(0)
            assert values(history) == [1000, 0, 2]
    finally:
        logger.removeHandler(handler)


@pytest.mark.parametrize("changed", [True, False])
def test_it_asks_for_one_turn_however_many_values_wait(changed: bool) -> None:
    """A callback that is stuck must not let what the poller has to do pile up."""
    source: Source[int] = Source()
    each = source if changed else derive(lambda count: count, source)
    stuck, free = threading.Event(), threading.Event()

    def block(reading: object) -> None:
        stuck.set()
        free.wait(LIMIT)

    with Poller(source) as poller, Collector(each, max_len=5, changed=changed) as kept:
        other: Source[int] = Source()
        poller.add(other)
        other.subscribe(block)
        other.push(1)
        assert stuck.wait(LIMIT)
        for count in range(3000):
            source.push(count)
        assert source._caller is not None
        assert len(source._caller.waiting) == 1
        assert values(kept) == list(range(2995, 3000))
        source.push(0)
        free.set()
        # It has its turn, and then asks for another.
        for count in range(1, 4):
            wait_until(lambda: not kept._waiting)
            source.push(count)
        wait_until(lambda: not kept._waiting)
        assert [each.value for each in kept._look()] == [2999, 0, 1, 2, 3]
    assert kept._asked() is None


def test_a_value_ages_by_the_clock_of_a_poller_that_starts_meanwhile() -> None:
    """It is computed as the poller starts, and is then to go by its clock."""
    source: Source[int] = Source()
    clock = ManualClock()
    poller = Poller(source, clock=clock)
    calls: list[int] = []

    def slow(count: int) -> int:
        calls.append(count)
        if len(calls) == 1:
            poller.__enter__()
        return count

    with Collector(derive(slow, source), max_age=10.0) as history:
        source.push(1)
        assert values(history) == [1]
        try:
            clock.advance(9.0)
            assert values(history) == [1]
            clock.advance(2.0)
            assert values(history) == []
        finally:
            poller.__exit__(None, None, None)


@pytest.mark.parametrize("call", ["readings", "drain"])
def test_the_programs_code_runs_with_no_lock_held(call: str) -> None:
    """A function and a comparison may wait for a thread that uses the source."""
    source: Source[Any] = Source()
    with ThreadPoolExecutor(1) as pool:

        def elsewhere() -> None:
            pool.submit(lambda: (source.push(0), source.latest())).result(LIMIT)

        class Slow:
            def __ne__(self, other: object) -> bool:
                elsewhere()
                return True

        def compute(value: Any) -> Any:
            if value == 1:
                elsewhere()
            return value

        part = derive(compute, source)
        with Collector(part, max_len=9) as history:
            source.push(1)
            assert getattr(history, call)()[0].value == 1
        with Collector(source, max_len=9, changed=True) as history:
            source.push(Slow())
            source.push(Slow())
            assert len(getattr(history, call)()) >= 2


def test_two_that_look_at_once_agree() -> None:
    """Both compute what waits, and one of them puts it in the window."""
    source: Source[int] = Source()
    both = threading.Barrier(2)
    calls: list[int] = []

    def meet(count: int) -> int:
        calls.append(count)
        if len(calls) <= 2:
            both.wait(LIMIT)
        return count

    part = derive(meet, source)
    with Collector(part, max_len=9) as history, ThreadPoolExecutor(2) as pool:
        source.push(1)
        looks = [pool.submit(history.readings) for _ in range(2)]
        windows = [look.result(LIMIT) for look in looks]
        assert [[each.value for each in window] for window in windows] == [[1], [1]]
        assert calls == [1, 1]
        source.push(2)
        assert values(history) == [1, 2]


def test_a_look_does_only_what_waited_as_it_began() -> None:
    """Or one that others overtake could go on for as long as values come."""
    source: Source[int] = Source()
    calls: list[int] = []
    with ThreadPoolExecutor(1) as pool:

        def overtaken(count: int) -> int:
            calls.append(count)
            if calls == [1]:
                pool.submit(history.readings).result(LIMIT)
                source.push(2)
            return count

        history = Collector(derive(overtaken, source), max_len=9)
        source.push(1)
        assert values(history) == [1]
        assert calls == [1, 1]
        assert values(history) == [1, 2]


def test_it_goes_by_the_clock_of_each_input() -> None:
    clocks = [ManualClock(), ManualClock()]
    a, b = Source[int](), Source[int]()
    total = derive(lambda a, b: a + b, a, b)
    with Poller(a, clock=clocks[0]), Poller(b, clock=clocks[1]):
        clocks[1].advance(100.0)
        with Collector(total, max_age=10.0) as history:
            a.push(1)
            b.push(1)
            assert values(history) == [2]
            clocks[1].advance(5.0)
            b.push(2)
            clocks[0].advance(8.0)
            assert [reading.age for reading in history.readings()] == [0.0, 0.0]
            clocks[0].advance(3.0)
            # Both are computed from a value that is 11 s old by its own clock.
            assert values(history) == []
            assert total.latest().age == 11.0


def test_a_function_that_ends_the_program_does_not_end_the_poller(
    clock: ManualClock, caplog: pytest.LogCaptureFixture
) -> None:
    source: Source[int] = Source(name="state")

    def leave(count: int) -> int:
        if count == 1:
            raise SystemExit
        return count

    part = derive(leave, source, name="part")
    history = Collector(part, max_len=5)
    with Poller(source, clock=clock):
        source.push(1)
        clock.advance(0)
        assert [each.getMessage() for each in caplog.records] == [
            "a value of source 'part' is lost"
        ]
        source.push(2)
        clock.advance(0)
        assert values(history) == [2]
    # Whichever thread looks is told that the function asks for its end.
    source.push(1)
    with pytest.raises(SystemExit):
        history.readings()
    with ThreadPoolExecutor(1) as pool:
        look = pool.submit(history.readings)
        assert isinstance(look.exception(LIMIT), SystemExit)


def test_ctrl_c_on_an_event_loop_ends_the_program() -> None:
    def interrupted(count: int) -> int:
        if asyncio._get_running_loop() is not None:
            raise KeyboardInterrupt
        return count

    source: Source[int] = Source()
    history = Collector(derive(interrupted, source), max_len=5)

    async def main() -> None:
        async with Poller(source):
            source.push(1)
            await asyncio.sleep(LIMIT)

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(main())
    # What was interrupted is still to be had.
    assert values(history) == [1]


def test_a_callback_and_a_fetch_can_look_at_it(clock: ManualClock) -> None:
    def fetch() -> int:
        return len(history.readings()) + 1

    source = Source(fetch, interval=1.0)
    part = derive(lambda count: count, source)
    history = Collector(part, max_len=10)
    seen: list[int] = []
    with Poller(source, clock=clock):
        source.subscribe(lambda _: seen.append(len(history.readings())))
        clock.advance(3.0)
    assert values(history) == [1, 2, 3, 4]
    assert seen == [1, 2, 3, 4]


def test_what_makes_no_sense_is_refused() -> None:
    source: Source[int] = Source(name="door")
    source.push(1)
    with pytest.raises(TypeError, match=r"needs max_len, max_age or both.*max_len="):
        Collector(source)
    with pytest.raises(TypeError, match="takes a Source, but was given Reading"):
        Collector(source.latest(), max_len=1)  # type: ignore[arg-type]
    for wrong in (0, -1):
        with pytest.raises(ValueError, match="max_len must be 1 or more"):
            Collector(source, max_len=wrong)
    with pytest.raises(ValueError, match="max_len must be at most 9"):
        Collector(source, max_len=10**20)
    with pytest.raises(TypeError, match=r"max_len must be a whole.*10\.0.*max_age"):
        Collector(source, max_len=10.0)  # type: ignore[arg-type]
    for age in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="max_age must be more than 0"):
            Collector(source, max_age=age)
    with pytest.raises(TypeError, match=r"Pass its total_seconds\(\)"):
        Collector(source, max_age=timedelta(1))  # type: ignore[arg-type]
    # None of them is left listening.
    assert not source._ears
    with Collector(source, max_len=1) as history:
        for copied in (pickle.dumps, copy.copy, copy.deepcopy):
            with pytest.raises(TypeError, match=r"Send .*history\.readings\(\)"):
                copied(history)


Step = tuple[str, int]


@given(
    steps=st.lists(
        st.one_of(
            st.tuples(st.just("advance"), st.integers(0, 4)),
            st.tuples(st.just("fails"), st.integers(0, 1)),
            st.tuples(st.just("push a"), st.integers(0, 3)),
            st.tuples(st.just("push b"), st.integers(0, 3)),
            st.tuples(st.just("push b aged"), st.integers(0, 12)),
            st.tuples(st.just("look"), st.just(0)),
            st.tuples(st.just("drain"), st.just(0)),
        ),
        max_size=40,
    ),
    max_len=st.none() | st.integers(1, 5),
    max_age=st.none() | st.integers(1, 9),
    changed=st.booleans(),
    polled=st.booleans(),
)
@settings(deadline=None, max_examples=400)
def test_a_window_is_what_its_limits_say(
    steps: list[Step],
    max_len: int | None,
    max_age: int | None,
    changed: bool,
    polled: bool,
) -> None:
    """Compare three windows with lists of all that came."""
    if max_len is None and max_age is None:
        max_len = 3
    clock = ManualClock()
    fails = False

    def fetch() -> int:
        if fails:
            raise ConnectionError("no route")
        return int(time_of(clock)) // 6

    a = Source(fetch, interval=3.0)
    b: Source[int] = Source(expires_after=11.0)
    part = derive(lambda a, b: a // b, a, b)
    sources: list[Source[int]] = [a, b, part]
    came: list[list[tuple[float, int]]] = [[], [], []]
    last: list[int | None] = [None, None, None]
    histories = [
        Collector(each, max_len=max_len, max_age=max_age, changed=changed)
        for each in sources
    ]

    def note(seen: list[int]) -> None:
        for i, source in enumerate(sources):
            number = source._holds().number
            if number == seen[i]:
                continue
            seen[i] = number
            reading = source.latest()
            if reading.status == "empty":
                continue
            if changed and reading.value == last[i]:
                continue
            last[i] = reading.value
            came[i].append((time_of(clock) - reading.age, reading.value))
            if max_len is not None:
                del came[i][:-max_len]

    def check(step: str) -> None:
        for i, history in enumerate(histories):
            now = time_of(clock)
            want = [
                value
                for obtained, value in came[i]
                if max_age is None or now - obtained <= max_age + 1e-6
            ]
            got = history.drain() if step == "drain" else history.readings()
            assert [reading.value for reading in got] == want
            if step == "drain":
                came[i].clear()

    with Poller(a, b, clock=clock):
        # How many values each had had when that was last noted. The first poll is
        # due at once, and not by the end of the first step.
        seen = [0, 0, 0]
        clock.advance(0)
        note(seen)
        for step, by in steps:
            if step == "advance":
                for _ in range(by):
                    clock.advance(1.0)
                    note(seen)
            elif step == "fails":
                fails = bool(by)
            elif step == "push a":
                a.push(by)
            elif step == "push b":
                b.push(by)
            elif step == "push b aged":
                b.push(1, age=float(by))
            else:
                check(step)
            note(seen)
            if polled:
                # The poller has its turn, or else a look does the work.
                clock.advance(0)
                note(seen)
        check("look")
