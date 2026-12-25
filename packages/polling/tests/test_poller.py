"""The public Poller, Source and ManualClock, on threads and on asyncio."""

import asyncio
import copy
import functools
import gc
import itertools
import math
import pickle
import signal
import subprocess
import sys
import threading
import time
import traceback
import weakref
from _thread import interrupt_main
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import EmptyReadingError, ManualClock, Poller, Reading, Source

# Long enough for any machine. A test that passes never waits for it.
LIMIT = 60.0
HOUR = 3600.0


def wait_until(ready: Callable[[], bool]) -> None:
    end = time.monotonic() + LIMIT
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.001)


def time_of(clock: ManualClock) -> float:
    """What the clock says, which only a poller needs to ask."""
    return clock._hand.now() / 1e9


class Upstream:
    """A blocking fetch that notes when it is called, by the manual clock."""

    def __init__(self, clock: ManualClock, takes: float = 0.0) -> None:
        self.clock, self.takes = clock, takes
        self.calls: list[float] = []
        self.fails: BaseException | None = None

    def begin(self) -> int:
        self.calls.append(time_of(self.clock))
        return len(self.calls)

    def end(self, count: int) -> int:
        if self.fails is not None:
            raise self.fails
        return count

    def __call__(self) -> Any:
        count = self.begin()
        self.clock.sleep(self.takes)
        return self.end(count)


class AsyncUpstream(Upstream):
    """The same as an async fetch."""

    async def __call__(self) -> int:
        count = self.begin()
        await self.clock.sleep_async(self.takes)
        return self.end(count)


class World:
    """A program, on threads or on asyncio, and the fetches that it polls."""

    def __init__(self, program: str, fetches: str) -> None:
        self.on_loop, self.is_async = program == "asyncio", fetches == "async def"
        self.clock = ManualClock()

    def run(self, test: Coroutine[Any, Any, None]) -> None:
        if self.on_loop:
            return asyncio.run(test)
        # With no event loop. It ends at once, since it awaits only itself.
        with pytest.raises(StopIteration):
            test.send(None)

    async def advance(self, seconds: float, clock: ManualClock | None = None) -> None:
        clock = clock or self.clock
        if self.on_loop:
            await clock.advance_async(seconds)
        else:
            clock.advance(seconds)

    @asynccontextmanager
    async def polling(
        self, *sources: Source[Any], clock: ManualClock | None = None
    ) -> AsyncIterator[Poller]:
        poller = Poller(*sources, clock=clock or self.clock)
        if self.on_loop:
            async with poller as entered:
                yield entered
        else:
            with poller as entered:
                yield entered

    def upstream(self, takes: float = 0.0) -> Upstream:
        return (AsyncUpstream if self.is_async else Upstream)(self.clock, takes)

    def fetch(self, body: Callable[[], Any]) -> Callable[[], Any]:
        async def fetch() -> Any:
            return body()

        return fetch if self.is_async else body


def four_ways(test: Callable[[World], Coroutine[Any, Any, None]]) -> Any:
    """Run a test on threads and on asyncio, with each kind of fetch."""

    @pytest.mark.parametrize("fetches", ["def", "async def"])
    @pytest.mark.parametrize("program", ["threads", "asyncio"])
    def run(program: str, fetches: str) -> None:
        world = World(program, fetches)
        world.run(test(world))

    return run


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@four_ways
async def test_a_source_is_polled_at_once_and_then_at_a_fixed_rate(
    world: World,
) -> None:
    upstream = world.upstream(takes=3.0)
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        assert upstream.calls == []  # nothing happens until the clock moves
        await world.advance(0)
        assert upstream.calls == [0.0]
        assert source.latest().status == "empty"  # it is still asleep
        await world.advance(35.0)
        assert upstream.calls == [0.0, 10.0, 20.0, 30.0]
        reading = source.latest()
    assert (reading.value, reading.age, reading.error) == (4, 2.0, None)


@four_ways
async def test_ten_steps_of_a_tenth_make_one_second(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=1.0)
    async with world.polling(source):
        for _ in range(10):
            await world.advance(0.1)
        assert upstream.calls == [0.0, 1.0]
        assert source.latest().age == 0.0
        await world.advance(0.3)
        assert source.latest().age == 0.3


@four_ways
async def test_sources_are_polled_in_order_of_time_and_then_of_place(
    world: World,
) -> None:
    ran: list[tuple[str, float]] = []

    def make(name: str, interval: float) -> Source[None]:
        fetch = world.fetch(lambda: ran.append((name, time_of(world.clock))))
        return Source(fetch, interval=interval)

    b, a, c = make("b", 2.0), make("a", 3.0), make("c", 2.0)
    async with world.polling(b, a, c, b):
        await world.advance(4.0)
    assert ran == [
        *[("b", 0.0), ("a", 0.0), ("c", 0.0)],
        *[("b", 2.0), ("c", 2.0), ("a", 3.0), ("b", 4.0), ("c", 4.0)],
    ]


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_one_poller_mixes_both_kinds_of_fetch_in_order(program: str) -> None:
    ran: list[tuple[str, float]] = []
    kinds = {name: World(program, name) for name in ("def", "async def")}
    world = kinds["def"]

    def make(kind: str, name: str, interval: float) -> Source[None]:
        body = functools.partial(run, name)
        return Source(kinds[kind].fetch(body), interval=interval)

    def run(name: str) -> None:
        ran.append((name, time_of(world.clock)))

    async def main() -> None:
        async with world.polling(
            make("async def", "a", 2.0),
            make("def", "b", 2.0),
            make("async def", "c", 3.0),
            make("def", "d", 1.0),
        ):
            await world.advance(3.0)

    world.run(main())
    assert ran == [
        *[("a", 0.0), ("b", 0.0), ("c", 0.0), ("d", 0.0), ("d", 1.0)],
        *[("a", 2.0), ("b", 2.0), ("d", 2.0), ("c", 3.0), ("d", 3.0)],
    ]


def test_a_day_of_polls_runs_the_same_way_each_time() -> None:
    async def day(world: World, seen: list[tuple[int, float, bool]]) -> None:
        fast = Source(world.upstream(takes=7.0), interval=600.0)
        slow = Source(world.upstream(takes=400.0), interval=900.0, timeout=300.0)

        def look() -> None:
            for reading in (fast.latest(), slow.latest()):
                age = reading.age if reading.status != "empty" else -1.0
                timed_out = isinstance(reading.error, TimeoutError)
                seen.append((reading.value_or(0), age, timed_out))

        watcher = Source(world.fetch(look), interval=450.0)
        async with world.polling(fast, slow, watcher):
            await world.advance(86400.0)

    days = []
    for program in ("threads", "asyncio", "threads"):
        for fetches in ("def", "async def"):
            days.append([])
            world = World(program, fetches)
            world.run(day(world, days[-1]))
    assert len(days[0]) == 2 * 193
    assert days[0][-2:] == [(144, 593.0, False), (0, -1.0, True)]
    assert all(each == days[0] for each in days)


def expected(
    interval: int, takes: int, timeout: int, is_async: bool, end: int
) -> tuple[list[int], tuple[int, int] | None, bool]:
    """Work out one source's polls by ``end``, its last value and its error."""
    calls, value, failed, now = [], None, False, 0
    while now <= end:
        calls.append(now)
        late = takes > timeout
        done = now + (timeout if late else takes)
        if done <= end:
            failed = late
            if not late:
                value = (len(calls), end - done)
        # A blocking fetch runs on after its timeout, and an async one does not.
        over = done if is_async else now + takes
        polls = max(1, -((now - over) // interval))
        now += polls * interval
    return calls, value, failed


@given(
    sources=st.lists(
        st.tuples(st.integers(1, 9), st.integers(0, 20), st.integers(1, 12)),
        min_size=1,
        max_size=4,
    ),
    steps=st.lists(st.integers(0, 25), max_size=6),
    program=st.sampled_from(["threads", "asyncio"]),
    kinds=st.lists(st.sampled_from(["def", "async def"]), min_size=4, max_size=4),
)
@settings(deadline=None, max_examples=60)
def test_polls_match_a_model(
    sources: list[tuple[int, int, int]],
    steps: list[int],
    program: str,
    kinds: list[str],
) -> None:
    world = World(program, "def")
    upstreams, polled = [], []
    for (interval, takes, timeout), kind in zip(sources, kinds, strict=False):
        make = AsyncUpstream if kind == "async def" else Upstream
        upstreams.append(make(world.clock, takes / 10))
        polled.append(
            Source(upstreams[-1], interval=interval / 10, timeout=timeout / 10)
        )

    async def main() -> None:
        async with world.polling(*polled):
            now = 0
            for step in [0, *steps]:
                now += step
                await world.advance(step / 10)
                for (interval, takes, timeout), kind, upstream, source in zip(
                    sources, kinds, upstreams, polled, strict=False
                ):
                    calls, value, failed = expected(
                        interval, takes, timeout, kind == "async def", now
                    )
                    reading = source.latest()
                    assert [round(call * 10, 6) for call in upstream.calls] == calls
                    assert isinstance(reading.error, TimeoutError) == failed
                    if value is None:
                        assert reading.status == "empty"
                    else:
                        assert (reading.value, round(reading.age * 10, 6)) == value

    world.run(main())


@four_ways
async def test_a_reading_goes_stale_at_fresh_for(world: World) -> None:
    fetch = world.fetch(lambda: 1)
    usual = Source(fetch, interval=10.0)
    soon = Source(fetch, interval=10.0, fresh_for=5.0)
    never = Source(fetch, interval=10.0, fresh_for=math.inf)
    async with world.polling(usual, soon, never):
        await world.advance(0)
    await world.advance(4.9)
    assert soon.latest().status == "fresh"
    await world.advance(0.1)
    assert (soon.latest().status, soon.latest().age) == ("stale", 5.0)
    await world.advance(14.9)
    assert usual.latest().status == "fresh"
    await world.advance(0.1)
    assert usual.latest().status == "stale"
    await world.advance(1e6)
    assert never.latest().status == "fresh"


@four_ways
async def test_a_time_is_when_the_value_arrived(world: World) -> None:
    source = Source(world.upstream(takes=2.0), interval=10.0)
    before = datetime.now(UTC)
    async with world.polling(source):
        await world.advance(5.0)
    reading = source.latest()
    assert reading.age == 3.0
    # The clock began at the real time, a moment before the poller did.
    assert abs(reading.at - before - timedelta(seconds=2)) < timedelta(seconds=LIMIT)


@four_ways
async def test_a_failed_fetch_keeps_the_last_value(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(0)
        upstream.fails = ConnectionError("no route")
        await world.advance(25.0)
        reading = source.latest()
        assert (reading.value, reading.age, reading.status) == (1, 25.0, "stale")
        assert reading.error is upstream.fails
        upstream.fails = None
        await world.advance(5.0)
        assert source.latest() == Reading(4, at=source.latest().at)


@four_ways
async def test_no_error_of_a_fetch_ends_its_poller(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        for count, error in enumerate((SystemExit(3), asyncio.CancelledError()), 1):
            upstream.fails = error
            await world.advance(10.0)
            assert source.latest().error is error
            assert len(upstream.calls) == count + 1


def test_ctrl_c_in_an_async_fetch_ends_the_program(clock: ManualClock) -> None:
    async def fetch() -> None:
        raise KeyboardInterrupt

    source = Source(fetch, interval=10.0)

    async def main() -> None:
        async with Poller(source, clock=clock):
            await clock.advance_async(0)

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(main())
    # On a thread it is an error like any other, since no Ctrl-C lands there.
    with Poller(source, clock=clock):
        clock.advance(0)
        assert isinstance(source.latest().error, KeyboardInterrupt)


@four_ways
async def test_an_error_starts_at_the_fetch_and_keeps_no_poller(world: World) -> None:
    upstream = world.upstream()
    upstream.fails = ValueError("bad frame")
    source = Source(upstream, interval=1.0)
    async with world.polling(source) as poller:
        await world.advance(0)
    error = source.latest().error
    assert error is upstream.fails
    frames = [frame.name for frame in traceback.extract_tb(error.__traceback__)]
    assert frames == ["__call__", "end"]
    gone = weakref.ref(poller)
    del poller
    gc.collect()
    assert gone() is None


@four_ways
async def test_a_fetch_that_takes_too_long_fails_on_time(world: World) -> None:
    upstream = world.upstream(takes=5.0)
    source = Source(upstream, name="lidar", interval=10.0, timeout=2.0)
    async with world.polling(source):
        await world.advance(1.9)
        assert source.latest().error is None
        await world.advance(0.1)
        error = source.latest().error
        assert isinstance(error, TimeoutError)
        assert str(error) == (
            "the fetch of source 'lidar' took longer than its timeout of 2.0 s"
        )
        await world.advance(7.9)  # its late result arrives at 5 s, and is ignored
        assert source.latest() == Reading(error=error)
        upstream.takes = 2.0  # exactly the timeout is in time
        await world.advance(2.1)
        assert source.latest().value == 2


def test_a_source_starts_no_fetch_beside_one_that_hangs(clock: ManualClock) -> None:
    upstream = Upstream(clock, takes=35.0)
    source = Source(upstream, interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(34.0)
        assert upstream.calls == [0.0]
        assert isinstance(source.latest().error, TimeoutError)
        clock.advance(6.0)
        assert upstream.calls == [0.0, 40.0]


def test_a_fetch_that_hangs_holds_one_thread_and_no_other_source() -> None:
    release, polled = threading.Event(), threading.Semaphore(0)
    stuck = Source(lambda: release.wait(LIMIT), interval=0.001, timeout=0.002)
    others = [Source(polled.release, interval=0.001) for _ in range(3)]
    before = threading.active_count()
    try:
        with Poller(stuck, *others):
            for _ in range(200):
                assert polled.acquire(timeout=LIMIT)
            # One for each source, and one to watch the clock.
            assert threading.active_count() - before <= 5
            wait_until(lambda: stuck.latest().error is not None)
            assert isinstance(stuck.latest().error, TimeoutError)
    finally:
        release.set()


def test_an_async_fetch_that_hangs_is_cancelled_and_polled_again(
    clock: ManualClock,
) -> None:
    calls, cancelled = [], []

    async def fetch() -> None:
        calls.append(time_of(clock))
        try:
            await clock.sleep_async(35.0)
        except asyncio.CancelledError:
            cancelled.append(time_of(clock))
            await clock.sleep_async(cleanup)
            raise

    source = Source(fetch, interval=10.0)
    cleanup = 0.0
    with Poller(source, clock=clock):
        clock.advance(34.0)
        assert calls == [0.0, 10.0, 20.0, 30.0]
        assert cancelled == [10.0, 20.0, 30.0]
        assert isinstance(source.latest().error, TimeoutError)
        cleanup = 3.0  # it ends too long after a poll fell due, which is skipped
        clock.advance(30.0)
        assert (calls[4:], cancelled[3:]) == ([50.0], [40.0, 60.0])
        cleanup = 0.5  # and this is only a little late
        clock.advance(26.0)
        assert (calls[5:], cancelled[5:]) == ([70.0, 80.5], [80.0])


def test_an_async_fetch_that_hangs_in_real_time_is_polled_at_its_rate() -> None:
    calls = 0

    async def fetch() -> None:
        nonlocal calls
        calls += 1
        await asyncio.sleep(HOUR)

    began = time.monotonic()
    with Poller(Source(fetch, interval=0.05)):
        wait_until(lambda: calls == 6)
    took = time.monotonic() - began
    assert took >= 0.25


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_a_fetch_made_of_tasks_is_timed_as_one(program: str) -> None:
    world = World(program, "async def")
    clock = world.clock
    log: list[tuple[str, float]] = []

    async def part(name: str, takes: float) -> None:
        try:
            await clock.sleep_async(takes)
            await clock.sleep_async(takes)
            log.append((name, time_of(clock)))
        finally:
            log.append((f"{name} ends", time_of(clock)))

    async def relay(before: asyncio.Event | None, after: asyncio.Event) -> None:
        if before is not None:
            await before.wait()
        else:
            await clock.sleep_async(1.0)
        after.set()

    async def relayed() -> None:
        turns = [asyncio.Event() for _ in range(5)]
        async with asyncio.TaskGroup() as group:
            group.create_task(clock.sleep_async(50.0))
            for before, after in itertools.pairwise([None, *turns]):
                group.create_task(relay(before, after))
            await turns[-1].wait()
            log.append(("relayed", time_of(clock)))

    async def grouped() -> None:
        async with asyncio.TaskGroup() as group:
            for name, takes in (("a", 1.0), ("b", 2.0), ("c", 4.0)):
                group.create_task(part(name, takes))

    async def gathered() -> None:
        await asyncio.wait_for(asyncio.gather(part("d", 1.0), part("e", 0.5)), LIMIT)
        log.append(("both", time_of(clock)))

    def look() -> None:
        log.append(("look", time_of(clock)))

    async def main() -> None:
        async with world.polling(
            Source(grouped, interval=100.0, timeout=5.0),
            Source(gathered, interval=100.0),
            Source(relayed, interval=100.0),
            Source(int, interval=0.25),
            Source(look, interval=2.5),
        ):
            await world.advance(6.0)

    world.run(main())
    assert log == [
        *[("look", 0.0), ("relayed", 1.0), ("e", 1.0), ("e ends", 1.0)],
        *[("a", 2.0), ("a ends", 2.0), ("d", 2.0), ("d ends", 2.0), ("both", 2.0)],
        *[("look", 2.5), ("b", 4.0), ("b ends", 4.0)],
        *[("c ends", 5.0), ("look", 5.0)],
    ]


def test_a_fetch_may_leave_a_sleeping_task_behind(clock: ManualClock) -> None:
    woken = []
    tasks = set()

    async def later() -> None:
        await clock.sleep_async(3.0)
        woken.append(time_of(clock))
        await clock.sleep_async(100.0)

    async def fetch() -> int:
        tasks.add(asyncio.create_task(later()))
        await clock.sleep_async(1.0)
        return 1

    source = Source(fetch, interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(9.0)
        assert woken == [3.0]
        assert source.latest().age == 8.0
    clock.advance(200.0)  # what is left behind holds up nothing


def test_a_task_left_behind_ends_after_the_poller(clock: ManualClock) -> None:
    tasks = []

    async def tick() -> None:
        while True:
            await clock.sleep_async(1.0)

    async def fetch() -> None:
        tasks.append(asyncio.create_task(tick()))
        await clock.sleep_async(5.0)

    async def main() -> None:
        async with Poller(Source(fetch, interval=10.0), clock=clock):
            await clock.advance_async(2.0)
        assert not tasks[0].done()
        await clock.advance_async(2.0)
        with pytest.raises(RuntimeError, match="the poller of the fetch has stopped"):
            await tasks[0]

    asyncio.run(main())


@pytest.mark.parametrize("asleep", [False, True])
def test_a_closed_event_loop_does_not_hold_up_the_clock(
    asleep: bool, clock: ManualClock
) -> None:
    # Not asyncio.run, which ends what is still open on its loop.
    loop = asyncio.new_event_loop()
    loop.set_exception_handler(lambda *_: None)  # it would tell of a lost task
    source = Source(AsyncUpstream(clock, takes=0.5), interval=10.0)
    poller = Poller(source, clock=clock)
    loop.run_until_complete(poller.__aenter__())
    if asleep:
        loop.run_until_complete(clock.advance_async(0.2))
    loop.close()
    with pytest.raises(RuntimeError, match="Event loop is closed"):
        clock.advance(1.0)
    other = Source(Upstream(clock), interval=10.0)
    with Poller(other, clock=clock):
        clock.advance(1.0)
        assert other.latest().value == 1


def test_ctrl_c_while_the_block_ends_frees_the_sources(clock: ManualClock) -> None:
    begun = threading.Event()

    async def fetch() -> None:
        begun.set()
        try:
            await asyncio.sleep(HOUR)
        finally:
            interrupt_main()  # as Ctrl-C does, while the main thread waits

    source = Source(fetch, interval=HOUR)
    poller = Poller(source)
    # A shell starts a program in the background with Ctrl-C ignored.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt), poller:
            assert begun.wait(LIMIT)
    finally:
        signal.signal(signal.SIGINT, before)
    assert repr(poller) == "<Poller of 1 source, stopped>"
    with Poller(source, clock=clock):
        assert source.latest().status == "empty"


def _polling() -> list[str]:
    names = [thread.name for thread in threading.enumerate()]
    return [name for name in names if name.startswith("aloy-polling")]


def test_leaving_the_block_does_not_wait_for_a_fetch() -> None:
    begun, release, ended = threading.Event(), threading.Event(), threading.Event()

    def fetch() -> str:
        begun.set()
        release.wait(LIMIT)
        ended.set()
        return "late"

    source = Source(fetch, interval=HOUR)
    with Poller(source):
        assert begun.wait(LIMIT)
    # The block has ended, and the fetch has not.
    assert not ended.is_set()
    release.set()
    assert ended.wait(LIMIT)
    wait_until(lambda: not _polling())
    assert source.latest().status == "empty"


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_leaving_the_block_waits_for_an_async_fetch_to_be_cancelled(
    program: str,
) -> None:
    log, begun = [], threading.Event()

    async def fetch() -> None:
        begun.set()
        try:
            await asyncio.sleep(HOUR)
        finally:
            await asyncio.sleep(0.001)
            log.append("closed")

    async def main() -> None:
        async with Poller(source):
            while not begun.is_set():
                await asyncio.sleep(0.001)

    source = Source(fetch, interval=HOUR)
    if program == "asyncio":
        asyncio.run(main())
    else:
        with Poller(source):
            assert begun.wait(LIMIT)
        assert not _polling()
    assert log == ["closed"]
    assert source.latest().error is None


def test_leaving_the_block_does_not_wait_for_a_call_in_a_thread() -> None:
    begun, release = threading.Event(), threading.Event()

    def call() -> None:
        begun.set()
        release.wait(LIMIT)

    async def fetch() -> None:
        await asyncio.to_thread(call)

    source = Source(fetch, interval=HOUR)
    try:
        with Poller(source):
            assert begun.wait(LIMIT)
        assert not release.is_set()
        assert not _polling()
    finally:
        release.set()


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_an_async_fetch_asleep_on_the_clock_ends_with_the_poller(program: str) -> None:
    world = World(program, "async def")
    log = []

    async def fetch() -> None:
        try:
            await world.clock.sleep_async(5.0)
        finally:
            await world.clock.sleep_async(5.0)  # the clock no longer matters
            log.append("closed")

    async def main() -> None:
        async with world.polling(Source(fetch, interval=10.0)):
            await world.advance(1.0)
        assert log == ["closed"]
        await world.advance(10.0)

    world.run(main())


def test_a_fetch_asleep_on_the_clock_ends_with_the_poller(clock: ManualClock) -> None:
    errors, ended = [], threading.Event()

    def fetch() -> None:
        try:
            clock.sleep(5.0)
        except RuntimeError as error:
            errors.append(str(error))
            ended.set()

    with Poller(Source(fetch, interval=10.0), clock=clock):
        clock.advance(1.0)
    assert ended.wait(LIMIT)
    assert errors == ["the poller stopped while this fetch was asleep"]
    clock.advance(10.0)  # and the clock does not wait for it


@four_ways
async def test_a_source_is_polled_in_real_time(world: World) -> None:
    calls = 0

    def fetch() -> str:
        nonlocal calls
        calls += 1
        return "polled"

    source = Source(world.fetch(fetch), interval=0.002)
    poller = Poller(source)
    if world.on_loop:
        async with poller:
            while calls < 20:
                await asyncio.sleep(0.001)
    else:
        with poller:
            wait_until(lambda: calls >= 20)
    reading = source.latest()
    assert reading.value == "polled"
    assert 0 <= reading.age < LIMIT
    assert abs(datetime.now(UTC) - reading.at) < timedelta(seconds=LIMIT)


class NoReaders(asyncio.SelectorEventLoop):
    """An event loop that cannot watch a socket, as Windows' default cannot."""

    def add_reader(self, *_: Any) -> None:
        raise NotImplementedError


@pytest.mark.parametrize("loop", [None, NoReaders])
def test_one_poller_mixes_both_kinds_of_fetch_in_real_time(
    loop: Callable[[], asyncio.AbstractEventLoop] | None,
) -> None:
    calls = {"async def": 0, "def": 0}
    release = threading.Event()

    async def fetch_async() -> str:
        calls["async def"] += 1
        await asyncio.sleep(0)
        return "async def"

    def fetch() -> str:
        calls["def"] += 1
        return "def"

    sources = [Source(each, interval=0.002) for each in (fetch_async, fetch)]
    stuck = Source(lambda: release.wait(LIMIT), interval=0.002)

    async def main() -> None:
        async with Poller(*sources, stuck):
            while min(calls.values()) < 20:
                await asyncio.sleep(0.001)

    try:
        asyncio.run(main(), loop_factory=loop)
        assert [source.latest().value for source in sources] == ["async def", "def"]
    finally:
        release.set()


@four_ways
async def test_a_value_keeps_its_age_when_the_clock_changes(world: World) -> None:
    await world.advance(1e6)
    source = Source(world.fetch(lambda: 1), interval=HOUR)
    async with world.polling(source):
        await world.advance(100.0)
    other = ManualClock()
    async with world.polling(source, clock=other):
        assert source.latest().age == 100.0
        await world.advance(0, other)
        assert source.latest().age == 0.0


@four_ways
async def test_one_poller_runs_a_source(world: World) -> None:
    fetch = world.fetch(lambda: 1)
    first, second = (Source(fetch, interval=1.0, name=name) for name in "ab")
    async with world.polling(second):
        with pytest.raises(RuntimeError, match="source 'b' is run by another poller"):
            async with world.polling(first, second):
                pass
        async with world.polling(first):  # the failure let go of it
            await world.advance(0)
    assert first.latest().value == 1


@four_ways
async def test_a_poller_is_not_started_twice(world: World) -> None:
    source = Source(world.fetch(lambda: 1), interval=1.0)
    async with world.polling(source) as poller:
        with pytest.raises(RuntimeError, match="this poller is running already"):
            if world.on_loop:
                await poller.__aenter__()
            else:
                poller.__enter__()
        await world.advance(0)
    assert source.latest().value == 1


async def _advance_on_the_loop() -> None:
    ManualClock().advance(1.0)


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (lambda: Source(3, interval=1.0), TypeError, "Pass the function and not"),
        (lambda: Source(int, interval=0), ValueError, "interval must be more than 0"),
        (lambda: Source(int, interval=math.inf), ValueError, r"at most 1e\+09"),
        (lambda: Source(int, interval=math.nan), ValueError, "but was nan"),
        (lambda: Source(int, interval=1, timeout=-1), ValueError, "timeout must be"),
        (lambda: Source(int, interval=1, fresh_for=0), ValueError, "fresh_for must"),
        (
            lambda: Source(int, interval=timedelta(seconds=10)),
            TypeError,
            r"such as 10.0, but was .*seconds=10\). Pass its total_seconds\(\)",
        ),
        (lambda: Source(int, interval=1, timeout="2"), TypeError, "but was '2'$"),
        (lambda: ManualClock().advance(None), TypeError, "a number of seconds"),
        (lambda: Poller(int), TypeError, r"Wrap a fetch function as Source\("),
        (lambda: Poller(clock=time), TypeError, "clock must be a ManualClock"),
        (lambda: ManualClock().advance(-1), ValueError, "not by -1"),
        (lambda: ManualClock().advance(math.inf), ValueError, "not by inf"),
        (lambda: ManualClock().sleep(1), RuntimeError, "for a fetch that a poller"),
        (
            lambda: asyncio.run(ManualClock().sleep_async(1)),
            RuntimeError,
            "sleep_async is for a fetch that a poller",
        ),
        (
            lambda: asyncio.run(_advance_on_the_loop()),
            RuntimeError,
            r"Use `await clock.advance_async\(...\)`",
        ),
    ],
)
def test_a_mistake_is_refused_with_what_to_do(
    make: Callable[[], object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        make()


@four_ways
async def test_an_empty_source_says_why(world: World) -> None:
    upstream = world.upstream(takes=1.0)
    upstream.fails = OSError("no")
    source = Source(upstream, interval=10.0, name="gps")

    def why() -> str:
        with pytest.raises(EmptyReadingError) as raised:
            source.latest().value  # noqa: B018
        return str(raised.value)

    assert "no poller is running source 'gps'. Run one with" in why()
    async with world.polling(source):
        await world.advance(0)
        assert "the first fetch of source 'gps' has not finished" in why()
        await world.advance(1.0)
        assert "no fetch of source 'gps' has succeeded yet" in why()


def test_a_plain_function_that_returns_an_awaitable_is_an_error(
    clock: ManualClock,
) -> None:
    async def call() -> int:
        return 1

    source = Source(lambda: call(), interval=1.0, name="stub")
    with Poller(source, clock=clock):
        clock.advance(0)
    error = source.latest().error
    assert isinstance(error, TypeError)
    assert "the fetch of source 'stub' is a plain function that returned an" in str(
        error
    )
    assert "Write it as an async def that awaits the call" in str(error)


def test_a_source_sees_through_a_partial_to_its_function() -> None:
    def read_battery(device: str) -> str:
        return device

    class Client:
        def __call__(self) -> int:
            return 1

    class AsyncClient:
        async def __call__(self, count: int) -> int:
            return count

    clock = ManualClock()
    awaited = Source(functools.partial(AsyncClient(), 3), interval=1.0)
    with Poller(awaited, clock=clock):
        clock.advance(0)
    assert (awaited.name, awaited.latest().value) == ("AsyncClient", 3)

    bound = functools.partial(functools.partial(read_battery), "a")
    assert Source(bound, interval=1.0).name == "read_battery"
    assert Source(Client(), interval=1.0).name == "Client"
    assert Source(bound, interval=1.0, name="battery").name == "battery"
    source = Source(bound, interval=2.0)
    assert repr(source) == "<Source 'read_battery', every 2.0 s, empty>"


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy, pickle.dumps])
def test_what_owns_threads_is_not_copied(duplicate: Callable[[object], object]) -> None:
    source = Source(int, interval=1.0)
    for thing in (source, Poller(source), ManualClock()):
        with pytest.raises(TypeError, match="cannot be pickled or copied"):
            duplicate(thing)


def test_a_fetch_cannot_advance_the_clock_that_runs_it(clock: ManualClock) -> None:
    source = Source(lambda: clock.advance(1.0), interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(1.0)
        assert "being advanced already" in str(source.latest().error)
        clock.advance(10.0)
        assert time_of(clock) == 11.0


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_a_clock_call_that_an_async_fetch_cannot_make_says_what_to_do(
    program: str,
) -> None:
    world = World(program, "async def")
    clock = world.clock

    async def sleep() -> None:
        clock.sleep(1.0)

    async def advance() -> None:
        clock.advance(1.0)

    async def advance_async() -> None:
        await clock.advance_async(1.0)

    sources = [Source(each, interval=1.0) for each in (sleep, advance, advance_async)]

    async def main() -> None:
        async with world.polling(*sources):
            await world.advance(0)

    world.run(main())
    errors = [str(source.latest().error) for source in sources]
    assert "Use `await clock.sleep_async(...)`" in errors[0]
    assert "Use `await clock.advance_async(...)`" in errors[1]
    assert "being advanced already" in errors[2]


def test_a_thread_advances_a_clock_for_an_event_loop(clock: ManualClock) -> None:
    source = Source(AsyncUpstream(clock, takes=1.0), interval=10.0)

    async def main() -> None:
        async with Poller(source, clock=clock):
            await asyncio.to_thread(clock.advance, 25.0)

    asyncio.run(main())
    assert (source.latest().value, source.latest().age) == (3, 4.0)


@pytest.mark.parametrize("leave", [True, False])
@pytest.mark.parametrize("fetches", ["def", "async def"])
def test_a_program_ends_beside_a_fetch_that_does_not(fetches: str, leave: bool) -> None:
    script = """if True:
        import asyncio, functools, threading, time
        from aloy.polling import Poller, Source

        begun = threading.Semaphore(0)
        def fetch(delay):
            begun.release()
            time.sleep(delay)
        if ASYNC:
            async def fetch(delay):
                begun.release()
                await asyncio.sleep(delay)
        sources = [
            Source(functools.partial(fetch, 0.001 * i), interval=0.001)
            for i in range(30)
        ]
        stuck = Source(functools.partial(fetch, 1000.0), interval=1.0)
        poller = Poller(*sources, stuck)
        poller.__enter__()
        for _ in range(60):
            begun.acquire()
        if LEAVE:
            poller.__exit__(None, None, None)
    """
    script = script.replace("LEAVE", str(leave))
    script = script.replace("ASYNC", str(fetches == "async def"))
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, timeout=LIMIT
    )
    assert (done.returncode, done.stderr) == (0, b"")


@pytest.mark.parametrize("fetches", ["def", "async def"])
def test_a_poller_that_cannot_start_a_thread_lets_go(
    fetches: str, clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def start(thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    source = Source(World("threads", fetches).fetch(lambda: 1), interval=1.0)
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", start)
        for each in (None, clock):
            poller = Poller(source, clock=each)
            with pytest.raises(RuntimeError, match="can't start"), poller:
                pass
    with Poller(source, clock=clock):
        clock.advance(0)
    assert source.latest().value == 1


def test_sources_wait_for_a_thread_when_no_more_can_start(
    clock: ManualClock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def start(thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    source = Source(Upstream(clock), interval=1.0)
    with Poller(source, clock=clock):
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", start)
            clock.advance(5.0)
        assert source.latest().value == 6
    assert [record.message for record in caplog.records] == [
        "could not start a thread, so polls may be late"
    ]


def test_threads_read_a_source_while_it_is_polled() -> None:
    source: Source[tuple[int, int]]
    count = 0

    def fetch() -> tuple[int, int]:
        nonlocal count
        count += 1
        return count, count

    source = Source(fetch, interval=0.0005, timeout=LIMIT)
    faults: list[Any] = []

    def read() -> None:
        last = 0
        for _ in range(2000):
            reading = source.latest()
            left, right = reading.value_or((last, last))
            if left != right or left < last or reading.error is not None:
                faults.append(reading)
            last = left

    with Poller(source):
        readers = [threading.Thread(target=read) for _ in range(4)]
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join(LIMIT)
        assert not any(reader.is_alive() for reader in readers)
    assert not faults
