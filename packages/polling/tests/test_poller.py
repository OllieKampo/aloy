"""The public Poller, Source and ManualClock, on threads."""

import asyncio
import copy
import functools
import gc
import math
import pickle
import subprocess
import sys
import threading
import time
import traceback
import weakref
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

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
    """A fetch function that notes when it is called, by the manual clock."""

    def __init__(self, clock: ManualClock, takes: float = 0.0) -> None:
        self.clock, self.takes = clock, takes
        self.calls: list[float] = []
        self.fails: BaseException | None = None

    def __call__(self) -> int:
        self.calls.append(time_of(self.clock))
        count = len(self.calls)
        self.clock.sleep(self.takes)
        if self.fails is not None:
            raise self.fails
        return count


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


def test_a_source_is_polled_at_once_and_then_at_a_fixed_rate(
    clock: ManualClock,
) -> None:
    upstream = Upstream(clock, takes=3.0)
    source = Source(upstream, interval=10.0)
    with Poller(source, clock=clock):
        assert upstream.calls == []  # nothing happens until the clock moves
        clock.advance(0)
        assert upstream.calls == [0.0]
        assert source.latest().status == "empty"  # it is still asleep
        clock.advance(35.0)
        assert upstream.calls == [0.0, 10.0, 20.0, 30.0]
        reading = source.latest()
    assert (reading.value, reading.age, reading.error) == (4, 2.0, None)


def test_ten_steps_of_a_tenth_make_one_second(clock: ManualClock) -> None:
    upstream = Upstream(clock)
    source = Source(upstream, interval=1.0)
    with Poller(source, clock=clock):
        for _ in range(10):
            clock.advance(0.1)
        assert upstream.calls == [0.0, 1.0]
        assert source.latest().age == 0.0
        clock.advance(0.3)
        assert source.latest().age == 0.3


def test_sources_are_polled_in_order_of_time_and_then_of_place(
    clock: ManualClock,
) -> None:
    ran: list[tuple[str, float]] = []

    def make(name: str, interval: float) -> Source[None]:
        return Source(
            lambda: ran.append((name, time_of(clock))), interval=interval, name=name
        )

    b, a, c = make("b", 2.0), make("a", 3.0), make("c", 2.0)
    with Poller(b, a, c, b, clock=clock):
        clock.advance(4.0)
    assert ran == [
        *[("b", 0.0), ("a", 0.0), ("c", 0.0)],
        *[("b", 2.0), ("c", 2.0), ("a", 3.0), ("b", 4.0), ("c", 4.0)],
    ]


def test_a_day_of_polls_runs_the_same_way_each_time() -> None:
    def day() -> list[tuple[int, float, str]]:
        clock, seen = ManualClock(), []
        fast = Source(Upstream(clock, takes=7.0), interval=600.0)
        slow = Source(Upstream(clock, takes=400.0), interval=900.0, timeout=300.0)

        def look() -> None:
            for reading in (fast.latest(), slow.latest()):
                age = reading.age if reading.status != "empty" else -1.0
                seen.append((reading.value_or(0), age, repr(reading.error)))

        watcher = Source(look, interval=450.0)
        with Poller(fast, slow, watcher, clock=clock):
            clock.advance(86400.0)
        return seen

    first = day()
    assert len(first) == 2 * 193
    assert first == day()


def test_a_reading_goes_stale_at_fresh_for(clock: ManualClock) -> None:
    usual = Source(lambda: 1, interval=10.0)
    soon = Source(lambda: 1, interval=10.0, fresh_for=5.0)
    never = Source(lambda: 1, interval=10.0, fresh_for=math.inf)
    with Poller(usual, soon, never, clock=clock):
        clock.advance(0)
    clock.advance(4.9)
    assert soon.latest().status == "fresh"
    clock.advance(0.1)
    assert (soon.latest().status, soon.latest().age) == ("stale", 5.0)
    clock.advance(14.9)
    assert usual.latest().status == "fresh"
    clock.advance(0.1)
    assert usual.latest().status == "stale"
    clock.advance(1e6)
    assert never.latest().status == "fresh"


def test_a_time_is_when_the_value_arrived(clock: ManualClock) -> None:
    source = Source(Upstream(clock, takes=2.0), interval=10.0)
    before = datetime.now(UTC)
    with Poller(source, clock=clock):
        clock.advance(5.0)
    reading = source.latest()
    assert reading.age == 3.0
    # The clock began at the real time, a moment before the poller did.
    assert abs(reading.at - before - timedelta(seconds=2)) < timedelta(seconds=LIMIT)


def test_a_failed_fetch_keeps_the_last_value(clock: ManualClock) -> None:
    upstream = Upstream(clock)
    source = Source(upstream, interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(0)
        upstream.fails = ConnectionError("no route")
        clock.advance(25.0)
        reading = source.latest()
        assert (reading.value, reading.age, reading.status) == (1, 25.0, "stale")
        assert reading.error is upstream.fails
        upstream.fails = None
        clock.advance(5.0)
        assert source.latest() == Reading(4, at=source.latest().at)


@pytest.mark.parametrize("error", [SystemExit(3), KeyboardInterrupt()])
def test_no_error_of_a_fetch_ends_its_thread(
    clock: ManualClock, error: BaseException
) -> None:
    upstream = Upstream(clock)
    upstream.fails = error
    source = Source(upstream, interval=10.0)
    with Poller(source, clock=clock):
        clock.advance(10.0)
    assert len(upstream.calls) == 2
    assert source.latest().error is error


def test_an_error_starts_at_the_fetch_and_keeps_no_poller(clock: ManualClock) -> None:
    def fetch() -> None:
        raise ValueError("bad frame")

    source = Source(fetch, interval=1.0)
    poller = Poller(source, clock=clock)
    with poller:
        clock.advance(0)
    error = source.latest().error
    assert error is not None
    assert [frame.name for frame in traceback.extract_tb(error.__traceback__)] == [
        "fetch"
    ]
    gone = weakref.ref(poller)
    del poller
    gc.collect()
    assert gone() is None


def test_a_fetch_that_takes_too_long_fails_on_time(clock: ManualClock) -> None:
    upstream = Upstream(clock, takes=5.0)
    source = Source(upstream, name="lidar", interval=10.0, timeout=2.0)
    with Poller(source, clock=clock):
        clock.advance(1.9)
        assert source.latest().error is None
        clock.advance(0.1)
        error = source.latest().error
        assert isinstance(error, TimeoutError)
        assert str(error) == (
            "the fetch of source 'lidar' took longer than its timeout of 2.0 s"
        )
        clock.advance(7.9)  # its late result arrives at 5 s, and is ignored
        assert source.latest() == Reading(error=error)
        upstream.takes = 2.0  # exactly the timeout is in time
        clock.advance(2.1)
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


def test_a_source_is_polled_in_real_time() -> None:
    polled, seen = threading.Semaphore(0), []

    def fetch() -> int:
        polled.release()
        return len(seen)

    source = Source(fetch, interval=0.002)
    with Poller(source) as poller:
        assert isinstance(poller, Poller)
        for _ in range(20):
            assert polled.acquire(timeout=LIMIT)
        reading = source.latest()
    assert reading.value == 0
    assert 0 <= reading.age < LIMIT
    assert abs(datetime.now(UTC) - reading.at) < timedelta(seconds=LIMIT)


def test_a_value_keeps_its_age_when_the_clock_changes(clock: ManualClock) -> None:
    clock.advance(1e6)
    source = Source(lambda: 1, interval=HOUR)
    with Poller(source, clock=clock):
        clock.advance(100.0)
    other = ManualClock()
    with Poller(source, clock=other):
        assert source.latest().age == 100.0
        other.advance(0)
        assert source.latest().age == 0.0


def test_one_poller_runs_a_source(clock: ManualClock) -> None:
    first, second = (Source(lambda: 1, interval=1.0, name=name) for name in "ab")
    with Poller(second, clock=clock):
        with (
            pytest.raises(RuntimeError, match=r"source 'b' is run by another poller"),
            Poller(first, second),
        ):
            pass
        with Poller(first, clock=clock):  # the failure let go of it
            clock.advance(0)
    assert first.latest().value == 1


def test_a_poller_is_not_started_twice(clock: ManualClock) -> None:
    poller = Poller(Source(lambda: 1, interval=1.0), clock=clock)
    with poller:
        with (
            pytest.raises(RuntimeError, match="this poller is running already"),
            poller,
        ):
            pass
        clock.advance(0)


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


def test_an_empty_source_says_why() -> None:
    clock = ManualClock()
    upstream = Upstream(clock, takes=1.0)
    upstream.fails = OSError("no")
    source = Source(upstream, interval=10.0, name="gps")

    def why() -> str:
        with pytest.raises(EmptyReadingError) as raised:
            source.latest().value  # noqa: B018
        return str(raised.value)

    assert "no poller is running source 'gps'. Run one with" in why()
    with Poller(source, clock=clock):
        clock.advance(0)
        assert "the first fetch of source 'gps' has not finished" in why()
        clock.advance(1.0)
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


def test_a_source_takes_its_name_from_its_function() -> None:
    def read_battery(device: str) -> str:
        return device

    class Client:
        def __call__(self) -> int:
            return 1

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


@pytest.mark.parametrize("leave", [True, False])
def test_a_program_ends_beside_a_fetch_that_does_not(leave: bool) -> None:
    script = """if True:
        import threading, time
        from aloy.polling import Poller, Source

        begun = threading.Semaphore(0)
        def fetch(delay):
            begun.release()
            time.sleep(delay)
        sources = [
            Source(lambda i=i: fetch(0.001 * i), interval=0.001) for i in range(30)
        ]
        poller = Poller(*sources, Source(lambda: fetch(1000.0), interval=1.0))
        poller.__enter__()
        for _ in range(60):
            begun.acquire()
        if LEAVE:
            poller.__exit__(None, None, None)
    """
    script = script.replace("LEAVE", str(leave))
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, timeout=LIMIT
    )
    assert (done.returncode, done.stderr) == (0, b"")


def test_a_poller_that_cannot_start_a_thread_lets_go(
    clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def start(thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    source = Source(lambda: 1, interval=1.0)
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", start)
        with pytest.raises(RuntimeError, match="can't start"), Poller(source):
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
    assert "could not start a thread, so some polls may be late" in caplog.text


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
