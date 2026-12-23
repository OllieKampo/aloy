"""The private schedule: by hand, on threads, on event loops, under stress."""

import asyncio
import copy
import gc
import math
import pickle
import random
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling._core import Schedule
from aloy.polling._loop import polls

HOUR = 3600.0
# Long enough for any machine. A test that passes never waits for it.
LIMIT = 60.0


class Model:
    """The reference: each source's next poll, moved on one interval at a time."""

    def __init__(self) -> None:
        self.interval: dict[int, int] = {}
        self.due: dict[int, int] = {}
        self.fetching: set[int] = set()

    def next_due(self) -> int | None:
        return min((self.due[s] for s in self.due.keys() - self.fetching), default=None)

    def take_due(self, now: int) -> list[tuple[int, int]]:
        waiting = self.due.keys() - self.fetching
        taken = sorted((self.due[s], s) for s in waiting if self.due[s] <= now)
        self.fetching.update(source for _, source in taken)
        return [(source, due) for due, source in taken]

    def start(self, source: int, now: int) -> bool:
        if source not in self.due or source in self.fetching:
            return False
        self.fetching.add(source)
        self.due[source] = now
        return True

    def finish(self, source: int, now: int) -> None:
        if source in self.fetching:
            self.fetching.remove(source)
            self.due[source] += self.interval[source]
            while self.due[source] < now:
                self.due[source] += self.interval[source]

    def remove(self, source: int) -> bool:
        self.fetching.discard(source)
        return self.due.pop(source, None) is not None


sources = st.integers(0, 5)
operations = st.lists(
    st.one_of(
        st.tuples(st.just("add"), st.integers(1, 9), st.integers(0, 9)),
        st.tuples(st.just("remove"), sources),
        st.tuples(st.just("start"), sources),
        st.tuples(st.just("finish"), sources),
        st.tuples(st.just("advance"), st.integers(0, 20)),
        st.tuples(st.just("take")),
    ),
    max_size=60,
)


@settings(max_examples=300, deadline=None, derandomize=True)
@given(operations)
def test_the_schedule_matches_the_model(steps: list[tuple]) -> None:
    schedule, model, now = Schedule(), Model(), 0
    for name, *values in steps:
        if name == "add":
            interval, wait = values
            source = schedule.add(interval, now + wait)
            assert source not in model.interval
            model.interval[source], model.due[source] = interval, now + wait
        elif name == "remove":
            assert schedule.remove(*values) == model.remove(*values)
        elif name == "start":
            assert schedule.start(*values, now) == model.start(*values, now)
        elif name == "finish":
            schedule.finish(*values, now)
            model.finish(*values, now)
        elif name == "advance":
            now += values[0]
        else:
            assert schedule.take_due(now) == model.take_due(now)
        assert schedule.next_due() == model.next_due()


def step(schedule: Schedule, until: float) -> Iterator[tuple[int, float]]:
    """Run every poll due by then, as a manual clock does, without waiting."""
    while (due := schedule.next_due()) is not None and due <= until:
        for source, at in schedule.take_due(due):
            yield source, at
            schedule.finish(source, due)


def test_a_manual_clock_runs_a_day_of_polls_in_order() -> None:
    schedule = Schedule()
    fast, slow = schedule.add(60.0, 0.0), schedule.add(90.0, 0.0)
    ran = list(step(schedule, 24 * HOUR))
    assert ran[:5] == [
        (fast, 0.0),
        (slow, 0.0),
        (fast, 60.0),
        (slow, 90.0),
        (fast, 120.0),
    ]
    assert Counter(source for source, _ in ran) == {fast: 1441, slow: 961}


@settings(deadline=None, derandomize=True)
@given(st.floats(0, 1e9), st.floats(1e-3, 1e6))
def test_a_poll_is_due_at_the_time_the_schedule_says(
    first: float, every: float
) -> None:
    # A float cannot hold every nanosecond of a large time.
    schedule = Schedule()
    source = schedule.add(every, first)
    for _ in range(3):
        due = schedule.next_due()
        assert due is not None
        assert schedule.take_due(due) == [(source, due)]
        schedule.finish(source, due)


@pytest.mark.parametrize("bad", [-1.0, math.inf, math.nan, 1e30])
def test_a_time_that_cannot_be_is_refused(bad: float) -> None:
    schedule = Schedule()
    source = schedule.add(1.0, 0.0)
    calls: list[tuple[str, Callable[[], object]]] = [
        ("interval", lambda: schedule.add(bad, 0.0)),
        ("first", lambda: schedule.add(1.0, bad)),
        ("now", lambda: schedule.take_due(bad)),
        ("now", lambda: schedule.start(source, bad)),
        ("now", lambda: schedule.finish(source, bad)),
    ]
    for name, call in calls:
        with pytest.raises(ValueError, match=rf"^{name} must be from \S+ to 1\.8e19 "):
            call()
    assert schedule.take_due(0.0) == [(source, 0.0)]


@pytest.mark.parametrize("interval", [0.0, 1e-12])
def test_an_interval_of_nothing_is_refused(interval: float) -> None:
    with pytest.raises(ValueError, match=r"^interval must be from 1e-9 to "):
        Schedule().add(interval, 0.0)


def run(schedule: Schedule, on_poll: Callable[[int, float], object]) -> None:
    """Fetch polls on this thread until the schedule stops."""
    poll = schedule.next_poll()
    while poll is not None:
        on_poll(*poll)
        poll = schedule.next_poll(finished=poll[0])


@contextmanager
def running(
    schedule: Schedule, on_poll: Callable[[int, float], object], threads: int
) -> Iterator[None]:
    workers = [
        threading.Thread(target=run, args=(schedule, on_poll), daemon=True)
        for _ in range(threads)
    ]
    for worker in workers:
        worker.start()
    try:
        yield
    finally:
        schedule.stop()
        for worker in workers:
            worker.join(LIMIT)
        assert not any(worker.is_alive() for worker in workers)


def test_threads_poll_each_source_at_its_rate() -> None:
    schedule, enough = Schedule(), threading.Event()
    start, ran = perf_counter(), []
    every = {schedule.add(gap, start): gap for gap in (0.002, 0.004)}

    def fetch(source: int, due: float) -> None:
        assert perf_counter() >= due
        ran.append((source, due))
        if len(ran) >= 30:
            enough.set()

    with running(schedule, fetch, threads=3):
        assert enough.wait(LIMIT)
    for source, gap in every.items():
        due = [at for ran_source, at in ran if ran_source == source]
        assert len(due) == len(set(due))
        for at in due:
            # A whole number of intervals from the start, however late it ran.
            assert (at - start) / gap == pytest.approx(
                round((at - start) / gap), abs=1e-3
            )


def test_a_waiting_thread_lets_others_run_and_wakes_for_a_sooner_poll() -> None:
    schedule, ran = Schedule(), threading.Event()
    schedule.add(HOUR, perf_counter() + HOUR)
    with running(schedule, lambda *_: ran.set(), threads=4):
        # With the interpreter held, this thread would never get this far.
        assert not ran.wait(0.02)
        schedule.add(HOUR, perf_counter())
        assert ran.wait(LIMIT)


def test_a_slow_fetch_holds_up_only_its_own_source() -> None:
    schedule, release, others = Schedule(), threading.Event(), threading.Semaphore(0)
    now = perf_counter()
    slow, _fast = schedule.add(0.001, now), schedule.add(0.001, now)
    slow_runs = []

    def fetch(source: int, _due: float) -> None:
        if source == slow:
            slow_runs.append(source)
            release.wait(LIMIT)
        else:
            others.release()

    with running(schedule, fetch, threads=2):
        for _ in range(10):
            assert others.acquire(timeout=LIMIT)
        held = len(slow_runs)
        release.set()
    assert held <= 1


@pytest.mark.parametrize("while_fetching", [True, False])
def test_a_program_exits_cleanly_beside_its_threads(while_fetching: bool) -> None:
    # Rust must have no frame on a thread that comes back as the program ends:
    # before Python 3.14 that aborts the process.
    script = """if True:
        import sys, threading, time
        from time import perf_counter
        from aloy.polling._core import Schedule

        schedule, started = Schedule(), threading.Semaphore(0)
        for _ in range(40):
            schedule.add(1000.0, perf_counter())

        def run():
            poll = None
            while poll := schedule.next_poll(poll and poll[0]):
                started.release()
                time.sleep(0.001 * poll[0] if WHILE_FETCHING else 0)

        for _ in range(40):
            threading.Thread(target=run, daemon=True).start()
        for _ in range(40):
            started.acquire()
        schedule.stop()
    """
    script = script.replace("WHILE_FETCHING", str(while_fetching))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True)
    assert (done.returncode, done.stderr) == (0, b"")


def test_a_stopped_schedule_stays_stopped() -> None:
    schedule = Schedule()
    schedule.add(HOUR, 0.0)
    schedule.stop()
    schedule.stop()
    assert schedule.next_poll() is None
    assert schedule.next_due() is None
    assert schedule.take_due(HOUR) == []


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy, pickle.dumps])
def test_a_schedule_is_not_copied(duplicate: Callable[[object], object]) -> None:
    with pytest.raises(TypeError, match="Schedule"):
        duplicate(Schedule())


def test_threads_that_change_a_running_schedule_never_overlap_a_fetch() -> None:
    schedule = Schedule()
    fetching: Counter[int] = Counter()
    guard, faults, ran = threading.Lock(), [], threading.Semaphore(0)
    shared = [schedule.add(0.0005, perf_counter()) for _ in range(20)]

    def fetch(source: int, _due: float) -> None:
        with guard:
            fetching[source] += 1
            if fetching[source] > 1:
                faults.append(source)
        time.sleep(0)
        with guard:
            fetching[source] -= 1
        ran.release()

    def change(seed: int) -> None:
        chance = random.Random(seed)
        for _ in range(300):
            mine = schedule.add(0.0005, perf_counter())
            source = chance.choice(shared)
            if schedule.start(source, perf_counter()):
                fetch(source, 0.0)
                schedule.finish(source, perf_counter())
            schedule.next_due()
            assert schedule.remove(mine)
            assert not schedule.remove(mine)

    with running(schedule, fetch, threads=8):
        changers = [threading.Thread(target=change, args=(seed,)) for seed in range(4)]
        for changer in changers:
            changer.start()
        for changer in changers:
            changer.join(LIMIT)
        assert not any(changer.is_alive() for changer in changers)
        for _ in range(200):
            assert ran.acquire(timeout=LIMIT)
    assert not faults


class NoReaders(asyncio.SelectorEventLoop):
    """Refuses ``add_reader``, as Windows' default loop does."""

    def add_reader(self, *_args: object) -> None:
        raise NotImplementedError


@pytest.mark.parametrize("make_loop", [asyncio.new_event_loop, NoReaders])
def test_an_event_loop_polls_each_source_at_its_rate(
    make_loop: Callable[[], asyncio.AbstractEventLoop],
) -> None:
    async def main() -> None:
        schedule, ran, enough = Schedule(), [], asyncio.Event()
        start, running_now, tasks = perf_counter(), set(), set()
        every = {schedule.add(gap, start): gap for gap in (0.002, 0.004)}

        async def fetch(source: int, due: float) -> None:
            assert perf_counter() >= due
            assert source not in running_now
            running_now.add(source)
            await asyncio.sleep(0)
            ran.append((source, due))
            if len(ran) >= 30:
                enough.set()
            running_now.remove(source)
            schedule.finish(source, perf_counter())

        def begin(source: int, due: float) -> None:
            task = asyncio.ensure_future(fetch(source, due))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        async with polls(schedule, begin):
            await asyncio.wait_for(enough.wait(), LIMIT)
            # One that is added later, and due at once, wakes the loop too.
            late = schedule.add(HOUR, perf_counter())
            while late not in {source for source, _ in ran}:
                await asyncio.sleep(0.001)
        await asyncio.gather(*tasks)
        for source, gap in every.items():
            due = [at for ran_source, at in ran if ran_source == source]
            assert len(due) == len(set(due))
            for at in due:
                assert (at - start) / gap == pytest.approx(
                    round((at - start) / gap), abs=1e-3
                )

    with asyncio.Runner(debug=True, loop_factory=make_loop) as runner:
        runner.run(asyncio.wait_for(main(), LIMIT))


class Counted:
    """A schedule that counts how often the event loop asks it for polls."""

    def __init__(self) -> None:
        self.schedule, self.asked = Schedule(), 0

    def take_due(self, now: float) -> list[tuple[int, float]]:
        self.asked += 1
        # A loop that spins may never let the test go on to its own checks.
        assert self.asked < 1000
        return self.schedule.take_due(now)

    def __getattr__(self, name: str) -> object:
        return getattr(self.schedule, name)


@pytest.mark.parametrize("make_loop", [asyncio.new_event_loop, NoReaders])
def test_an_event_loop_rests_between_polls_and_after_a_stop(
    make_loop: Callable[[], asyncio.AbstractEventLoop],
) -> None:
    async def main() -> None:
        counted, ran = Counted(), asyncio.Queue()
        schedule = cast(Schedule, counted)
        async with polls(schedule, lambda source, _: ran.put_nowait(source)):
            source = schedule.add(0.001, perf_counter())
            assert await ran.get() == source
            await asyncio.sleep(0.02)
            assert counted.asked == 1
            schedule.finish(source, perf_counter())
            schedule.stop()
            await asyncio.sleep(0.02)
            assert ran.empty()
            # A poll may have fallen due just before the stop.
            assert counted.asked <= 2

        counted = Counted()
        counted.schedule.stop()
        async with polls(cast(Schedule, counted), pytest.fail):
            await asyncio.sleep(0.02)
        assert counted.asked == 0

    with asyncio.Runner(debug=True, loop_factory=make_loop) as runner:
        runner.run(asyncio.wait_for(main(), LIMIT))


def test_one_event_loop_can_watch_a_schedule() -> None:
    async def main() -> None:
        schedule = Schedule()
        async with polls(schedule, lambda *_: None):
            with pytest.raises(RuntimeError, match="has watched this schedule already"):
                schedule.watch()

    asyncio.run(main())


def test_a_schedule_dropped_without_a_stop_ends_its_thread() -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("counts the process's threads through /proc")
    import os
    import socket

    def threads() -> int:
        return len(os.listdir("/proc/self/task"))

    before = threads()
    schedule = Schedule()
    socket.socket(fileno=schedule.watch()).close()
    assert threads() == before + 1
    del schedule
    gc.collect()
    end = perf_counter() + LIMIT
    while threads() > before and perf_counter() < end:
        time.sleep(0.001)
    assert threads() == before
