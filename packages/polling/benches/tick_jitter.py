"""How late a poll starts, under a scheduler in Python and one in Rust.

    just jitter
    just jitter --rounds 1 --seconds 1    # a quick look

A scheduler promises to start each fetch when it is due. This times the
first line of every fetch against that moment. Four things are timed:

- sleep: one thread that sleeps until each fetch is due and calls it. No
  scheduler that calls a Python function can beat it, whatever it is written
  in, so it shows what the machine and the interpreter cost.
- python and rust: a prototype of each scheduler, on its own threads. The
  threads take turns to watch the clock, and the one that sees a fetch fall
  due runs it, so each fetch waits for one wake-up and not two.
- python loop and rust loop: the same for an event loop. The Python one is
  a chain of `loop.call_at` timers, each set in two steps, since one step
  can be 2 ms late. The Rust one keeps time on a thread of its own and
  wakes the loop through a socket.

Each fetch then waits 2 ms, as one that asks a device would. The cases are
one source polled every 20 ms, and 200 sources polled together every half
second, each on an idle interpreter and beside a thread of busy Python.
Contenders take turns within a round, so that a change in the machine's
load falls on all of them.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import heapq
import math
import platform
import select
import socket
import statistics
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from aloy.polling import _core

FETCH = 0.002
# Time for a scheduler's threads to start before the first fetch is due.
LEAD = 0.2
# How early the Python loop first wakes. On Linux asyncio rounds a wait up to
# whole milliseconds, and some of them, such as 18 ms, up again to the next:
# 18 * 1e-3 is a little over 0.018. A wait of 1 ms or less is rounded once.
EARLY = 0.001 if sys.platform == "linux" else 0.0
# How far a timed wait on a lock can overrun on Windows: one tick of the
# system's timer. The last of a wait is slept there, in naps short enough to
# see a stop, since Windows times a sleep more finely.
COARSE = 0.016 if sys.platform == "win32" else 0.0
NAP = 0.002
# time.monotonic() moves in steps of 16 ms on Windows before Python 3.13.
# Elsewhere this is the same clock.
clock = time.perf_counter


def pause(seconds: float) -> None:
    """Block the thread, as a fetch does that waits for its reply."""
    if sys.platform == "darwin":
        # macOS ends a plain sleep late to save power, but not a poll of a
        # socket. Fetches would otherwise overrun and hide the scheduler.
        select.poll().poll(seconds * 1e3)
    else:
        time.sleep(seconds)


@dataclass(frozen=True)
class Case:
    """Sources that all fall due together, once every interval."""

    name: str
    sources: int
    interval: float


CASES = [Case("1 source, 20 ms", 1, 0.02), Case("200 sources, 500 ms", 200, 0.5)]


@dataclass
class Run:
    """One contender's go at one case, and how late each fetch started."""

    case: Case
    start: float
    seconds: float
    late: list[float] = field(default_factory=list)

    def note(self, due: float) -> None:
        self.late.append(clock() - due)

    def fetch(self, _source: int, due: float) -> None:
        self.note(due)
        pause(FETCH)

    async def fetch_async(self, due: float) -> None:
        self.note(due)
        await asyncio.sleep(FETCH)

    @property
    def end(self) -> float:
        # Half an interval on, so that no fetch falls due as the run stops.
        ticks = round(self.seconds / self.case.interval)
        return self.start + (ticks - 0.5) * self.case.interval

    @property
    def expected(self) -> int:
        return round(self.seconds / self.case.interval) * self.case.sources


def bare_sleep(run: Run) -> None:
    due = run.start
    while due < run.end:
        time.sleep(max(0.0, due - clock()))
        for _ in range(run.case.sources):
            run.note(due)
        due += run.case.interval


class PythonThreads:
    """The schedule in Python, run by threads that take turns to watch the clock."""

    def __init__(self, run: Run) -> None:
        self._run = run
        self._ticks = [(run.start, source, 0) for source in range(run.case.sources)]
        self._watched = False
        self._stopped = False
        self._changed = threading.Condition(threading.Lock())

    def run(self) -> None:
        start, interval = self._run.start, self._run.case.interval
        with self._changed:
            while not self._stopped:
                now = clock()
                due = self._ticks[0][0] if self._ticks else None
                if due is not None and due <= now:
                    due, source, count = heapq.heappop(self._ticks)
                    if not self._watched:
                        # Two for each one that wakes, while more are due.
                        more = self._ticks and self._ticks[0][0] <= now
                        self._changed.notify(2 if more else 1)
                    self._changed.release()
                    try:
                        self._run.fetch(source, due)
                    finally:
                        self._changed.acquire()
                    # A tick that fell due in the meantime is skipped.
                    count = max(count + 1, math.ceil((clock() - start) / interval))
                    tick = (start + count * interval, source, count)
                    heapq.heappush(self._ticks, tick)
                elif due is None or self._watched:
                    self._changed.wait()
                else:
                    self._watched = True
                    if due - now > COARSE:
                        self._changed.wait(due - now - COARSE)
                    else:
                        self._changed.release()
                        time.sleep(min(due - now, NAP))
                        self._changed.acquire()
                    self._watched = False

    def stop(self) -> None:
        with self._changed:
            self._stopped = True
            self._changed.notify_all()


def on_threads(run: Run, work: Callable[[], None], stop: Callable[[], None]) -> None:
    # A blocking fetch takes a thread, and one more watches the clock.
    threads = [threading.Thread(target=work) for _ in range(run.case.sources + 1)]
    for thread in threads:
        thread.start()
    pause(max(0.0, run.end - clock()))
    stop()
    for thread in threads:
        thread.join()


def python_threads(run: Run) -> None:
    schedule = PythonThreads(run)
    on_threads(run, schedule.run, schedule.stop)


def rust_threads(run: Run) -> None:
    schedule = rust_schedule(run)
    on_threads(run, lambda: schedule.run(run.fetch), schedule.stop)


def rust_schedule(run: Run) -> _core.Schedule:
    schedule = _core.Schedule()
    for _ in range(run.case.sources):
        schedule.add(run.case.interval, run.start)
    return schedule


async def python_loop(run: Run) -> None:
    loop = asyncio.get_running_loop()
    ticks = [(run.start, source, 0) for source in range(run.case.sources)]
    tasks: dict[int, asyncio.Task[None]] = {}

    def tick() -> None:
        nonlocal timer
        while ticks[0][0] <= clock():
            due, source, count = ticks[0]
            following = run.start + (count + 1) * run.case.interval
            heapq.heapreplace(ticks, (following, source, count + 1))
            start_task(loop, tasks, run, source, due)
        timer = wake()

    def wake() -> asyncio.TimerHandle:
        left = ticks[0][0] - clock()
        return loop.call_later(left - EARLY if left > EARLY else left, tick)

    timer = wake()
    await asyncio.sleep(run.end - clock())
    timer.cancel()
    await asyncio.gather(*tasks.values())


async def rust_loop(run: Run) -> None:
    loop = asyncio.get_running_loop()
    tasks: set[asyncio.Task[None]] = set()
    schedule = rust_schedule(run)

    async def fetch(source: int, due: float) -> None:
        await run.fetch_async(due)
        schedule.finish(source, clock())

    def tick() -> None:
        for source, due in schedule.take_due(clock()):
            task = asyncio.Task(fetch(source, due), loop=loop, eager_start=True)
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    async def read(wakes: socket.socket) -> None:
        while True:
            await loop.sock_recv(wakes, 64)
            tick()

    with socket.socket(fileno=schedule.watch()) as wakes:
        # Windows' default loop has no add_reader, but reads sockets itself.
        if sys.platform == "win32":
            reader = loop.create_task(read(wakes))
        else:
            loop.add_reader(wakes, tick)
        await asyncio.sleep(run.end - clock())
        schedule.stop()
        if sys.platform == "win32":
            reader.cancel()
        else:
            loop.remove_reader(wakes)
        await asyncio.gather(*tasks)


def start_task(
    loop: asyncio.AbstractEventLoop,
    tasks: dict[int, asyncio.Task[None]],
    run: Run,
    source: int,
    due: float,
) -> None:
    if source not in tasks or tasks[source].done():
        # Started here and not on the loop's next pass, for which the loop
        # would let go of the interpreter and have to wait for it again.
        tasks[source] = asyncio.Task(run.fetch_async(due), loop=loop, eager_start=True)


CONTENDERS: dict[str, Callable[[Run], None]] = {
    "sleep": bare_sleep,
    "python": python_threads,
    "rust": rust_threads,
    "python loop": lambda run: asyncio.run(python_loop(run)),
    "rust loop": lambda run: asyncio.run(rust_loop(run)),
}


@contextlib.contextmanager
def busy_thread(start: float) -> Iterator[None]:
    """Run plain Python on another thread, which never waits for anything."""
    stopped = False

    def spin() -> None:
        # Not before the scheduler's own threads are ready.
        time.sleep(max(0.0, start - LEAD / 4 - clock()))
        while not stopped:
            sum(range(100))

    thread = threading.Thread(target=spin)
    thread.start()
    try:
        yield
    finally:
        stopped = True
        thread.join()


def percentile(values: list[float], percent: int) -> float:
    return statistics.quantiles(values, n=100, method="inclusive")[percent - 1]


def show(values: list[float]) -> str:
    """Give the middle round, and the range of all of them, in milliseconds."""
    middle = f"{statistics.median(values) * 1e3:.2f}"
    return f"{middle} ({min(values) * 1e3:.2f} to {max(values) * 1e3:.2f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=3.0, help="for each run")
    arguments = parser.parse_args()

    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    build = "with the GIL" if gil else "free-threaded"
    print(f"Python {platform.python_version()} {build}, {platform.platform()}")
    runs: dict[tuple[str, str, str], list[Run]] = {}
    for _ in range(arguments.rounds):
        for case in CASES:
            for load in ("idle", "busy"):
                for name, play in CONTENDERS.items():
                    run = Run(case, clock() + LEAD, arguments.seconds)
                    busy = load == "busy"
                    with busy_thread(run.start) if busy else contextlib.nullcontext():
                        play(run)
                    runs.setdefault((case.name, load, name), []).append(run)

    print("Lateness in ms: the median round, and the range over the rounds\n")
    print("| Case | Interpreter | Scheduler | p50 | p99 | Fetches started |")
    print("| --- | --- | --- | ---: | ---: | ---: |")
    for (case_name, load, name), group in runs.items():
        halves = show([percentile(run.late, 50) for run in group])
        worst = show([percentile(run.late, 99) for run in group])
        started = sum(len(run.late) for run in group)
        share = started / sum(run.expected for run in group)
        print(f"| {case_name} | {load} | {name} | {halves} | {worst} | {share:.1%} |")


if __name__ == "__main__":
    main()
