"""Where a poller gets the time: the machine's clock, or one a test moves."""

from __future__ import annotations

import asyncio
import functools
import heapq
import itertools
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from numbers import Real
from typing import Protocol

# Times are whole nanoseconds, so that ten steps of 0.1 s make 1 s exactly.
SECOND = 1_000_000_000

# Longer than any wait that a poller makes, in seconds: 31 years.
NEVER = 1e9

# How many passes of an event loop time is held for, once a fetch there is
# woken or falls asleep. In a fetch made of tasks, one can wake the next.
PASSES = 10


def check_seconds(name: str, value: object) -> None:
    """Refuse what is not a number of seconds, such as a timedelta."""
    if not isinstance(value, Real):
        fix = ". Pass its total_seconds()" if isinstance(value, timedelta) else ""
        raise TypeError(
            f"{name} must be a number of seconds, such as 10.0, but was {value!r}{fix}"
        )


class Clock(Protocol):
    """What tells a poller and its sources the time."""

    def now(self) -> int:
        """Return nanoseconds on a clock that only moves forward."""

    def wall(self) -> datetime:
        """Return the date and the time of day, in UTC."""


class RealClock:
    """The machine's own clock."""

    def now(self) -> int:
        """Return nanoseconds by the clock that the compiled schedule reads."""
        return time.perf_counter_ns()

    def wall(self) -> datetime:
        """Return the date and the time of day, in UTC."""
        return datetime.now(UTC)


REAL_CLOCK = RealClock()


class Stepped(Protocol):
    """What a manual clock drives: some of a poller's sources."""

    # The poller has stopped, so what is still running is to end.
    stopped: bool

    def next_due(self) -> float | None:
        """Return when the next poll is due, in seconds."""

    def take_due(self, now: float) -> list[tuple[float, int, Callable[[], None]]]:
        """Take the polls due by ``now``, each as its time, rank and start.

        Of the polls due at one moment, the lowest rank starts first.
        """


class Nap:
    """One wait on a manual clock, by a fetch."""

    def __init__(self, until: int, sleeper: Sleeper, wake: Callable[[], None]) -> None:
        # Of the naps that end at one moment, the one begun first ends first.
        self.order = (until, next(_naps))
        self.until = until
        self.sleeper = sleeper
        self.wake = wake
        # Waiting, then either woken on time or called off.
        self.waiting = True
        self.called_off = False

    def __lt__(self, other: Nap) -> bool:
        return self.order < other.order


_naps = itertools.count()


class Sleeper:
    """A fetch, as the manual clock that it may sleep on sees it."""

    def __init__(self, clock: HandClock, sources: Stepped) -> None:
        self.clock = clock
        self.sources = sources
        # It is asleep while it has any. An async one can have several.
        self.naps: set[Nap] = set()
        self.ended = False


# The fetch that runs here, if a poller on a manual clock started it.
sleeper_here: ContextVar[Sleeper | None] = ContextVar("sleeper_here", default=None)


class HandClock:
    """The workings of a ManualClock, which only it and a poller use.

    It counts the fetches that are awake, which is running and not asleep on
    it, and moves time only while there are none.
    """

    def __init__(self) -> None:
        self._time = 0
        self._began = datetime.now(UTC)
        self._driven: list[Stepped] = []
        # The starts of polls that have been taken from their schedules.
        self._taken: deque[Callable[[], None]] = deque()
        self._naps: list[Nap] = []
        self._advancing = False
        self._awake = 0
        self._changed = threading.Condition()
        # Told once when no fetch is awake.
        self._listener: Callable[[], object] | None = None

    def now(self) -> int:
        """Return the nanoseconds that the clock has been moved on."""
        return self._time

    def wall(self) -> datetime:
        """Return the date and the time of day, had the time really passed."""
        return self._began + timedelta(microseconds=self._time / 1000)

    def drive(self, sources: Stepped) -> None:
        """Run these sources' polls from now on."""
        with self._changed:
            self._driven.append(sources)

    def let_go(self, sources: Stepped) -> None:
        """Run them no longer, if it did."""
        with self._changed:
            if sources in self._driven:
                self._driven.remove(sources)

    def enter(self) -> None:
        """Note that a fetch has started or woken, so that time waits for it."""
        with self._changed:
            self._awake += 1

    def leave(self) -> None:
        """Note that a fetch has ended or fallen asleep."""
        with self._changed:
            self._awake -= 1
            if self._awake == 0:
                self._changed.notify_all()
                if self._listener is not None:
                    self._listener()
                    self._listener = None

    def on_loop(self, loop: asyncio.AbstractEventLoop, do: Callable[[], None]) -> None:
        """Run ``do`` on the event loop, with time held until it takes effect."""

        def run() -> None:
            try:
                do()
            finally:
                self.leave_soon(loop)

        self.enter()
        try:
            loop.call_soon_threadsafe(run)
        except RuntimeError:
            # The loop has closed, so nothing will run there to wait for.
            self.leave()
            raise

    def leave_soon(self, loop: asyncio.AbstractEventLoop, passes: int = PASSES) -> None:
        """Call ``leave`` once the event loop has made some passes."""
        if passes == 0:
            self.leave()
        else:
            loop.call_soon(self.leave_soon, loop, passes - 1)

    async def settle(self) -> None:
        """Let the running event loop finish each ``on_loop`` and ``leave_soon``."""
        for _ in range(PASSES + 2):
            await asyncio.sleep(0)

    def wait_for_quiet(self) -> None:
        """Block until no fetch is awake."""
        with self._changed:
            self._changed.wait_for(lambda: self._awake == 0)

    async def wait_for_quiet_async(self) -> None:
        """Wait on the event loop until no fetch is awake."""
        loop = asyncio.get_running_loop()
        while True:
            told = loop.create_future()
            with self._changed:
                if self._awake == 0:
                    return
                self._listener = functools.partial(
                    loop.call_soon_threadsafe, resolve, told
                )
            try:
                await told
            finally:
                self._listener = None

    @contextmanager
    def moving(self, seconds: float) -> Iterator[Iterator[None]]:
        """Give an iterator that moves time on, one thing due after another.

        The caller waits for quiet after each.
        """
        check_seconds("the time to move on by", seconds)
        if not 0 <= seconds < math.inf:
            raise ValueError(f"time moves on by 0 or more seconds, not by {seconds!r}")
        with self._changed:
            if self._advancing:
                raise RuntimeError(
                    "this clock is being advanced already, and one call at a time "
                    "can do so. A fetch that should take time calls clock.sleep"
                )
            self._advancing = True
        try:
            yield self._moves(self._time + round(seconds * SECOND))
        finally:
            self._advancing = False

    def _moves(self, end: int) -> Iterator[None]:
        while (move := self._next_move(end)) is not None:
            move()
            yield
        self._time = end

    def _next_move(self, end: int) -> Callable[[], None] | None:
        """Move time to the next thing due by ``end``, and return its start."""
        while not self._taken:
            with self._changed:
                driven = list(self._driven)
                while self._naps and not self._naps[0].waiting:
                    heapq.heappop(self._naps)
                nap = self._naps[0] if self._naps else None
            dues = [due for each in driven if (due := each.next_due()) is not None]
            due = min(dues, default=NEVER)
            falls = round(due * SECOND)
            # A fetch that ends as its time runs out, or as its next poll falls
            # due, is in time for both. So naps end first.
            if nap is not None and nap.until <= min(falls, end):
                self._time = max(self._time, nap.until)
                return functools.partial(self.wake, nap)
            if falls > end or not dues:
                return None
            self._time = max(self._time, falls)
            now = max(due, self._time / SECOND)
            polls = [poll for each in driven for poll in each.take_due(now)]
            polls.sort(key=lambda poll: poll[:2])
            self._taken.extend(start for _, _, start in polls)
        return self._taken.popleft()

    def sleeper(self, method: str) -> Sleeper:
        """Return the fetch that is calling ``method``."""
        sleeper = sleeper_here.get()
        if sleeper is None or sleeper.clock is not self:
            raise RuntimeError(
                f"{method} is for a fetch that a poller on this clock has started. "
                "A test moves time with clock.advance(...)"
            )
        return sleeper

    def nap(
        self,
        sleeper: Sleeper,
        seconds: float,
        wake: Callable[[], None],
        leave: Callable[[], object],
    ) -> Nap | None:
        """Put a fetch to sleep, and call ``leave`` if it is now all asleep."""
        check_seconds("the time to sleep", seconds)
        if not 0 <= seconds < math.inf:
            raise ValueError(f"a fetch sleeps for 0 or more seconds, not {seconds!r}")
        if seconds == 0:
            return None
        with self._changed:
            if sleeper.sources.stopped:
                # Let a fetch that is being cancelled clean up, with no wait. A
                # task that it left behind could go on like that for ever.
                if sleeper.ended:
                    raise RuntimeError("the poller of the fetch has stopped")
                return None
            nap = Nap(self._time + round(seconds * SECOND), sleeper, wake)
            heapq.heappush(self._naps, nap)
            if not sleeper.ended:
                sleeper.naps.add(nap)
                if len(sleeper.naps) == 1:
                    leave()
        return nap

    def wake(self, nap: Nap) -> None:
        """End a nap on time."""
        with self._changed:
            if nap.waiting:
                self.cut_short(nap)
                try:
                    nap.wake()
                except RuntimeError:
                    # Its event loop has closed, so the fetch will never end.
                    self.end(nap.sleeper)
                    raise

    def cut_short(self, nap: Nap) -> None:
        """Note that a fetch no longer waits for its nap to end."""
        with self._changed:
            nap.waiting = False
            if nap in nap.sleeper.naps:
                nap.sleeper.naps.remove(nap)
                if not nap.sleeper.naps:
                    self.enter()

    def call_off(self, sleeper: Sleeper) -> None:
        """Wake a blocking fetch whose poller has stopped."""
        with self._changed:
            for nap in list(sleeper.naps):
                nap.called_off = True
                self.wake(nap)

    def end(self, sleeper: Sleeper) -> None:
        """Note that a fetch has ended, even with a nap that nothing awaits."""
        with self._changed:
            if sleeper.ended:
                return
            sleeper.ended = True
            if sleeper.naps:
                sleeper.naps.clear()
            else:
                self.leave()


def resolve(future: asyncio.Future[None]) -> None:
    """Wake what waits for the future, if it still does."""
    if not future.done():
        future.set_result(None)
