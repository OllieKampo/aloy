"""Where a poller gets the time: the machine's clock, or one a test moves."""

from __future__ import annotations

import asyncio
import functools
import heapq
import itertools
import math
import threading
import time
from collections import Counter, deque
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
# What happens first, of the things due at one moment. A fetch that ends as its
# time runs out, or as its next poll falls due, is in time for both. A value is
# in time for a call that would wait no longer.
SLEEP, INSIDE, POLL, OUTSIDE = range(4)
# How long to wait before looking for an event loop that has closed.
PATIENCE = 0.01


def check_seconds(name: str, value: object) -> None:
    """Refuse what is not a number of seconds, such as a timedelta."""
    # An abstract class is slow to ask, and most are floats.
    if type(value) is not float and not isinstance(value, Real):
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


def ahead(clock: Clock, of: Clock) -> int:
    """Return by how many nanoseconds a clock is ahead of another."""
    return 0 if clock is of else clock.now() - of.now()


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
    """One wait on a manual clock, by a fetch or by a call that reads a source."""

    def __init__(
        self, until: float, sleeper: Sleeper, wake: Callable[[], object], rank: int
    ) -> None:
        # Of the naps that end at one moment, the lowest rank ends first, and
        # then the one begun first.
        self.order = (until, rank, next(_naps))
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
    """A fetch, as the manual clock that it may sleep on sees it.

    With no ``sources``, it is a call that reads one, from outside a fetch.
    """

    def __init__(self, clock: HandClock, sources: Stepped | None) -> None:
        self.clock = clock
        self.sources = sources
        # It is asleep while it has any. An async one can have several.
        self.naps: set[Nap] = set()
        self.ended = False


class Running(Protocol):
    """A fetch, as the code that it runs sees it."""

    sleeper: Sleeper | None
    # It has not returned, though its time may be up.
    running: bool

    @property
    def source(self) -> object:
        """What it fetches."""


# The fetch that runs here, if a poller started it.
fetch_here: ContextVar[Running | None] = ContextVar("fetch_here", default=None)


def start_thread(run: Callable[[], object], name: str) -> threading.Thread:
    """Start a thread of a poller's, which runs in no fetch.

    On some builds of Python a thread takes on the context of the code that
    starts it, which can be a fetch, and would hold that for good.
    """
    thread = threading.Thread(target=run, name=name, daemon=True)
    here = fetch_here.set(None)
    try:
        thread.start()
    finally:
        fetch_here.reset(here)
    return thread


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
        # How often time is held for an event loop, which counts as awake.
        self._holds: Counter[asyncio.AbstractEventLoop] = Counter()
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

    def on_loop(
        self,
        loop: asyncio.AbstractEventLoop,
        do: Callable[[], None],
        passes: int = PASSES,
    ) -> None:
        """Run ``do`` on the event loop, with time held until it takes effect.

        That is after some more passes of the loop, or once it has closed.
        """

        def run() -> None:
            try:
                do()
            finally:
                self._pass(loop, passes)

        with self._changed:
            self._awake += 1
            self._holds[loop] += 1
        try:
            loop.call_soon_threadsafe(run)
        except RuntimeError:
            # The loop has closed, so nothing will run there to wait for.
            self._release(loop)
            raise

    def leave_by(self, loop: asyncio.AbstractEventLoop) -> None:
        """Call ``leave``, with time held until the event loop's next pass."""
        self.on_loop(loop, lambda: None, passes=0)
        self.leave()

    def _pass(self, loop: asyncio.AbstractEventLoop, left: int) -> None:
        if left == 0:
            self._release(loop)
        else:
            loop.call_soon(self._pass, loop, left - 1)

    def _release(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._changed:
            if self._holds[loop] == 1:
                del self._holds[loop]
            else:
                self._holds[loop] -= 1
            self.leave()

    def _release_closed(self) -> None:
        """Hold time no longer for a loop that closed before its passes."""
        with self._changed:
            for loop in [loop for loop in self._holds if loop.is_closed()]:
                for _ in range(self._holds[loop]):
                    self._release(loop)

    async def settle(self) -> None:
        """Let the running event loop finish each ``on_loop``."""
        for _ in range(PASSES + 2):
            await asyncio.sleep(0)

    def wait_for_quiet(self) -> None:
        """Block until no fetch is awake."""
        with self._changed:
            while not self._changed.wait_for(lambda: self._awake == 0, PATIENCE):
                self._release_closed()

    async def wait_for_quiet_async(self) -> None:
        """Wait on the event loop until no fetch is awake."""
        loop = asyncio.get_running_loop()
        while True:
            told = loop.create_future()
            with self._changed:
                self._release_closed()
                if self._awake == 0:
                    return
                self._listener = functools.partial(
                    loop.call_soon_threadsafe, resolve, told
                )
            patience = loop.call_later(PATIENCE, resolve, told)
            try:
                await told
            finally:
                patience.cancel()
                self._listener = None

    @contextmanager
    def moving(self, seconds: float) -> Iterator[Iterator[None]]:
        """Give an iterator that moves time on, one thing due after another.

        The caller waits for quiet at each step, the first of which moves
        nothing: a fetch that was asked for may be awake.
        """
        check_seconds("the time to move on by", seconds)
        if not 0 <= seconds < math.inf:
            raise ValueError(f"time moves on by 0 or more seconds, not by {seconds!r}")
        here = fetch_here.get()
        sleeper = None if here is None else here.sleeper
        in_fetch = sleeper is not None and sleeper.clock is self and not sleeper.ended
        with self._changed:
            if in_fetch:
                raise RuntimeError(
                    "time stands still while a fetch, a predicate or a callback "
                    "runs, so none can advance its clock. A fetch that takes time "
                    "calls clock.sleep"
                )
            if self._advancing:
                raise RuntimeError(
                    "this clock is being advanced already, and one call at a time "
                    "can do so. Let that call return first, or give each test a "
                    "clock of its own"
                )
            self._advancing = True
        try:
            yield self._moves(self._time + round(seconds * SECOND))
        finally:
            self._advancing = False

    def _moves(self, end: int) -> Iterator[None]:
        yield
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
            if nap is not None and nap.until <= end and nap.order < (falls, POLL):
                self._time = max(self._time, int(nap.until))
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
        here = fetch_here.get()
        sleeper = None if here is None else here.sleeper
        if sleeper is None or sleeper.clock is not self:
            raise RuntimeError(
                f"{method} is for a fetch that a poller on this clock has started. "
                "A test moves time with clock.advance(...)"
            )
        return sleeper

    def nap(
        self,
        sleeper: Sleeper,
        until: int | None,
        wake: Callable[[], object],
        leave: Callable[[], object],
        rank: int = SLEEP,
    ) -> Nap | None:
        """Put a fetch to sleep, and call ``leave`` if it is now all asleep.

        It sleeps until that time, or until it is woken if there is none.
        """
        with self._changed:
            if sleeper.sources is not None and sleeper.sources.stopped:
                # Let a fetch that is being cancelled clean up, with no wait. A
                # task that it left behind could go on like that for ever.
                if sleeper.ended:
                    raise RuntimeError("the poller of the fetch has stopped")
                return None
            if until is not None and until <= self._time:
                return None
            nap = Nap(math.inf if until is None else until, sleeper, wake, rank)
            if until is not None:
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
