"""How a poller fetches: blocking fetches on threads, async ones on a loop.

A poller has at most one lane of each kind. A lane has a schedule of its own
for its sources, and the deadlines of the fetches it is running are in that
schedule too, so a fetch is timed by whatever clock starts it.
"""

from __future__ import annotations

import functools
import inspect
import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

from aloy.polling._clock import (
    NEVER,
    SECOND,
    Clock,
    HandClock,
    Sleeper,
    sleeper_here,
)
from aloy.polling._core import Schedule
from aloy.polling._source import Held, Source

log = logging.getLogger("aloy.polling")


class Fetch:
    """One run of a source's fetch function."""

    def __init__(self, source: Source[Any], clock: Clock) -> None:
        self.source = source
        self.clock = clock
        # The source has this fetch's result, or will never have it.
        self.over = False
        self.deadline = -1
        self.sleeper = Sleeper(clock) if isinstance(clock, HandClock) else None

    def succeed(self, value: Any) -> None:
        """Store the value, unless the fetch is over already."""
        self._settle(
            lambda _: Held(self.clock, value, self.clock.wall(), self.clock.now())
        )

    def fail(self, error: BaseException) -> None:
        """Store the error beside the last value, unless the fetch is over."""
        self._settle(lambda held: held._replace(error=error))

    def expire(self) -> None:
        """End the fetch as failed, because its time is up."""
        source = self.source
        self.fail(
            TimeoutError(
                f"the fetch of source {source.name!r} took longer than its "
                f"timeout of {source._timeout} s"
            )
        )

    def abandon(self) -> None:
        """Ignore what comes of the fetch, because the poller has stopped."""
        self._settle(lambda held: held)

    def _settle(self, change: Callable[[Held], Held]) -> None:
        with self.source._lock:
            if not self.over:
                self.over = True
                self.source._held = change(self.source._held)


class Lane:
    """Some of a poller's sources, and the schedule that says when to fetch."""

    def __init__(self, clock: Clock, sources: list[tuple[int, Source[Any]]]) -> None:
        self.clock = clock
        self.by_hand = clock if isinstance(clock, HandClock) else None
        self.schedule = Schedule()
        self.lock = threading.Lock()
        self.stopped = False
        self.fetches: set[Fetch] = set()
        # What each entry of the schedule is for, after its rank: the place of
        # a source in its poller, or less for a deadline.
        self.entries: dict[int, tuple[int, Source[Any] | Fetch]] = {}
        now = self.now()
        for rank, source in sources:
            self.entries[self.schedule.add(source._interval, now)] = (rank, source)

    def now(self) -> float:
        """Return the time in seconds, as the schedule counts it."""
        return self.clock.now() / SECOND

    def begin(self, source: Source[Any]) -> Fetch | None:
        """Note a fetch that is starting, unless the lane has stopped."""
        fetch = Fetch(source, self.clock)
        with self.lock:
            if self.stopped:
                return None
            self.fetches.add(fetch)
            fetch.deadline = self.schedule.add(NEVER, self.now() + source._timeout)
            # A deadline falls due once.
            self.entries[fetch.deadline] = (-1, fetch)
        return fetch

    def end(self, fetch: Fetch) -> None:
        """Note that a fetch has ended, however late."""
        with self.lock:
            self.fetches.discard(fetch)
            self._drop(fetch.deadline)

    def abandon(self) -> list[Fetch]:
        """Start no more fetches, and ignore those that are running."""
        with self.lock:
            self.stopped = True
            running = list(self.fetches)
        for fetch in running:
            fetch.abandon()
        return running

    def fell_due(self, key: int) -> Source[Any] | Fetch | None:
        """Say what has fallen due, if it still matters."""
        with self.lock:
            _, entry = self.entries.get(key, (0, None))
            if isinstance(entry, Fetch):
                self._drop(key)
        return entry

    def _drop(self, key: int) -> None:
        if self.entries.pop(key, None) is not None:
            self.schedule.remove(key)

    # What a manual clock calls.

    def next_due(self) -> float | None:
        """Return when the next poll or deadline is due."""
        return self.schedule.next_due()

    def take_due(self, now: float) -> list[tuple[float, int, Callable[[], None]]]:
        """Take what is due by ``now``, each as its time, rank and start."""
        polls = self.schedule.take_due(now)
        with self.lock:
            return [
                (due, self.entries[key][0], functools.partial(self.start, key, due))
                for key, due in polls
                if key in self.entries
            ]

    def start(self, key: int, due: float) -> None:
        """Start what fell due, where this lane runs it."""
        raise NotImplementedError


class ThreadLane(Lane):
    """Runs blocking fetches, on as many threads as they need at once.

    The threads are daemons, since one that is stuck in a fetch must not keep
    the program from ending.
    """

    def __init__(self, clock: Clock, sources: list[tuple[int, Source[Any]]]) -> None:
        super().__init__(clock, sources)
        # Each source can keep one thread, and one more watches the clock.
        self.limit = len(sources) + 1
        self.threads = 0
        # How many threads have no fetch, and a wait for that to be none.
        self.idle = 0
        self.all_busy = threading.Condition(self.lock)
        # Polls from a manual clock, and None once the lane has stopped.
        self.handed: queue.SimpleQueue[tuple[int, float] | None] = queue.SimpleQueue()

    def open(self) -> None:
        """Start to fetch."""
        with self.lock:
            self._add_thread()
        if self.by_hand is not None:
            self.by_hand.drive(self)

    def close(self) -> None:
        """Stop, without waiting for a fetch that is running."""
        running = self.abandon()
        self.schedule.stop()
        if self.by_hand is not None:
            self.by_hand.let_go(self)
            for fetch in running:
                assert fetch.sleeper is not None
                self.by_hand.call_off(fetch.sleeper)
        self.handed.put(None)
        # A thread that is still inside the compiled module when the program
        # ends would abort it, before Python 3.14. None is, once all are busy.
        with self.all_busy:
            self.all_busy.wait_for(lambda: self.idle == 0)

    def start(self, key: int, due: float) -> None:
        """Hand a poll from a manual clock to a thread."""
        assert self.by_hand is not None
        with self.lock:
            if not self.stopped:
                self.by_hand.enter()
                self.handed.put((key, due))

    def _add_thread(self) -> None:
        name = f"aloy-polling-{self.threads + 1}"
        threading.Thread(target=self._work, name=name, daemon=True).start()
        self.threads += 1
        self.idle += 1

    def _work(self) -> None:
        """Run polls on this thread until the lane stops."""
        poll = None
        while True:
            if self.by_hand is not None:
                poll = self.handed.get()
            else:
                poll = self.schedule.next_poll(finished=poll and poll[0])
            with self.lock:
                self.idle -= 1
                if self.idle == 0:
                    self._all_busy()
            if poll is None:
                self.handed.put(None)
                return
            entry = self.fell_due(poll[0])
            fetch = None
            if isinstance(entry, Fetch):
                entry.expire()
            elif entry is not None:
                fetch = self._fetch(entry)
            if self.by_hand is not None:
                self.schedule.finish(poll[0], self.now())
                if fetch is None or fetch.sleeper is None:
                    self.by_hand.leave()
                else:
                    self.by_hand.end(fetch.sleeper)
            with self.lock:
                if self.stopped:
                    return
                self.idle += 1

    def _all_busy(self) -> None:
        if self.stopped:
            self.all_busy.notify_all()
        elif self.threads < self.limit:
            try:
                self._add_thread()
            except RuntimeError:
                log.exception("could not start a thread, so some polls may be late")

    def _fetch(self, source: Source[Any]) -> Fetch | None:
        fetch = self.begin(source)
        if fetch is None:
            return None
        here = sleeper_here.set(fetch.sleeper)
        try:
            fetch.succeed(_not_awaitable(source, source._fetch()))
        except BaseException as error:
            fetch.fail(_trimmed(error))
        finally:
            sleeper_here.reset(here)
            self.end(fetch)
        return fetch


def _trimmed(error: BaseException) -> BaseException:
    # The source keeps the error, and with this frame it would keep the lane.
    trace = error.__traceback__
    return error if trace is None else error.with_traceback(trace.tb_next)


def _not_awaitable(source: Source[Any], value: Any) -> Any:
    if inspect.isawaitable(value):
        if inspect.iscoroutine(value):
            value.close()
        raise TypeError(
            f"the fetch of source {source.name!r} is a plain function that returned "
            f"an awaitable, {value!r}. Write it as an async def that awaits the call"
        )
    return value
