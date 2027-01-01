"""How a poller fetches: blocking fetches on threads, async ones on a loop.

A poller has at most one lane of each kind. A lane has a schedule of its own
for its sources, and the deadlines of the fetches it is running are in that
schedule too, so a fetch is timed by whatever clock starts it.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import queue
import threading
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from aloy.polling._clock import (
    NEVER,
    SECOND,
    Clock,
    HandClock,
    Sleeper,
    ahead,
    fetch_here,
    start_thread,
)
from aloy.polling._core import Schedule
from aloy.polling._fetched import Fetched
from aloy.polling._hook import FetchEvent
from aloy.polling._loop import polls
from aloy.polling._source import MARGIN, PUSHED, Ear, Held, Source
from aloy.polling._waits import Waker

if TYPE_CHECKING:
    from aloy.polling._connection import Closing

log = logging.getLogger("aloy.polling")

# How much sooner a fetch can start than its cooldown says, in nanoseconds. A
# schedule in seconds cannot tell a time that is far off to the last one.
MOMENT = 1000


class Fetch:
    """One run of a source's fetch function.

    ``left`` is an earlier one that its poller has left running. This then
    stands for it, so that the source has no other until it ends. What comes
    of it is ignored, but for that it takes too long.
    """

    def __init__(
        self, source: Source[Any], lane: Lane, left: Fetch | None = None
    ) -> None:
        self.source = source
        self.lane = lane
        self.clock = lane.clock
        self.left = left
        self.running = True
        # Whatever is pushed after this is newer than what it will give.
        self.began = (self.clock.now(), source._held.number)
        # The source has this fetch's result, or will never have it.
        self.over = False
        # Its time is up and yet it runs on, holding its source up.
        self.hangs = False
        self.expired = False
        # A call that waited for it needs the next.
        self.again = False
        # When its time is up, and the entry of the schedule for that.
        self.ends = lane.now() + source._timeout
        self.deadline = -1
        self.cancels = lane.cancels
        by_hand = lane.by_hand
        self.sleeper = None if by_hand is None else Sleeper(by_hand, lane)
        # What stands for it, once another lane has taken its source.
        self.heir: Fetch | None = None
        if left is not None:
            later = ahead(self.clock, of=left.clock)
            self.began = (left.began[0] + later, left.began[1])
            self.ends = left.ends + later / SECOND
            self.hangs = self.over = left.hangs
            self.cancels = False
            self.sleeper = None

    def succeed(self, value: Any) -> None:
        """Store the value, unless the fetch is over already."""
        if type(value) is Fetched:
            return self._settle(functools.partial(self._came_old, value))
        self._settle(
            lambda held, now: Held(
                self.clock,
                value,
                self.clock.wall(),
                now,
                order=self.began,
                number=held.number + 1,
                news=held.news + 1,
                floor=self.began[0],
            )
        )

    def _came_old(self, fetched: Fetched[Any], held: Held, now: int) -> Held:
        """Give what to hold, given a value that was some seconds old."""
        source = self.source
        age = round(fetched.age * SECOND)
        # It was obtained by this at the latest. If that is not before what has
        # been held, as when the last reply was quicker, it could be the newer.
        latest = now - age
        # Counted from before it was asked for, it is never said to be too new.
        arrived = self.began[0] - age
        age = now - arrived
        gone = source._gone_after
        expired = gone is not None and age >= gone and not source._is_empty(held)
        if expired or latest < held.floor - MARGIN:
            # Another copy of the upstream knew more. This one answered too.
            if held.error is None:
                return held
            return held._replace(error=None, order=self.began, news=held.news + 1)
        return Held(
            self.clock,
            fetched.value,
            self.clock.wall() - timedelta(microseconds=age // 1000),
            arrived,
            order=self.began,
            number=held.number + 1,
            news=held.news + 1,
            floor=max(held.floor, arrived),
            came_stale=age / SECOND >= source._fresh_for,
        )

    def fail(self, error: BaseException) -> None:
        """Store the error beside the last value, unless the fetch is over."""
        self._settle(self._failed(error), error)

    def expire(self) -> bool:
        """End the fetch as failed, unless it is over, because its time is up."""
        source = self.source
        error = source._took_too_long(self)
        with source._lock:
            if self.over:
                return False
            self.expired = True
            self.hangs = not self.cancels
            if self.left is not None:
                self.left.hangs = True
            self._store(self._failed(error), error)
            return True

    def abandon(self) -> None:
        """Ignore what comes of the fetch from now on."""
        with self.source._lock:
            self.over = True

    def _failed(self, error: BaseException) -> Callable[[Held, int], Held]:
        return lambda held, _: Held(
            held.clock,
            held.value,
            held.at,
            held.arrived,
            error,
            self.began,
            held.number,
            held.news + 1,
            held.floor,
            held.came_stale,
        )

    def _settle(
        self, change: Callable[[Held, int], Held], error: BaseException | None = None
    ) -> None:
        source = self.source
        with source._lock:
            # The function has returned, so a poller that takes the source from
            # now on can call it, though this thread has yet to clear up.
            if source._running is self:
                source._running = None
                vitals = source._vitals
                if vitals.stuck is not None:
                    # It holds up no more polls, nor one that is due just now.
                    failures = source._failures(vitals, ago=1)
                    source._vitals = vitals._replace(failures=failures, stuck=None)
            if not self.over:
                self._store(change, error)
        if source._unsaid:
            source._report()

    def _store(
        self, change: Callable[[Held, int], Held], error: BaseException | None = None
    ) -> None:
        self.over = True
        source, began, now = self.source, self.began[0], self.clock.now()
        held = source._held if self.outdated else change(source._held, now)
        source._took = took = now - began
        if error is not None or source._awaits_success:
            # One that has run out of time holds up each poll that is due after
            # this, until its function returns.
            last_due = began + took // source._every * source._every
            source._note(held, last_due if self.expired else None, error)
        source._change(held, self)
        caller = source._caller
        if caller is not None and caller.hook is not None:
            seconds = took / SECOND
            started = self.clock.wall() - timedelta(seconds=seconds)
            event = FetchEvent(
                source=source, started=started, duration=seconds, error=error
            )
            caller.tell(event)

    def will_do(self, enough: Callable[[], bool] | None) -> bool:
        """Return whether what comes of it is new enough for a call."""
        return enough is not None and self.left is None and not self.outdated

    @property
    def outdated(self) -> bool:
        """Whether a push has made what comes of this fetch old news."""
        return self.began < self.source._held.order


class Lane:
    """Some of a poller's sources, and the schedule that says when to fetch."""

    # Whether a fetch ends soon after its time is up.
    cancels: bool

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.by_hand = clock if isinstance(clock, HandClock) else None
        self.schedule = Schedule()
        self.lock = threading.Lock()
        # By a manual clock, which could run what is due now.
        self.driven = False
        self.stopped = False
        self.fetches: dict[Source[Any], Fetch] = {}
        # Those that were running as their source was dropped, and still are.
        self.dropped: set[Fetch] = set()
        # The sources that were asked for a fetch, which has not begun.
        self.wanted: set[Source[Any]] = set()
        # Those whose group is not open yet. They are fetched once it is.
        self.shut: set[Source[Any]] = set()
        # What each entry of the schedule is for, after its rank: the place of
        # a source in its poller, or less for a deadline.
        self.entries: dict[int, tuple[int, Source[Any] | Fetch]] = {}
        self.keys: dict[Source[Any], int] = {}

    def now(self) -> float:
        """Return the time in seconds, as the schedule counts it."""
        return self.clock.now() / SECOND

    def take(self, source: Source[Any], rank: int, shut: bool = False) -> None:
        """Poll a source from now on, once no earlier fetch of it is running.

        One that is ``shut`` is polled from when it is let in. The caller holds
        the lane's lock.
        """
        fetch = stuck = None
        with source._lock:
            left = source._running
            if left is not None:
                left.heir = fetch = Fetch(source, self, left)
                if left.hangs:
                    # The first poll is due now, and is missed.
                    stuck = self.clock.now() - source._every
            source._join(self, stuck)
        if shut:
            self.shut.add(source)
        waits = shut or fetch is not None
        self._schedule(source, rank, NEVER if waits else self.now())
        # It starts awake, as if it were read now.
        source._read_at = self.clock.now()
        if fetch is not None:
            self._note(fetch)

    def let_in(self, sources: list[Source[Any]]) -> None:
        """Poll sources from now on that were shut, as their group has opened.

        The caller holds the lane's lock.
        """
        for source in sources:
            # The poller may just have given it up.
            if source in self.shut:
                self.shut.discard(source)
                if source not in self.fetches and not self.stopped:
                    self.hasten(source)

    def drop(self, source: Source[Any]) -> None:
        """Poll a source no longer, and ignore what comes of its fetch."""
        with self.lock:
            self._drop(self.keys.pop(source))
            self.wanted.discard(source)
            self.shut.discard(source)
            fetch = self.fetches.pop(source, None)
            if fetch is None:
                return
            self._drop(fetch.deadline)
            fetch.abandon()
            if fetch.left is not None:
                return
            self.dropped.add(fetch)
        self._cut_off(fetch)

    def _cut_off(self, fetch: Fetch) -> None:
        """End a fetch whose source was dropped, if there is a way."""

    def ask(
        self, source: Source[Any], wait: Waker, enough: Callable[[], bool] | None
    ) -> Ear | None:
        """Fetch a source now, and wake the wait when that has ended.

        See ``Fetcher``. O(log n), and a caller that others came before adds
        no work but the listening.
        """
        with self.lock:
            fetch = self.fetches.get(source)
            gone = self.stopped or source not in self.keys
            if gone or (fetch is not None and fetch.hangs):
                return None
            shut = source in self.shut

            def hear(ended: object) -> bool:
                if ended is PUSHED:
                    heard = enough is not None and enough()
                elif fetch and ended is fetch and not fetch.will_do(enough):
                    # The next will do, if there can be one, and in time.
                    fetch.again = not fetch.hangs
                    heard = fetch.hangs or wait.ends_before(source._cooled)
                else:
                    heard = True
                if heard:
                    wait.wake()
                return heard

            with source._lock:
                # A fetch ends under this lock, so either it has yet to tell of
                # its end, or what came of it is there to be seen.
                source._ears[hear] = None
                came = enough is not None and enough()
                joins = fetch and not fetch.over and fetch.will_do(enough)
            if came:
                # A value has come since the caller looked.
                wait.wake()
            elif not joins:
                self._want(source)
                if wait.ends_before(source._cooled):
                    # Another fetch cannot come in time, so there is no waiting.
                    wait.wake()
        group = source._connection if shut else None
        if group is not None and not group.knock(lambda: hear in source._ears):
            wait.wake()
        return hear

    def wake(self, source: Source[Any]) -> None:
        """Poll a source again that is asleep, from now on."""
        with self.lock:
            if source._asleep and source in self.keys and not self.stopped:
                self._want(source)

    def begin(self, key: int, due: float) -> Fetch | None:
        """Begin what has fallen due, if it still matters.

        That is a new fetch, or the end of the time of one that is running.
        """
        with self.lock:
            rank, entry = self.entries.get(key, (0, None))
            if entry is None or self.stopped:
                return None
            if isinstance(entry, Fetch):
                self._drop(key)
                if not entry.expire():
                    return None
                if entry.hangs:
                    # What waited for the next fetch has been told none can come.
                    self.wanted.discard(entry.source)
                return entry
            with entry._lock:
                if entry not in self.wanted and not entry._is_wanted(due * SECOND):
                    # It has no more polls until it is read.
                    entry._sleep(True)
                    self.schedule.remove(key)
                    return None
                if entry._cooled - self.clock.now() > MOMENT:
                    # The last fetch began late, and this waits as long.
                    self._drop(key)
                    self._schedule(entry, rank, self.now())
                    return None
                entry._running = fetch = Fetch(entry, self)
                entry._cooled = fetch.began[0] + entry._cooldown
            self.wanted.discard(entry)
            self._note(fetch)
            return fetch

    def end(self, fetch: Fetch) -> None:
        """Note that a fetch has ended, however late."""
        source = fetch.source
        with self.lock:
            fetch.running = False
            self.dropped.discard(fetch)
            with source._lock:
                if source._running is fetch:
                    source._running = None
                heir = fetch.heir
            if self.fetches.get(source) is fetch:
                del self.fetches[source]
                self._drop(fetch.deadline)
                # The polls that one left running held up begin now.
                wanted = fetch.again or source in self.wanted or fetch.left is not None
                if self.stopped:
                    pass
                elif wanted:
                    self.hasten(source)
                elif source._retry is not None:
                    self._poll_in(source, source._retry)
        if heir is not None:
            heir.abandon()
            heir.lane.end(heir)
        if source._connection is not None:
            source._connection.ended(source)

    def halt(self) -> list[Fetch]:
        """Start no more fetches, and ignore those that are running."""
        with self.lock:
            self.stopped = True
            running = list(self.fetches.values())
        for fetch in running:
            fetch.abandon()
        return running

    def abandon(self) -> list[Fetch]:
        """Do so, and release every call that waits for one."""
        running = self.halt()
        for source in self.keys:
            source._part()
        return running

    def _note(self, fetch: Fetch) -> None:
        """Note that a fetch is running, and see to its deadline."""
        self.fetches[fetch.source] = fetch
        if not fetch.hangs:
            # A deadline falls due once.
            fetch.deadline = self.schedule.add(NEVER, max(0, fetch.ends))
            self.entries[fetch.deadline] = (-1, fetch)

    def _schedule(self, source: Source[Any], rank: int, due: float) -> int:
        """Poll a source from then on, or from the end of its cooldown."""
        if source._asleep:
            with source._lock:
                source._sleep(False)
        due = max(due, source._cooled / SECOND)
        key = self.schedule.add(source._interval, due)
        self.entries[key] = (rank, source)
        self.keys[source] = key
        return key

    def _want(self, source: Source[Any]) -> None:
        """Fetch a source now, or as soon as its fetch ends."""
        if source not in self.wanted:
            self.wanted.add(source)
            if source not in self.fetches:
                self.hasten(source)

    def _poll_in(self, source: Source[Any], seconds: float) -> int:
        """Make the next poll of a source due that much later."""
        key = self.keys[source]
        rank, _ = self.entries[key]
        self._drop(key)
        return self._schedule(source, rank, self.now() + seconds)

    def hasten(self, source: Source[Any]) -> None:
        """Make the next poll of a source, which is not being fetched, due now.

        One that is shut waits all the same. The caller holds the lane's lock.
        """
        if source in self.shut:
            return
        now = self.now()
        key = self._poll_in(source, 0)
        if self.driven and source._cooled / SECOND <= now:
            # Not left for the clock, which may not be advanced meanwhile.
            self.schedule.start(key, now)
            self._start(key, now)

    def _drop(self, key: int) -> None:
        if self.entries.pop(key, None) is not None:
            self.schedule.remove(key)

    # What a manual clock calls, or is told.

    def drive(self) -> None:
        """Let the manual clock run the polls from now on, if there is one."""
        if self.by_hand is not None:
            self.by_hand.drive(self)
            self.driven = True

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
        """Start what fell due by the manual clock, unless the lane has stopped."""
        with self.lock:
            if not self.stopped:
                self._start(key, due)

    def _start(self, key: int, due: float) -> None:
        """Hand what fell due to what runs this lane."""
        raise NotImplementedError


class ThreadLane(Lane):
    """Runs blocking fetches, on as many threads as they need at once.

    The threads are daemons, since one that is stuck in a fetch must not keep
    the program from ending.
    """

    cancels = False

    def __init__(self, clock: Clock) -> None:
        super().__init__(clock)
        self.threads = 0
        # A thread was needed and could not be started.
        self.short = False
        # How many threads have no fetch, and a wait for that to be none.
        self.idle = 0
        self.all_busy = threading.Condition(self.lock)
        # Polls from a manual clock, and None once the lane has stopped.
        self.handed: queue.SimpleQueue[tuple[int, float] | None] = queue.SimpleQueue()

    def open(self) -> None:
        """Start to fetch, if it has not."""
        with self.lock:
            if self.threads > 0:
                return
            self._add_thread()
        self.drive()

    def close(self) -> None:
        """Stop, without waiting for a fetch that is running."""
        running = self.abandon()
        self.schedule.stop()
        if self.by_hand is not None:
            self.by_hand.let_go(self)
            with self.lock:
                running.extend(self.dropped)
            for fetch in running:
                if fetch.sleeper is not None:
                    self.by_hand.call_off(fetch.sleeper)
        self.handed.put(None)
        # A thread that is still inside the compiled module when the program
        # ends would abort it, before Python 3.14. None is, once all are busy.
        with self.all_busy:
            self.all_busy.wait_for(lambda: self.idle == 0)

    def _start(self, key: int, due: float) -> None:
        assert self.by_hand is not None
        self.by_hand.enter()
        self.handed.put((key, due))

    def _add_thread(self) -> None:
        start_thread(self._work, f"aloy-polling-{self.threads + 1}")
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
            fetch = self.begin(*poll)
            if fetch is not None:
                if fetch.deadline == poll[0]:
                    fetch.source._report()
                    fetch = None
                else:
                    self._fetch(fetch)
            if self.by_hand is not None:
                self.schedule.finish(poll[0], self.now())
                if fetch is None or fetch.sleeper is None:
                    self.by_hand.leave()
                else:
                    self.by_hand.end(fetch.sleeper)
            # Its source may be removed while this thread waits.
            fetch = None
            with self.lock:
                if self.stopped:
                    return
                self.idle += 1

    def _all_busy(self) -> None:
        if self.stopped:
            self.all_busy.notify_all()
        # Each fetch can keep one thread, and one more watches the clock.
        elif self.threads < len(self.keys) + len(self.dropped) + 1:
            try:
                self._add_thread()
            except RuntimeError:
                # It is tried again at each poll, and logged once.
                if not self.short:
                    log.exception("could not start a thread, so polls may be late")
                self.short = True

    def _fetch(self, fetch: Fetch) -> None:
        source = fetch.source
        here = fetch_here.set(fetch)
        try:
            fetch.succeed(_not_awaitable(source, source._fetch()))
        except BaseException as error:
            fetch.fail(_trimmed(error))
        finally:
            fetch_here.reset(here)
            self.end(fetch)


class LoopLane(Lane):
    """Runs async fetches, as tasks of one event loop."""

    cancels = True

    def __init__(self, clock: Clock) -> None:
        super().__init__(clock)
        self.loop: asyncio.AbstractEventLoop | None = None
        self.tasks: dict[Fetch, asyncio.Task[None]] = {}
        # For a private loop: the thread it runs on, what ends it, and whether
        # its fetches have been cancelled by then.
        self.thread: threading.Thread | None = None
        self.closing = asyncio.Event()
        self.cleared = threading.Event()
        # The groups that are being closed there, which the loop waits for.
        self.closings: set[Closing] = set()

    @asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """Fetch on the running event loop, for as long as the block lasts."""
        self.loop = asyncio.get_running_loop()
        if self.by_hand is None:
            async with polls(self.schedule, self._poll):
                try:
                    yield
                finally:
                    await self._cancel_all()
        else:
            self.drive()
            try:
                yield
            finally:
                self.by_hand.let_go(self)
                await self._cancel_all()
                await self.by_hand.settle()

    def open(self) -> None:
        """Start to fetch on a private event loop, if it has not."""
        if self.thread is not None:
            return
        begun: Future[None] = Future()
        run = functools.partial(self._run_loop, begun)
        self.thread = start_thread(run, "aloy-polling-loop")
        try:
            begun.result()
        except Exception:
            # It has ended, and the next source to be added tries again.
            self.thread = None
            raise

    def close(self) -> None:
        """Stop, and wait for the fetches on a private loop to be cancelled."""
        self.abandon()
        self.schedule.stop()
        if self.thread is not None and self.loop is not None:
            try:
                self.loop.call_soon_threadsafe(self.closing.set)
            except RuntimeError:
                log.debug("the private event loop had closed already")
            self.cleared.wait()

    def join(self) -> None:
        """Wait for a private loop to end, unless a group is still being closed."""
        if self.thread is not None and not self.closings:
            self.thread.join()

    def call(self, do: Callable[[], object]) -> None:
        """Run something on the loop, or raise ``RuntimeError`` if that has ended."""
        if self.loop is None or not self.loop.is_running():
            raise RuntimeError("its event loop has ended")
        self.loop.call_soon_threadsafe(do)

    def note_closing(self, closing: Closing, done: bool = False) -> None:
        """Keep a private loop until a group has been closed there."""
        with self.lock:
            if done:
                self.closings.discard(closing)
            else:
                self.closings.add(closing)

    def _start(self, key: int, due: float) -> None:
        assert self.by_hand is not None
        assert self.loop is not None
        self.by_hand.on_loop(self.loop, functools.partial(self._poll, key, due))

    def _run_loop(self, begun: Future[None]) -> None:
        try:
            # Not asyncio.run, which waits for calls that a fetch has made with
            # asyncio.to_thread. Like a blocking fetch, one may never end.
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(self._serve(begun))
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()
        except BaseException as error:
            if begun.done():
                log.exception("the event loop of a poller failed, so it has stopped")
            else:
                begun.set_exception(error)
        finally:
            self.cleared.set()

    async def _serve(self, begun: Future[None]) -> None:
        async with self.running():
            begun.set_result(None)
            await self.closing.wait()
        self.cleared.set()
        while (closing := self._any_closing()) is not None:
            await asyncio.wait([asyncio.wrap_future(closing.done)])
        # What a fetch has started and left behind.
        left = asyncio.all_tasks() - {asyncio.current_task()}
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)

    def _any_closing(self) -> Closing | None:
        with self.lock:
            return next(iter(self.closings), None)

    def _cut_off(self, fetch: Fetch) -> None:
        assert self.loop is not None
        cancel = functools.partial(self._cancel, fetch)
        # The loop may have closed, and the fetch with it.
        with contextlib.suppress(RuntimeError):
            if self.by_hand is None:
                self.loop.call_soon_threadsafe(cancel)
            else:
                self.by_hand.on_loop(self.loop, cancel)

    def _cancel(self, fetch: Fetch) -> None:
        # One that an earlier poller has left running has no task here.
        if fetch in self.tasks:
            self.tasks[fetch].cancel()

    async def _cancel_all(self) -> None:
        self.abandon()
        running = list(self.tasks.values())
        for task in running:
            task.cancel()
        if running:
            await asyncio.wait(running)

    def _poll(self, key: int, due: float) -> None:
        """Deal with what has fallen due. This runs on the loop."""
        fetch = self.begin(key, due)
        if fetch is None:
            return
        if fetch.deadline == key:
            self._cancel(fetch)
            fetch.source._report()
        else:
            running = self._fetch(key, due, fetch)
            asyncio.Task(running, loop=self.loop, eager_start=True)

    async def _fetch(self, key: int, due: float, fetch: Fetch) -> None:
        task = asyncio.current_task()
        assert task is not None
        self.tasks[fetch] = task
        if fetch.sleeper is not None:
            fetch.sleeper.clock.enter()
        fetch_here.set(fetch)
        try:
            fetch.succeed(await fetch.source._fetch())
        except BaseException as error:
            fetch.fail(_trimmed(error))
            # Ctrl-C lands on whatever the main thread is running. It is meant
            # for the program.
            on_main = threading.current_thread() is threading.main_thread()
            if on_main and isinstance(error, KeyboardInterrupt):
                raise
        finally:
            del self.tasks[fetch]
            self.end(fetch)
            self.schedule.finish(key, self._finished(fetch, due))
            if fetch.sleeper is not None:
                fetch.sleeper.clock.end(fetch.sleeper)

    def _finished(self, fetch: Fetch, due: float) -> float:
        """Say when a fetch ended, for the schedule to choose the next poll."""
        now, source = self.now(), fetch.source
        ends = due + source._timeout
        # A timeout is often the interval, and so runs out just as the next
        # poll falls due. That poll is not skipped for the moment it takes to
        # cancel the fetch.
        if fetch.expired and now - ends < source._interval / 10:
            return ends - 1e-6
        return now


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
