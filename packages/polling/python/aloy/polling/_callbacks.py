"""How a poller calls back with each reading, on a thread or on its loop."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import heapq
import inspect
import itertools
import logging
import sys
import threading
from collections import deque
from collections.abc import Callable
from types import TracebackType
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar, final

from aloy.polling._clock import (
    SECOND,
    Clock,
    HandClock,
    Sleeper,
    fetch_here,
    start_thread,
)
from aloy.polling._reading import Reading, is_change

if TYPE_CHECKING:
    from aloy.polling._source import Source

log = logging.getLogger("aloy.polling")

# Not `class Subscription[T]`, for the reason that _reading.py gives.
_T = TypeVar("_T")

# How many readings can wait for a callback. The oldest makes way for the next.
BACKLOG = 1000

# Numbers the readings that wait, in the order in which they came.
_arrivals = itertools.count()


@final
class Subscription(Generic[_T]):  # noqa: UP046
    """What ``source.subscribe(callback)`` returns, to end the calls with.

    Keep it for as long as it may have to be closed. The calls go on whether
    or not it is kept.

    >>> from aloy.polling import ManualClock, Poller, Source
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> door: Source[str] = Source(name="door")
    >>> with Poller(door, clock=clock):
    ...     with door.subscribe(lambda reading: print(reading.value)):
    ...         door.push("open")
    ...         clock.advance(0)
    ...     door.push("shut")  # nobody hears of it
    open

    - ``close()``: make no more calls, not even for readings that have come
      already. It does not wait for a call that is running on another thread,
      which may still be so when it returns. O(n) for n readings that wait. It
      can be called again, from any thread and from the callback.
    - Leaving its ``with`` block closes it.

    It belongs to its source, so it does not pickle or copy.
    """

    # The source's lock guards all but what the callback was last given, which
    # only the caller knows.

    def __init__(
        self,
        source: Source[_T],
        callback: Callable[[Reading[_T]], object],
        changed: bool,
    ) -> None:
        self._source = source
        self._callback = callback
        self._changed = changed
        self._last: Reading[_T] | None = None
        self._waiting: deque[tuple[int, Reading[_T]]] = deque()
        # That of the reading that came last.
        self._status = "empty"
        # What is calling back now. Once the source has moved to another poller
        # there can be a second, which waits for this.
        self._calling: Caller | None = None
        # It has lost a reading, and that is logged, since none last waited.
        self._behind = self._warned = False

    def close(self) -> None:
        """Make no more calls. One that has begun is not waited for."""
        with self._source._lock:
            self._waiting.clear()
            if self in self._source._subscribers:
                del self._source._subscribers[self]
                self._source._leave()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "open" if self in self._source._subscribers else "closed"
        return f"<Subscription to {self._source.name!r}, {state}>"

    def __reduce__(self) -> str:
        raise TypeError(
            "a subscription cannot be pickled or copied. Call source.subscribe(...) "
            "for another"
        )

    def _put(self, reading: Reading[_T], caller: Caller | None) -> None:
        """Have the callback called with a reading. The source's lock is held."""
        self._status = reading.status
        number = next(_arrivals)
        self._waiting.append((number, reading))
        if len(self._waiting) > BACKLOG:
            # The caller has been told of one reading fewer than have come.
            self._waiting.popleft()
            self._behind = True
        elif caller is not None and self._calling in (None, caller):
            caller.post(number, self)

    def _post(self, caller: Caller) -> None:
        """Have it called with what waits. The source's lock is held."""
        if self._calling in (None, caller):
            for number, _ in self._waiting:
                caller.post(number, self)

    def _call(self, caller: Caller) -> None:
        """Call back with the oldest reading that waits, if there is one."""
        source = self._source
        with source._lock:
            # The last poller of a source still calls back for what had come,
            # until the next does.
            if not self._waiting or source._caller not in (None, caller):
                return
            self._calling = caller
            _, reading = self._waiting.popleft()
            warn = self._behind and not self._warned
            self._warned = self._behind
            if not self._waiting:
                self._behind = self._warned = False
        try:
            if warn:
                log.warning(
                    "a callback of source %r is %d readings behind, so it loses the "
                    "oldest. Let it hand each reading on, as to a queue, and return",
                    source.name,
                    BACKLOG,
                )
            self._run(reading)
        finally:
            with source._lock:
                self._calling = None
                if source._caller not in (None, caller):
                    self._post(source._caller)

    def _run(self, reading: Reading[_T]) -> None:
        """Call back with a reading, if it is not to be left out."""
        last = self._last
        if self._changed and last is not None and not is_change(last, reading):
            return
        self._last = reading
        try:
            result = self._callback(reading)
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError(
                    f"the callback returned an awaitable, {result!r}, which nothing "
                    "awaits. Iterate over source.updates() instead"
                )
        except BaseException as error:
            log.exception("a callback of source %r raised", self._source.name)
            # Ctrl-C and sys.exit() are meant for the program.
            on_main = threading.current_thread() is threading.main_thread()
            if on_main and isinstance(error, KeyboardInterrupt | SystemExit):
                raise


class Call:
    """One call of a callback, as code that it runs sees it."""

    source = None

    def __init__(self, sleeper: Sleeper | None) -> None:
        self.sleeper = sleeper
        self.running = True


class Caller:
    """Calls a poller's callbacks, one at a time, in the order readings came.

    It also notices when a value turns stale, for the sources that have any.
    """

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.by_hand = clock if isinstance(clock, HandClock) else None
        # Taken by who holds a source's lock, and never the other way round.
        self.changed = threading.Condition()
        # What waits, as a heap: the number of a reading, and whose it is.
        self.waiting: list[tuple[int, Subscription[Any]]] = []
        # When a source's value may turn stale, as a heap. Each has one entry,
        # which is put off when it falls due if a newer value has come.
        self.dues: list[tuple[int, int, Source[Any]]] = []
        self.expected: set[Source[Any]] = set()
        self.stopped = False
        # The one that is running, or ran last.
        self.call: Call | None = None
        # Not that of whichever fetch or push a reading comes from.
        self.context = contextvars.copy_context()

    def open(self) -> None:
        """Let the manual clock say when a value turns stale, if there is one."""
        if self.by_hand is not None:
            self.by_hand.drive(self)

    def post(self, number: int, subscription: Subscription[Any]) -> None:
        """Have a subscription called, for a reading that waits in it."""
        with self.changed:
            heapq.heappush(self.waiting, (number, subscription))
            self._begin_call()

    def expect(self, source: Source[Any], due: int) -> None:
        """Look at a source again at that time, for a value turned stale."""
        with self.changed:
            if source not in self.expected and not self.stopped:
                self.expected.add(source)
                heapq.heappush(self.dues, (due, next(_arrivals), source))
                self._begin_watch()

    def forget(self, source: Source[Any]) -> None:
        """Look at a source no longer. O(n) for n sources."""
        with self.changed:
            if source in self.expected:
                self.expected.remove(source)
                self.dues = [due for due in self.dues if due[2] is not source]
                heapq.heapify(self.dues)

    def _begin_call(self) -> None:
        """See to it that ``call_next`` is called once more."""
        raise NotImplementedError

    def _begin_watch(self) -> None:
        """See to it that what is due is taken on time."""
        raise NotImplementedError

    def call_next(self) -> None:
        """Call back for the reading that came first of those that wait."""
        with self.changed:
            if not self.waiting:
                return
            _, subscription = heapq.heappop(self.waiting)
            by_hand = self.by_hand
            call = Call(None if by_hand is None else Sleeper(by_hand, self))
            self.call = call
        self.context.copy().run(self._call, call, subscription)

    def _call(self, call: Call, subscription: Subscription[Any]) -> None:
        fetch_here.set(call)
        try:
            subscription._call(self)
        finally:
            call.running = False
            self._end_call(call)

    def _end_call(self, call: Call) -> None:
        """Let the manual clock move on, if there is one."""
        if call.sleeper is not None:
            call.sleeper.clock.end(call.sleeper)

    def left(self) -> float | None:
        """Return the seconds to wait for the next that is due, if any is."""
        with self.changed:
            if not self.dues:
                return None
            left = max(0, self.dues[0][0] - self.clock.now()) / SECOND
            return min(left, threading.TIMEOUT_MAX)

    # What a manual clock calls.

    def next_due(self) -> float | None:
        """Return when a value may next turn stale."""
        with self.changed:
            return self.dues[0][0] / SECOND if self.dues else None

    def take_due(self, now: float) -> list[tuple[float, int, Callable[[], None]]]:
        """Take the sources to look at by ``now``, after every poll due then."""
        taken: list[tuple[float, int, Callable[[], None]]] = []
        with self.changed:
            while self.dues and self.dues[0][0] / SECOND <= now:
                due, _, source = heapq.heappop(self.dues)
                self.expected.remove(source)
                look = functools.partial(source._look_stale, self)
                taken.append((due / SECOND, sys.maxsize, look))
        return taken


class ThreadCaller(Caller):
    """Calls back on a thread of its own, which starts when it is needed."""

    def __init__(self, clock: Clock) -> None:
        super().__init__(clock)
        self.thread: threading.Thread | None = None
        # The manual clock counts this as awake, for all that waits at once: a
        # callback that is asleep holds up the others, which must not hold it.
        self.busy = False

    def close(self) -> None:
        """Call back for what has come, and then stop."""
        with self.changed:
            self.stopped = True
            self.changed.notify_all()
            thread, call = self.thread, self.call
        if self.by_hand is not None:
            self.by_hand.let_go(self)
            if call is not None and call.sleeper is not None:
                self.by_hand.call_off(call.sleeper)
        if thread is None:
            self._work()
        else:
            thread.join()

    def _begin_call(self) -> None:
        if self.by_hand is not None and not self.busy:
            self.busy = True
            self.by_hand.enter()
        self._begin_watch()

    def _end_call(self, call: Call) -> None:
        if self.by_hand is not None:
            with self.changed:
                self.busy = bool(self.waiting)
                if self.busy:
                    self.by_hand.enter()
        super()._end_call(call)

    def _begin_watch(self) -> None:
        if self.thread is not None:
            self.changed.notify()
        elif self.by_hand is None or self.waiting:
            try:
                self.thread = start_thread(self._work, "aloy-polling-callbacks")
            except RuntimeError:
                # It is tried again for the next reading.
                log.exception("could not start a thread, so callbacks may be late")

    def _work(self) -> None:
        while self._wait():
            if self.by_hand is None:
                for _, _, look in self.take_due(self.clock.now() / SECOND):
                    look()
            self.call_next()

    def _wait(self) -> bool:
        """Wait until there is something to do, and return whether there is."""
        with self.changed:
            while not self.waiting:
                if self.stopped:
                    return False
                left = None if self.by_hand is not None else self.left()
                if left == 0:
                    return True
                self.changed.wait(left)
            return True


class LoopCaller(Caller):
    """Calls back on an event loop, with a turn for the rest after each call."""

    def __init__(self, clock: Clock, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(clock)
        self.loop = loop
        self.timer: asyncio.TimerHandle | None = None
        # A turn has been asked for.
        self.turning = False

    async def close(self) -> None:
        """Call back for what has come, and then stop."""
        try:
            while self.waiting:
                self.call_next()
                await asyncio.sleep(0)
            if self.by_hand is not None:
                await self.by_hand.settle()
        finally:
            self.abandon()

    def abandon(self) -> None:
        """Stop, whatever still waits. It does so for the next poller."""
        with self.changed:
            self.stopped = True
            self.waiting.clear()
        if self.by_hand is not None:
            self.by_hand.let_go(self)
        if self.timer is not None:
            self.timer.cancel()

    def _call(self, call: Call, subscription: Subscription[Any]) -> None:
        if self.by_hand is not None:
            self.by_hand.enter()
        super()._call(call, subscription)

    def _begin_call(self) -> None:
        # The loop may have closed, and its callbacks with it.
        with contextlib.suppress(RuntimeError):
            if self.by_hand is not None:
                self.by_hand.on_loop(self.loop, self.call_next)
            elif not self.turning:
                self.loop.call_soon_threadsafe(self._turn)
                self.turning = True

    def _turn(self) -> None:
        try:
            self.call_next()
        finally:
            with self.changed:
                self.turning = bool(self.waiting)
            if self.turning:
                self.loop.call_soon(self._turn)

    def _begin_watch(self) -> None:
        if self.by_hand is None:
            with contextlib.suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self._watch)

    def _watch(self) -> None:
        """Set the timer for the next that is due, after taking what is."""
        for _, _, look in self.take_due(self.clock.now() / SECOND):
            look()
        if self.timer is not None:
            self.timer.cancel()
        left = self.left()
        if left is not None and not self.stopped:
            self.timer = self.loop.call_later(left, self._watch)
