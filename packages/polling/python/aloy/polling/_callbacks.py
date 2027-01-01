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
import math
import sys
import threading
import weakref
from collections import deque
from collections.abc import Callable
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Protocol,
    Self,
    TypeVar,
    final,
)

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
    from aloy.polling._hook import FetchEvent
    from aloy.polling._source import Source

log = logging.getLogger("aloy.polling")

# Not `class Subscription[T]`, for the reason that _reading.py gives.
_T = TypeVar("_T")

# How many readings can wait for a callback. The oldest makes way for the next.
BACKLOG = 1000

# Numbers the readings that wait, in the order in which they came.
_arrivals = itertools.count()


class Later(Generic[_T]):  # noqa: UP046
    """A reading that is computed when its callback is to be called.

    Whoever brings it holds locks, under which no code of the program may run.
    """

    def __init__(
        self,
        status: Literal["fresh", "stale", "empty"],
        compute: Callable[[], Reading[_T]],
    ) -> None:
        # Unless what computes it fails, and it is empty.
        self.status = status
        self._compute = compute
        self._reading: Reading[_T] | None = None

    def reading(self) -> Reading[_T]:
        """Compute it, once for all the callbacks that are given it."""
        if self._reading is None:
            self._reading = self._compute()
        return self._reading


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
        self._waiting: deque[tuple[int, Reading[_T] | Later[_T]]] = deque()
        # That of the reading that came last, and how many the source had by then.
        self._status = "empty"
        self._news = 0
        # What calls back for the readings that wait, up to the last that came
        # while its poller ran the source, and how often that has changed. An
        # older caller may still have turns to call, which are void. Its poller
        # keeps the caller, for as long as it is of use.
        self._caller: weakref.ref[Caller] | None = None
        self._told = -1
        self._moves = 0
        # What is calling back now. The next caller waits for that to end.
        self._calling: Caller | None = None
        # It has lost a reading, and that is logged, since none last waited.
        self._behind = self._warned = False

    def close(self) -> None:
        """Make no more calls. One that has begun is not waited for."""
        with self._source._lock:
            self._waiting.clear()
            if self not in self._source._subscribers:
                return
            del self._source._subscribers[self]
            self._source._leave()
        self._source._tune_out()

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

    def _put(
        self, reading: Reading[_T] | Later[_T], news: int, caller: Caller | None
    ) -> None:
        """Have the callback called with a reading. The source's lock is held."""
        self._status, self._news = reading.status, news
        number = next(_arrivals)
        self._waiting.append((number, reading))
        if caller is not None:
            self._caller = weakref.ref(caller)
            self._told = number
        if len(self._waiting) > BACKLOG:
            # Each turn goes to the oldest that waits, so this needs no other.
            self._waiting.popleft()
            self._behind = True
        elif caller is not None and self._calling in (None, caller):
            caller.post(number, self._moves, self)

    def _move(self, caller: Caller) -> None:
        """Have a caller call for all that waits. The source's lock is held."""
        self._caller = weakref.ref(caller)
        self._moves += 1
        if self._waiting:
            self._told = self._waiting[-1][0]
        self._post()

    def _post(self) -> None:
        """Give the caller a turn for each reading, unless another is calling."""
        caller = None if self._caller is None else self._caller()
        if caller is not None and self._calling in (None, caller):
            for number, _ in self._waiting:
                caller.post(number, self._moves, self)

    def _call(self, caller: Caller, moves: int) -> None:
        """Call back with the oldest reading that waits, unless the turn is void."""
        source = self._source
        with source._lock:
            if moves != self._moves or not self._waiting:
                return
            if self._waiting[0][0] > self._told:
                # It came while no poller ran the source, and waits for the next.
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
                if self._caller is not None and self._caller() is not caller:
                    self._post()

    def _run(self, reading: Reading[_T] | Later[_T]) -> None:
        """Call back with a reading, if it is not to be left out."""
        last = self._last
        try:
            if isinstance(reading, Later):
                reading = reading.reading()
            if self._source._leaves_out(last, reading):
                return
            if self._changed and last is not None and not is_change(last, reading):
                return
            self._last = reading
            _call_back(self._callback, reading, "Iterate over source.updates() instead")
        except BaseException as error:
            log.exception("a callback of source %r raised", self._source.name)
            if is_for_the_program(error):
                raise


class Hook:
    """A poller's ``on_fetch``, and the events that wait for it.

    The lock of its caller guards what waits.
    """

    def __init__(self, function: Callable[[FetchEvent], object]) -> None:
        self.function = function
        self.waiting: deque[FetchEvent] = deque()
        # It has lost an event, and that is logged, since none last waited.
        self.behind = self.warned = False

    def _call(self, caller: Caller, moves: int) -> None:
        """Call it with the oldest event that waits."""
        with caller.changed:
            event = self.waiting.popleft()
            warn = self.behind and not self.warned
            self.warned = self.behind
            if not self.waiting:
                self.behind = self.warned = False
        if warn:
            log.warning(
                "on_fetch is %d fetches behind, so it loses the oldest. Let it do "
                "less, or hand each event on, as to a queue, and return",
                BACKLOG,
            )
        try:
            _call_back(self.function, event, "Give the event to a task instead")
        except BaseException as error:
            log.exception("on_fetch raised for source %r", event.source.name)
            if is_for_the_program(error):
                raise


def _call_back[N](callback: Callable[[N], object], news: N, instead: str) -> None:
    result = callback(news)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError(
            f"the callback returned an awaitable, {result!r}, which nothing awaits. "
            f"{instead}"
        )


def is_for_the_program(error: BaseException) -> bool:
    """Return whether it is Ctrl-C or sys.exit(), on the program's own thread."""
    on_main = threading.current_thread() is threading.main_thread()
    return on_main and isinstance(error, KeyboardInterrupt | SystemExit)


class Turn(Protocol):
    """What a caller calls: a subscription, a collector or its hook."""

    def _call(self, caller: Caller, moves: int) -> None:
        """Call back with the oldest that waits, unless the turn is void."""


class Call:
    """One call of a callback, as code that it runs sees it."""

    source = None

    def __init__(self, sleeper: Sleeper | None) -> None:
        self.sleeper = sleeper
        self.running = True


class Caller:
    """Calls a poller's callbacks, one at a time, in the order readings came.

    It calls the hook in the same way, for each fetch that has ended. It also
    notices when a value turns stale or expires, for sources with callbacks.
    """

    def __init__(
        self, clock: Clock, on_fetch: Callable[[FetchEvent], object] | None = None
    ) -> None:
        self.clock = clock
        self.hook = None if on_fetch is None else Hook(on_fetch)
        self.by_hand = clock if isinstance(clock, HandClock) else None
        # Taken by who holds a source's lock, and never the other way round.
        self.changed = threading.Condition()
        # The turns to call back, as a heap: the number of a reading, how often
        # its subscription had moved by then, and the subscription. The hook's
        # are numbered with them, and it never moves.
        self.waiting: list[tuple[int, int, Turn]] = []
        # Those from before every source was there, when an older reading may be
        # yet to come from another. None from then on.
        self.early: list[tuple[int, int, Turn]] | None = []
        # When a source's value may be too old to be fresh, or to be kept, as a
        # heap. Each has one entry, which is put off when it falls due if a newer
        # value has come.
        self.dues: list[tuple[int, int, Source[Any]]] = []
        self.expected: dict[Source[Any], int] = {}
        self.stopped = False
        # The one that is running, or ran last.
        self.call: Call | None = None
        # Not that of whichever fetch or push a reading comes from.
        self.context = contextvars.copy_context()

    def open(self) -> None:
        """Let the manual clock say when a value is too old, if there is one."""
        if self.by_hand is not None:
            self.by_hand.drive(self)

    def begin(self) -> None:
        """Call back from now on, now that every source is there."""
        with self.changed:
            early, self.early = self.early, None
            for turn in early or ():
                self._add(turn)

    def ask(self, turn: Turn) -> None:
        """Have something called after all that has come so far."""
        self.post(next(_arrivals), 0, turn)

    def post(self, number: int, moves: int, subscription: Turn) -> None:
        """Have a subscription called, for a reading that waits in it."""
        with self.changed:
            if self.stopped:
                # The reading waits for the next poller.
                return
            turn = (number, moves, subscription)
            if self.early is None:
                self._add(turn)
            else:
                self.early.append(turn)

    def _add(self, turn: tuple[int, int, Turn]) -> None:
        heapq.heappush(self.waiting, turn)
        self._begin_call()

    def tell(self, event: FetchEvent) -> None:
        """Have the hook called, if there is one, for a fetch that has ended."""
        with self.changed:
            if self.hook is None or self.stopped:
                return
            waiting = self.hook.waiting
            waiting.append(event)
            if len(waiting) > BACKLOG:
                # Each turn goes to the oldest that waits, so this needs no other.
                waiting.popleft()
                self.hook.behind = True
            else:
                self._add((next(_arrivals), 0, self.hook))

    def expect(self, source: Source[Any], due: int) -> None:
        """Look at a source again by that time, for a value that grows too old."""
        with self.changed:
            # One look is enough, since it finds out when the next is due.
            if self.stopped or due >= self.expected.get(source, math.inf):
                return
            self._forget(source)
            self.expected[source] = due
            heapq.heappush(self.dues, (due, next(_arrivals), source))
            self._begin_watch()

    def forget(self, source: Source[Any]) -> None:
        """Look at a source no longer. O(n) for n sources."""
        with self.changed:
            self._forget(source)

    def _forget(self, source: Source[Any]) -> None:
        if self.expected.pop(source, None) is not None:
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
            _, moves, turn = heapq.heappop(self.waiting)
            by_hand = self.by_hand
            call = Call(None if by_hand is None else Sleeper(by_hand, self))
            self.call = call
        self.context.copy().run(self._call, call, moves, turn)

    def _call(self, call: Call, moves: int, turn: Turn) -> None:
        fetch_here.set(call)
        try:
            turn._call(self, moves)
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
        """Return when a value may next be too old."""
        with self.changed:
            return self.dues[0][0] / SECOND if self.dues else None

    def take_due(self, now: float) -> list[tuple[float, int, Callable[[], None]]]:
        """Take the sources to look at by ``now``, after every poll due then."""
        taken: list[tuple[float, int, Callable[[], None]]] = []
        with self.changed:
            while self.dues and self.dues[0][0] / SECOND <= now:
                due, _, source = heapq.heappop(self.dues)
                del self.expected[source]
                look = functools.partial(source._look, self)
                taken.append((due / SECOND, sys.maxsize, look))
        return taken


class ThreadCaller(Caller):
    """Calls back on a thread of its own, which starts when it is needed."""

    def __init__(
        self, clock: Clock, on_fetch: Callable[[FetchEvent], object] | None = None
    ) -> None:
        super().__init__(clock, on_fetch)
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

    def __init__(
        self,
        clock: Clock,
        on_fetch: Callable[[FetchEvent], object] | None,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        super().__init__(clock, on_fetch)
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

    def _call(self, call: Call, moves: int, turn: Turn) -> None:
        if self.by_hand is not None:
            self.by_hand.enter()
        super()._call(call, moves, turn)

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
