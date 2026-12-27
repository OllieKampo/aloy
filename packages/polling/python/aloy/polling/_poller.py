"""The public Poller, which keeps its sources fetched while it runs."""

from __future__ import annotations

import asyncio
import atexit
import threading
from asyncio import _get_running_loop
from collections.abc import Iterator
from contextlib import AbstractAsyncContextManager, contextmanager
from functools import partial
from types import TracebackType
from typing import Any, Self, final

from aloy.polling._callbacks import LoopCaller, ThreadCaller
from aloy.polling._clock import REAL_CLOCK, Clock, fetch_here
from aloy.polling._lanes import LoopLane, ThreadLane
from aloy.polling._manual_clock import ManualClock
from aloy.polling._source import NoFetcher, Source
from aloy.polling._waits import Wait, check_timeout, refuse_to_block


@final
class Poller:
    """Keeps any number of sources fetched, each at its own rate, while it runs.

    It runs for as long as its ``with`` or ``async with`` block does. Sources
    are read as usual inside the block, from any thread or task, and keep
    their last values after it.

    >>> from aloy.polling import ManualClock, Poller, Source
    >>> battery = Source(lambda: 81.5, name="battery", interval=10.0)
    >>> load = Source(lambda: 0.4, name="load", interval=1.0, timeout=0.5)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(battery, load, clock=clock):
    ...     clock.advance(2.5)
    ...     battery.latest().age, load.latest().age
    (2.5, 0.5)

    Every source is polled as the block starts, and then once each interval,
    but for one with no fetch function, which only holds what is pushed.
    One poller runs both kinds of fetch, in either kind of program:

    - A blocking fetch, a plain ``def``, runs on one of the poller's own
      threads. There are as many as there are fetches running at once, up to
      one for each such source and one more, so a fetch that hangs holds up
      no other source. Leaving the block does not wait for it: it is left to
      end by itself, and its result is ignored. A poller that runs its source
      next does not fetch that again until then.
    - An ``async def`` fetch runs on an event loop, as a task. ``async with``
      uses the loop that is running, and ``with`` a private one on a thread
      of its own. A client that belongs to one loop is therefore best made
      by the first fetch, and kept for the next. A fetch that takes too long
      is cancelled. Leaving the block cancels those that are running and
      waits for them to end.

    >>> import asyncio
    >>> async def read_queue() -> int:
    ...     await clock.sleep_async(0.1)  # ask the server
    ...     return 12
    >>> queue = Source(read_queue, interval=5.0)
    >>> async def main() -> int:
    ...     async with Poller(queue, battery, clock=clock):
    ...         await clock.advance_async(1.0)
    ...         return queue.latest().value
    >>> asyncio.run(main())
    12

    A program that needs data before it begins its work waits for it first:

    >>> with Poller(battery, load) as poller:
    ...     poller.wait_until_ready(timeout=5.0)
    True

    - ``Poller(*sources, clock=None)``: ``clock`` is a ``ManualClock``, for a
      test that moves time by hand.
    - ``wait_until_ready(timeout)``: block until every source has a value,
      however old, and return ``True``, or ``False`` if one still has none
      after ``timeout`` seconds or when the poller stops. The ``latest()`` of
      that one says why in its ``error``. ``None`` waits for as long as it
      takes. O(n) for n sources.
    - ``wait_until_ready_async(timeout)``: the same, awaited. Use it on a
      running event loop, where the other raises ``RuntimeError``.
    - Starting costs O(n) for n sources, and each poll O(log n).

    What code asked for with ``source.subscribe`` is called back on one more
    thread, or on the loop of ``async with``. Leaving the block waits for the
    calls that are left, so a callback that hangs holds it up, and so it does
    the end of a program that never leaves the block.

    One poller at a time runs a source: a second raises ``RuntimeError``.
    Share the sources between threads, and enter and leave the poller in one.
    It owns threads and tasks, so it does not pickle or copy.
    """

    def __init__(self, *sources: Source[Any], clock: ManualClock | None = None) -> None:
        for source in sources:
            if not isinstance(source, Source):
                raise TypeError(
                    f"a Poller runs Source objects, but was given {source!r}. Wrap "
                    "a fetch function as Source(read_battery, interval=10.0)"
                )
        if clock is not None and not isinstance(clock, ManualClock):
            raise TypeError(
                f"clock must be a ManualClock, but was {clock!r}. "
                "Leave it out to poll in real time"
            )
        self._sources = list(dict.fromkeys(sources))
        self._unfetched = [each for each in self._sources if each._fetch is None]
        self._clock: Clock = REAL_CLOCK if clock is None else clock._hand
        self._lock = threading.Lock()
        self._running = False
        self._threads: ThreadLane | None = None
        self._loop: LoopLane | None = None
        self._caller: ThreadCaller | LoopCaller | None = None
        # The loop lane's stay on the loop of an `async with` block.
        self._stay: AbstractAsyncContextManager[None] | None = None

    def __enter__(self) -> Self:
        self._start(ThreadCaller(self._clock))
        try:
            if self._loop is not None:
                self._loop.open()
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop()

    async def __aenter__(self) -> Self:
        self._start(LoopCaller(self._clock, asyncio.get_running_loop()))
        try:
            if self._loop is not None:
                self._stay = self._loop.running()
                await self._stay.__aenter__()
        except BaseException:
            self._stop()
            raise
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        stay, self._stay = self._stay, None
        try:
            try:
                if stay is not None:
                    await stay.__aexit__(None, None, None)
            finally:
                self._stop_fetching()
            if isinstance(self._caller, LoopCaller):
                await self._caller.close()
        finally:
            self._stop()

    def wait_until_ready(self, timeout: float | None) -> bool:
        """Block until every source has a value, and return whether each does."""
        if _get_running_loop() is not None:
            refuse_to_block("poller.wait_until_ready")
        with self._until_ready("wait_until_ready", timeout) as wait:
            wait.block()
            return self._is_ready()

    async def wait_until_ready_async(self, timeout: float | None) -> bool:
        """Do as ``wait_until_ready`` does, without blocking the event loop."""
        with self._until_ready("wait_until_ready_async", timeout) as wait:
            await wait.pause()
            return self._is_ready()

    def _is_ready(self) -> bool:
        return all(source._held.at is not None for source in self._sources)

    @contextmanager
    def _until_ready(self, call: str, timeout: float | None) -> Iterator[Wait]:
        """Give a wait that ends once each source has a value, or none will."""
        if timeout is not None:
            check_timeout(timeout)
        here = fetch_here.get()
        if here is not None and here.running and here.source in self._sources:
            raise RuntimeError(
                f"a fetch of this poller called {call} on it, and would wait for "
                "itself to end. Call it where the poller is started"
            )
        empty = set(self._sources)
        with Wait(self._clock, timeout) as wait:

            def hear(source: Source[Any], ended: object) -> bool:
                if ended is None:
                    wait.wake()
                elif source._held.at is None:
                    return False
                else:
                    empty.discard(source)
                    if not empty:
                        wait.wake()
                return True

            ears = {source: partial(hear, source) for source in self._sources}
            try:
                for source, ear in ears.items():
                    with source._lock:
                        # A source with a value, or with no poller, has no more
                        # to tell than that.
                        ended = source if source._fetcher is not None else None
                        if not ear(ended):
                            source._ears[ear] = None
                if not empty:
                    wait.wake()
                yield wait
            finally:
                for source, ear in ears.items():
                    source._ignore(ear)

    def _start(self, caller: ThreadCaller | LoopCaller) -> None:
        """Take the sources, and start the threads for the blocking ones."""
        self._claim()
        self._caller = caller
        try:
            caller.open()
            for source in self._sources:
                source._attach(caller)
            ranked = list(enumerate(self._sources))
            awaited = [each for each in ranked if each[1]._is_async]
            blocking = [
                each
                for each in ranked
                if each[1]._fetch is not None and not each[1]._is_async
            ]
            if awaited:
                self._loop = LoopLane(self._clock, awaited)
            if blocking:
                self._threads = ThreadLane(self._clock, blocking)
            # Both, before any fetch starts, since it may ask for another.
            for lane in (self._loop, self._threads):
                if lane is not None:
                    lane.serve()
            for source in self._unfetched:
                source._fetcher = NoFetcher()
            if self._threads is not None:
                self._threads.open()
        except BaseException:
            self._stop()
            raise
        # For a program that ends without leaving the block.
        atexit.register(self._stop)

    def _stop(self) -> None:
        with self._lock:
            if not self._running:
                return
        atexit.unregister(self._stop)
        # Ctrl-C can cut short the wait for an async fetch to be cancelled, or
        # for a callback. The sources are free all the same.
        try:
            self._stop_fetching()
        finally:
            caller, self._caller = self._caller, None
            try:
                if isinstance(caller, ThreadCaller):
                    caller.close()
                elif caller is not None:
                    caller.abandon()
            finally:
                for source in self._sources:
                    source._release()
                self._running = False

    def _stop_fetching(self) -> None:
        """Bring no more readings, and release every call that waits for one."""
        threads, self._threads = self._threads, None
        loop, self._loop = self._loop, None
        for source in self._unfetched:
            source._part()
        try:
            if threads is not None:
                threads.close()
        finally:
            try:
                if loop is not None:
                    loop.close()
            finally:
                for source in self._sources:
                    source._detach()

    def __repr__(self) -> str:
        count = len(self._sources)
        state = "running" if self._running else "stopped"
        return f"<Poller of {count} source{'' if count == 1 else 's'}, {state}>"

    def __reduce__(self) -> str:
        raise TypeError(
            "a Poller cannot be pickled or copied. Make one where it is needed"
        )

    def _claim(self) -> None:
        with self._lock:
            if self._running:
                raise RuntimeError(
                    "this poller is running already. Read its sources anywhere, or "
                    "run other sources with a second Poller"
                )
            self._running = True
        claimed = []
        try:
            for source in self._sources:
                source._claim(self, self._clock)
                claimed.append(source)
        except BaseException:
            for source in claimed:
                source._release()
            self._running = False
            raise
