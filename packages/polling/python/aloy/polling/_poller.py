"""The public Poller, which keeps its sources fetched while it runs."""

from __future__ import annotations

import atexit
import threading
from contextlib import AbstractAsyncContextManager
from types import TracebackType
from typing import Any, Self, final

from aloy.polling._clock import REAL_CLOCK, Clock
from aloy.polling._lanes import LoopLane, ThreadLane
from aloy.polling._manual_clock import ManualClock
from aloy.polling._source import Source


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

    Every source is polled as the block starts, and then once each interval.
    One poller runs both kinds of fetch, in either kind of program:

    - A blocking fetch, a plain ``def``, runs on one of the poller's own
      threads. There are as many as there are fetches running at once, up to
      one for each such source and one more, so a fetch that hangs holds up
      no other source. Leaving the block does not wait for it: it is left to
      end by itself, and its result is ignored.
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

    - ``Poller(*sources, clock=None)``: ``clock`` is a ``ManualClock``, for a
      test that moves time by hand.
    - Starting costs O(n) for n sources, and each poll O(log n).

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
        self._clock: Clock = REAL_CLOCK if clock is None else clock._hand
        self._lock = threading.Lock()
        self._running = False
        self._threads: ThreadLane | None = None
        self._loop: LoopLane | None = None
        # The loop lane's stay on the loop of an `async with` block.
        self._stay: AbstractAsyncContextManager[None] | None = None

    def __enter__(self) -> Self:
        self._start()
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
        self._start()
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
            if stay is not None:
                await stay.__aexit__(None, None, None)
        finally:
            self._stop()

    def _start(self) -> None:
        """Take the sources, and start the threads for the blocking ones."""
        self._claim()
        try:
            ranked = list(enumerate(self._sources))
            awaited = [each for each in ranked if each[1]._is_async]
            blocking = [each for each in ranked if not each[1]._is_async]
            if awaited:
                self._loop = LoopLane(self._clock, awaited)
            if blocking:
                self._threads = ThreadLane(self._clock, blocking)
            # Both, before any fetch starts, since it may ask for another.
            for lane in (self._loop, self._threads):
                if lane is not None:
                    lane.serve()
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
        threads, self._threads = self._threads, None
        loop, self._loop = self._loop, None
        # Ctrl-C can cut short the wait for an async fetch to be cancelled. The
        # sources are free all the same.
        try:
            if threads is not None:
                threads.close()
        finally:
            try:
                if loop is not None:
                    loop.close()
            finally:
                for source in self._sources:
                    source._release()
                self._running = False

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
