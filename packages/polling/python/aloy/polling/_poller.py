"""The public Poller, which keeps its sources fetched while it runs."""

from __future__ import annotations

import atexit
import threading
from types import TracebackType
from typing import Any, Self, final

from aloy.polling._clock import REAL_CLOCK, Clock
from aloy.polling._lanes import ThreadLane
from aloy.polling._manual_clock import ManualClock
from aloy.polling._source import Source


@final
class Poller:
    """Keeps any number of sources fetched, each at its own rate, while it runs.

    It runs for as long as its ``with`` block does. Sources are read as usual
    inside the block, from any thread, and keep their last values after it.

    >>> from aloy.polling import ManualClock, Poller, Source
    >>> battery = Source(lambda: 81.5, name="battery", interval=10.0)
    >>> load = Source(lambda: 0.4, name="load", interval=1.0, timeout=0.5)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(battery, load, clock=clock):
    ...     clock.advance(2.5)
    ...     battery.latest().age, load.latest().age
    (2.5, 0.5)

    Every source is polled as the block starts, and then once each interval.
    A blocking fetch runs on one of the poller's own threads. There are as
    many as there are fetches running at once, up to one for each source and
    one more, so a fetch that hangs holds up no other source.

    Leaving the block does not wait for a blocking fetch that is still
    running: it is left to end by itself, and its result is ignored. A
    connection that it uses may be in use for a moment longer.

    - ``Poller(*sources, clock=None)``: ``clock`` is a ``ManualClock``, for a
      test that moves time by hand.
    - Starting costs O(n) for n sources, and each poll O(log n).

    One poller at a time runs a source: a second raises ``RuntimeError``. A
    poller owns threads, so it does not pickle or copy.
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

    def __enter__(self) -> Self:
        self._claim()
        try:
            self._threads = ThreadLane(self._clock, list(enumerate(self._sources)))
            self._threads.open()
        except BaseException:
            self._stop()
            raise
        atexit.register(self._stop)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop()

    def _stop(self) -> None:
        with self._lock:
            if not self._running:
                return
        atexit.unregister(self._stop)
        if self._threads is not None:
            self._threads.close()
            self._threads = None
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
