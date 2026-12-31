"""What a poller's ``on_fetch`` is told of each fetch."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, final

from aloy.polling._reading import comparable
from aloy.polling._source import Source


@final
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FetchEvent:
    """One fetch that has finished, for a program's own metrics.

    A poller that is given ``on_fetch`` calls it with one of these for each
    fetch, whether it worked or not. So a histogram of how long fetches take
    and a count of those that fail are a line each:

    >>> from aloy.polling import FetchEvent, ManualClock, Poller, Source
    >>> def record(event: FetchEvent) -> None:
    ...     print(event.source.name, event.duration, event.error)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> def read_battery() -> float:
    ...     clock.sleep(0.5)  # ask the device
    ...     raise ConnectionError("no route to the robot")
    >>> battery = Source(read_battery, name="battery", interval=10.0)
    >>> with Poller(battery, clock=clock, on_fetch=record):
    ...     clock.advance(11.0)
    battery 0.5 no route to the robot
    battery 0.5 no route to the robot

    - ``source``: the source that was fetched.
    - ``started``: when the fetch started, as a UTC ``datetime``.
    - ``duration``: how long it took, in seconds.
    - ``error``: the exception if it failed, otherwise ``None``.

    The poller calls it where it calls back subscribers: on a thread of its own
    or, for ``async with``, on the event loop. It makes one call at a time, in
    the order the fetches finished.

    A fetch that takes longer than its ``timeout`` is told of once, as its time
    runs out, with a ``TimeoutError``. One that is cut short because the poller
    stops or removes its source is not told of.

    A poller makes these, and a test of a hook makes its own. Two are equal if
    their members are, where errors are compared by type and arguments. One
    cannot be changed, and can be shared between threads. It does not pickle or
    deep-copy, since a source does not. Every member costs O(1).
    """

    source: Source[Any]
    started: datetime
    duration: float
    error: BaseException | None = None

    def _members(self) -> object:
        return comparable((self.source, self.started, self.duration, self.error))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FetchEvent):
            return NotImplemented
        return self._members() == other._members()

    def __hash__(self) -> int:
        # An error's arguments may not hash, and equal events still agree.
        return hash((self.source, self.started, type(self.error)))
