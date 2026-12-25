"""The public Source: what to fetch, how often, and its latest value."""

from __future__ import annotations

import functools
import inspect
import math
import threading
from collections.abc import Callable, Coroutine
from datetime import datetime
from typing import Any, Generic, NamedTuple, TypeVar, final, overload

from aloy.polling._clock import REAL_CLOCK, SECOND, Clock, check_seconds
from aloy.polling._reading import Reading, empty_reading

# Not `class Source[T]`, for the reason that _reading.py gives.
_T = TypeVar("_T")


class Held(NamedTuple):
    """What a source holds. It is replaced whole, so a read takes no lock."""

    clock: Clock
    value: Any = None
    at: datetime | None = None
    arrived: int = 0
    error: BaseException | None = None


@final
class Source(Generic[_T]):  # noqa: UP046
    """Something to fetch again and again, and the latest value it gave.

    Use it for a value that lives elsewhere and changes: a robot's battery, a
    sensor, another service's status. A source says what to fetch and how
    often. A running ``Poller`` does the fetching, and any thread or task
    reads the result with ``latest()``, which never waits.

    >>> from aloy.polling import ManualClock, Poller, Source
    >>> def read_battery() -> float:
    ...     return 81.5  # ask the device
    >>> battery = Source(read_battery, interval=10.0, timeout=2.0)
    >>> battery.latest().status  # nothing fetches it yet
    'empty'
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(battery, clock=clock):
    ...     clock.advance(4.0)
    ...     reading = battery.latest()
    >>> reading.value, reading.age, reading.status
    (81.5, 4.0, 'fresh')

    A fetch that raises, or takes too long, is a reading and not a crash. The
    last value stays, with its true age, and the reading carries the error:

    >>> def broken() -> float:
    ...     raise ConnectionError("no route to the robot")
    >>> pose = Source(broken, interval=1.0)
    >>> with Poller(pose, clock=clock):
    ...     clock.advance(0)
    ...     pose.latest()
    Reading(error=ConnectionError('no route to the robot'))

    ``fetch`` is a function that takes no arguments, a ``def`` that may block
    or an ``async def``. Bind any arguments that it needs with
    ``functools.partial``: a lambda around an ``async def`` hides what it is.
    The settings are in seconds:

    - ``interval``: how often to poll. Each poll is due one interval after
      the last was due, so the rate does not drift, and one that falls due
      while the last is still running is skipped.
    - ``timeout``: how long one fetch may take, by default the interval. The
      fetch is then recorded as failed with a ``TimeoutError``. An async one
      is cancelled. A blocking one cannot be, so it runs on, its result is
      ignored, and the source starts no other fetch until it ends.
    - ``fresh_for``: how old a value may grow and still read as fresh, by
      default two intervals. ``math.inf`` keeps it fresh for good.
    - ``name``: what errors and logs call the source, by default the
      function's name.

    ``latest()`` returns a ``Reading`` of the stored value, with its age at
    this moment. O(1).

    A source can be read from any thread, and one poller at a time can run
    it. It belongs to its program, so it does not pickle or copy.
    """

    @overload
    def __init__(
        self,
        fetch: Callable[[], Coroutine[Any, Any, _T]],
        *,
        interval: float,
        timeout: float | None = None,
        fresh_for: float | None = None,
        name: str | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        fetch: Callable[[], _T],
        *,
        interval: float,
        timeout: float | None = None,
        fresh_for: float | None = None,
        name: str | None = None,
    ) -> None: ...
    def __init__(
        self,
        fetch: Callable[[], Any],
        *,
        interval: float,
        timeout: float | None = None,
        fresh_for: float | None = None,
        name: str | None = None,
    ) -> None:
        if not callable(fetch):
            raise TypeError(
                f"fetch must be a function, but was {fetch!r}. Pass the function "
                "and not its result, as in Source(read_battery, interval=10.0)"
            )
        self._fetch = fetch
        self._interval = _seconds("interval", interval)
        self._timeout = self._interval
        if timeout is not None:
            self._timeout = _seconds("timeout", timeout)
        self._fresh_for = 2 * self._interval
        if fresh_for is not None:
            self._fresh_for = _seconds("fresh_for", fresh_for, limit=math.inf)
        self._name = _name_of(fetch) if name is None else name
        self._is_async = _is_async(fetch)
        self._held = Held(REAL_CLOCK)
        # Held to change what the source holds or who runs it, never to read.
        self._lock = threading.Lock()
        self._poller: object | None = None

    @property
    def name(self) -> str:
        """What errors and logs call this source."""
        return self._name

    def latest(self) -> Reading[_T]:
        """Return the stored value as a reading, without waiting."""
        held = self._held
        if held.at is None:
            return empty_reading(held.error, self._why_empty(held))
        age = max(0, held.clock.now() - held.arrived) / SECOND
        return Reading(
            held.value,
            at=held.at,
            age=age,
            status="fresh" if age < self._fresh_for else "stale",
            error=held.error,
        )

    def _why_empty(self, held: Held) -> str:
        if self._poller is None:
            return (
                f"no poller is running source {self._name!r}. "
                "Run one with `with Poller(source):`"
            )
        if held.error is None:
            return f"the first fetch of source {self._name!r} has not finished"
        return f"no fetch of source {self._name!r} has succeeded yet"

    def __repr__(self) -> str:
        return (
            f"<Source {self._name!r}, every {self._interval} s, {self.latest().status}>"
        )

    def __reduce__(self) -> str:
        raise TypeError(
            "a Source cannot be pickled or copied. Send what it holds, a Reading, "
            "from source.latest()"
        )

    # What a poller calls.

    def _claim(self, poller: object, clock: Clock) -> None:
        with self._lock:
            if self._poller is not None:
                raise RuntimeError(
                    f"source {self._name!r} is run by another poller already, and "
                    "only one can run it. Leave that poller's block first, or read "
                    "the source here with source.latest(), which needs no poller"
                )
            self._poller = poller
            # A value keeps its age when the source moves to another clock.
            held = self._held
            age = held.clock.now() - held.arrived
            self._held = held._replace(clock=clock, arrived=clock.now() - age)

    def _release(self) -> None:
        with self._lock:
            self._poller = None


def _seconds(name: str, value: float, limit: float = 1e9) -> float:
    check_seconds(name, value)
    if not 0 < value <= limit:
        most = "" if limit == math.inf else f" and at most {limit:.0e}"
        raise ValueError(
            f"{name} must be more than 0 seconds{most}, but was {value!r}. "
            f"It is in seconds, as in {name}=2.0"
        )
    return float(value)


def _name_of(fetch: Callable[[], Any]) -> str:
    fetch = _unbound(fetch)
    return getattr(fetch, "__name__", type(fetch).__name__)


def _unbound(fetch: Callable[..., Any]) -> Callable[..., Any]:
    while isinstance(fetch, functools.partial):
        fetch = fetch.func
    return fetch


def _is_async(fetch: Callable[[], Any]) -> bool:
    fetch = _unbound(fetch)
    # An object can be called as an async def too, by its class's method.
    return inspect.iscoroutinefunction(fetch) or inspect.iscoroutinefunction(
        type(fetch).__call__
    )
