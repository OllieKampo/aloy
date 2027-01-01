"""The public Source: what to fetch, how often, and its latest value."""

from __future__ import annotations

import functools
import inspect
import logging
import math
import threading
import weakref
from asyncio import _get_running_loop
from collections import deque
from collections.abc import Callable, Coroutine, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta
from fractions import Fraction
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    NamedTuple,
    Protocol,
    TypeVar,
    final,
    overload,
)

from aloy.polling._callbacks import Caller, Later, Subscription
from aloy.polling._clock import (
    REAL_CLOCK,
    SECOND,
    Clock,
    ahead,
    check_seconds,
    fetch_here,
)
from aloy.polling._fetched import Fetched, check_age
from aloy.polling._health import SourceHealth, Vitals
from aloy.polling._reading import Reading, empty_reading, in_utc
from aloy.polling._updates import Updates
from aloy.polling._waits import (
    Share,
    Wait,
    Waker,
    check_max_age,
    check_timeout,
    refuse_to_block,
)

if TYPE_CHECKING:
    from aloy.polling._connection import Connection
    from aloy.polling._health import _State
    from aloy.polling._lanes import Fetch

log = logging.getLogger("aloy.polling")

# Not `class Source[T]`, for the reason that _reading.py gives.
_T = TypeVar("_T")
_MICROSECOND = timedelta(microseconds=1)


# When something was learned: the time on the source's clock, and how many
# values had come by then, for what happens at one moment of a manual clock.
Order = tuple[float, int]


class Held(NamedTuple):
    """What a source holds. It is replaced whole, so a read takes no lock."""

    clock: Clock
    value: Any = None
    at: datetime | None = None
    arrived: int = 0
    error: BaseException | None = None
    # A fetch that began before this knows less than what is held.
    order: Order = (-math.inf, 0)
    # How many values have come, and how many values and errors.
    number: int = 0
    news: int = 0
    # A value obtained no earlier than this has been held, so one from before is
    # not the newest. A push with an age says nothing of it, since nobody knows
    # how long that took to get here.
    floor: float = -math.inf
    # Whether the value was stale as it came.
    came_stale: bool = False


# By how much a value's age has to be the older to say so, in nanoseconds. Many
# services send an age in whole seconds, as HTTP does.
MARGIN = SECOND

# What an ear is told of a push.
PUSHED = object()

# Told, by whoever holds the source's lock, of each fetch as it ends, of each
# push, and of None as the poller stops. It returns whether it has heard enough.
Ear = Callable[[object], bool]


class Fetcher(Protocol):
    """What fetches a source while its poller runs."""

    def ask(
        self, source: Source[Any], wait: Waker, enough: Callable[[], bool] | None
    ) -> Ear | None:
        """Fetch the source now, and wake the wait when that has ended.

        With ``enough``, a fetch that is running already will do, and so will
        any value for which it is true. Without, the fetch must start from
        now. Return what listens for the end, or None if no fetch can come.
        """

    def wake(self, source: Source[Any]) -> None:
        """Poll a source again that is asleep, from now on."""


class NoFetcher:
    """What a poller gives a source with no fetch function."""

    def ask(
        self, source: Source[Any], wait: Waker, enough: Callable[[], bool] | None
    ) -> Ear | None:
        """Say that no fetch can come."""
        return None

    def wake(self, source: Source[Any]) -> None:
        """Do nothing, since only a source that is polled can sleep."""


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
    It returns the value or, if that was already some seconds old, as one from
    another service is, a ``Fetched`` with its age. The settings are in seconds:

    - ``interval``: how often to poll. Each poll is due one interval after
      the last was due, so the rate does not drift, and one that falls due
      while the last is still running is skipped.
    - ``timeout``: how long one fetch may take, by default the interval. The
      fetch is then recorded as failed with a ``TimeoutError``. An async one
      is cancelled. A blocking one cannot be, so it runs on, its result is
      ignored, and the source starts no other fetch until it ends.
    - ``idle_timeout``: stop polling once nothing has read the source for this
      long, and start again at the next read. By default it is always polled.
    - ``cooldown``: start no fetch sooner than this after the last one started,
      whatever asks for it. It is at most the interval, and none by default.
    - ``fresh_for``: how old a value may grow and still read as fresh, by
      default two intervals. ``math.inf`` keeps it fresh for good. Give one
      if the fetch returns ``Fetched``, with room for the age it comes with.
    - ``expires_after``: how old a value may grow before it is dropped, and the
      source reads as empty again. By default a value is kept for good. If it
      is shorter than the interval, the source is empty before each poll.
    - ``name``: what errors and logs call the source, by default the
      function's name.

    A value that arrives unasked, such as a sensor's message, is pushed in. A
    source made with no ``fetch`` holds only such values. They stay fresh
    unless ``fresh_for`` is given, which shows a sensor that has gone quiet:

    >>> temperature: Source[float] = Source(name="temperature", fresh_for=5.0)
    >>> with Poller(temperature, clock=clock):
    ...     temperature.push(21.5)  # wherever the message is received
    ...     clock.advance(6.0)
    ...     temperature.latest().status
    'stale'

    Code on asyncio that acts on each new reading streams them:

    >>> import asyncio
    >>> async def watch() -> None:
    ...     async with temperature.updates() as readings:
    ...         async for reading in readings:
    ...             print(reading.value, reading.status)
    >>> async def main() -> None:
    ...     async with Poller(temperature, clock=clock):
    ...         watching = asyncio.create_task(watch())
    ...         await clock.advance_async(0)
    ...         temperature.push(22.0)
    ...         await clock.advance_async(6.0)
    ...     await watching  # which ends, now that the poller has stopped
    >>> asyncio.run(main())
    21.5 stale
    22.0 fresh
    22.0 stale

    Code on threads, or that must miss none, gives a callback:

    >>> heard: list[Reading[float]] = []
    >>> with Poller(temperature, clock=clock):
    ...     subscription = temperature.subscribe(heard.append)
    ...     for degrees in (23.0, 24.0):
    ...         temperature.push(degrees)
    ...     clock.advance(0)  # the poller calls back, a moment later
    ...     subscription.close()
    >>> [reading.value for reading in heard]
    [22.0, 23.0, 24.0]

    A caller that cannot use an old value asks for a new one, and waits for
    it. All who wait share one fetch:

    >>> with Poller(battery, clock=clock):
    ...     clock.advance(4.0)
    ...     stored = battery.get(max_age=5.0)  # new enough, so nothing is fetched
    ...     fetched = battery.get(max_age=1.0)
    ...     clock.advance(3.0)
    ...     after = battery.refresh()  # always fetches
    >>> stored.age, fetched.age, after.age
    (4.0, 0.0, 0.0)

    A value that is slow to fetch, and wanted only now and then, is polled
    while it is in use, and left alone in between:

    >>> report = Source(lambda: "all well", interval=5.0, idle_timeout=10.0)
    >>> with Poller(report, clock=clock):
    ...     clock.advance(60.0)  # nobody reads it, so the last poll is at 5 s
    ...     first = report.latest()  # wakes it, without waiting
    ...     second = report.get(max_age=5.0)  # waits for the fetch
    >>> first.age, second.age
    (55.0, 0.0)

    A service whose clients can make it fetch gives the source a cooldown, so
    that however many ask, its upstream hears from it only so often:

    >>> keys = Source(lambda: ["k1", "k2"], interval=300.0, cooldown=30.0)
    >>> with Poller(keys, clock=clock):
    ...     clock.advance(10.0)
    ...     early = keys.refresh(timeout=2.0)  # cannot be served in time
    ...     clock.advance(20.0)  # and is fetched all the same, at 30 s
    ...     keys.latest().age, early.age
    (0.0, 10.0)

    A value that must not be used once it is too old, such as a permission or
    a price, expires. From then on every read is empty, until a new one comes:

    >>> price: Source[float] = Source(name="price", fresh_for=5.0, expires_after=60.0)
    >>> with Poller(price, clock=clock):
    ...     price.push(9.99)
    ...     clock.advance(59.0)
    ...     late = price.latest()
    ...     clock.advance(1.0)
    ...     late.status, price.latest().status
    ('stale', 'empty')

    Every call below but ``push`` is a read, unless the source's own fetch
    makes it. The source also stays awake for as long as a call waits or a
    subscription is open. One that is read before it has missed a poll keeps
    its rate, so reads never have it polled more often than its interval.

    Each way to read returns a ``Reading``, with its age at this moment:

    - ``latest()``: the stored one, without waiting. O(1).
    - ``get(*, max_age=None, timeout=None)``: the stored one if it is at most
      ``max_age`` seconds old or, with no ``max_age``, if it is fresh. If it
      is not, fetch now, or join the fetch that is running, and wait. O(1)
      with no fetch, and otherwise O(log n) for a poller of n sources.
    - ``refresh(*, timeout=None)``: fetch now, and wait. The fetch starts after
      the call, so it sees what a command sent before the call has changed.
      O(log n).
    - ``wait_for(predicate, *, timeout)``: the first one whose value makes
      ``predicate(value)`` true. It tests the stored value if that is fresh,
      and then each new one as it comes, but for one that comes stale. It
      asks for no fetch. O(1) for each.
    - ``get_async``, ``refresh_async`` and ``wait_for_async``: the same,
      awaited. Use them on a running event loop, where the other three raise
      ``RuntimeError``.

    New readings are stored, and followed, with:

    - ``push(value, *, at=None, age=None)``: store a value as the new reading,
      obtained now, at ``at`` or ``age`` seconds ago. ``at`` is a ``datetime``
      with a time zone, which a value that was saved brings along. ``age`` is
      for a value from another machine, whose clock may not agree. Either
      keeps the value's age, and one so old that it has expired is ignored.
      O(1), and one more for each call that waits.
    - ``updates(*, changed=False)``: an async iterator over the readings, for
      one task. It gives the stored one first, and then each that comes: a
      new value, an error, or that a value has turned stale or expired, which
      is told with an empty reading. If several come
      before it is asked for the next, it gives only the newest. With
      ``changed=True`` it leaves out a reading whose value, by ``==``, error
      and status are those of the one before. It ends when the poller stops
      or removes the source, and at once if the source has a ``fetch`` that no
      poller runs. With no ``fetch``, one that is made after that waits for the
      next push. It is also an async context manager, which closes it. O(1) for
      each reading.
    - ``health()``: how the source is doing, as a ``SourceHealth``: whether its
      fetches work, since when, and how many have failed in a row. It is no
      read, so monitoring does not keep a source awake. O(1).
    - ``subscribe(callback, *, changed=False)``: call ``callback(reading)`` for
      the stored reading and then for each that comes, as with ``updates`` but
      for every one, as it was when it came. The poller calls back on a thread
      of its own or, for ``async with``, on its event loop. It makes one call
      at a time, for all its sources, in the order the readings came. So a
      callback must be quick: one that is 1,000 readings behind loses the
      oldest. That is logged, and so is what a callback raises. Returns a
      handle, whose ``close()`` or ``with`` block ends the calls, but for one
      that is running. O(log n) for n readings that wait.

    Newer never loses to older. A push whose ``at`` is before that of the
    stored reading is ignored, and so is what comes of a fetch that began
    before a push, even if what was pushed has expired by then.

    A value that comes with its age, in a ``Fetched`` or a push, replaces
    nothing if it is from over a second before one that was fetched, or that
    was pushed without an age. Its fetch has succeeded all the same. Pushes
    with an age keep the order they come in, since nobody knows how long a
    message took.

    A push ends no fetch and delays no poll. Callbacks wait for a poller to
    start, and leaving its block first makes the calls for what has come by
    then.

    ``get`` and ``refresh`` return once the fetch has ended, or ``timeout``
    seconds after the call, and the fetch then runs on for others. A push
    that is recent enough ends a ``get`` too. Neither a timeout nor a fetch
    that fails raises: they return the stored reading as it stands, so check
    its ``status``, ``age`` and ``error``. They do so at once if no fetch can
    come: the source has none, no poller runs it, or a blocking fetch is
    stuck beyond its own ``timeout``. If a cooldown will last longer than
    their ``timeout``, they also return at once, and the fetch comes when it
    ends. With ``timeout=0`` they ask for the fetch and return what was
    stored. The next poll is due one interval after
    a fetch that a call asked for.

    ``wait_for`` promises a value that will do, so it raises ``TimeoutError``
    if none comes in ``timeout`` seconds, or before the poller stops or removes
    the source. With ``timeout=None`` it waits for as long as that takes. It
    needs a running poller unless the source has no ``fetch``.

    >>> with Poller(battery):  # in real time
    ...     battery.wait_for(lambda level: level > 80.0, timeout=5.0).value
    81.5

    ``wait_for`` can accept a value from before the call, so to wait for what
    a command does, call ``refresh`` first. If that fails, the value from
    before is still stored, so stop there. Give it no ``timeout``, at which it
    would return that value with no error:

    >>> def charge() -> float:
    ...     ...  # send the command
    ...     error = battery.refresh().error
    ...     if error is not None:
    ...         raise error
    ...     return battery.wait_for(lambda level: level > 80.0, timeout=60.0).value
    >>> with Poller(battery):
    ...     charge()
    81.5

    What is computed from the values of sources is a source as well, which
    ``derive`` makes. So are the parts of a value that holds several. To read
    several sources together, call ``snapshot``. To keep past values, for a chart
    or a database, use a ``Collector``. To declare the sources of a kind of device
    on a class, write a ``SourceGroup``.

    Any thread or task can make any of these calls, and one poller at a time
    can run a source. It belongs to its program, so it does not pickle or
    copy.
    """

    # What the log has as its fetches start to fail, and as one works again.
    _FAILS = "source %r has started to fail: %r"
    _RECOVERS = "source %r has recovered. Its failures in a row were %d"

    # A fetch of Fetched comes first, since one of any type would take it too.
    @overload
    def __init__(
        self,
        fetch: Callable[[], Coroutine[Any, Any, Fetched[_T]]],
        *,
        interval: float,
        timeout: float | None = None,
        idle_timeout: float | None = None,
        cooldown: float | None = None,
        fresh_for: float | None = None,
        expires_after: float | None = None,
        name: str | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        fetch: Callable[[], Coroutine[Any, Any, _T]],
        *,
        interval: float,
        timeout: float | None = None,
        idle_timeout: float | None = None,
        cooldown: float | None = None,
        fresh_for: float | None = None,
        expires_after: float | None = None,
        name: str | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        fetch: Callable[[], Fetched[_T]],
        *,
        interval: float,
        timeout: float | None = None,
        idle_timeout: float | None = None,
        cooldown: float | None = None,
        fresh_for: float | None = None,
        expires_after: float | None = None,
        name: str | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        fetch: Callable[[], _T],
        *,
        interval: float,
        timeout: float | None = None,
        idle_timeout: float | None = None,
        cooldown: float | None = None,
        fresh_for: float | None = None,
        expires_after: float | None = None,
        name: str | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        fetch: None = None,
        *,
        interval: None = None,
        timeout: None = None,
        idle_timeout: None = None,
        cooldown: None = None,
        fresh_for: float | None = None,
        expires_after: float | None = None,
        name: str | None = None,
    ) -> None: ...
    def __init__(
        self,
        fetch: Callable[[], Any] | None = None,
        *,
        interval: float | None = None,
        timeout: float | None = None,
        idle_timeout: float | None = None,
        cooldown: float | None = None,
        fresh_for: float | None = None,
        expires_after: float | None = None,
        name: str | None = None,
    ) -> None:
        # None for a source whose values are all pushed.
        self._fetch: Any = fetch
        self._interval = self._timeout = math.inf
        # The interval in nanoseconds, by which to count polls.
        self._every = 1
        # How long with no read it is polled for, in nanoseconds.
        self._idle_after: int | None = None
        # The least time from one fetch to the next, in nanoseconds.
        self._cooldown = 0
        if fetch is None:
            if not interval is timeout is idle_timeout is cooldown is None:
                raise TypeError(
                    "interval, timeout, idle_timeout and cooldown are for a source "
                    "that fetches, and this one has no fetch function. Pass the "
                    "function and not its result, as in "
                    "Source(read_battery, interval=10.0), or leave them out for a "
                    "source whose values are pushed"
                )
        elif not callable(fetch):
            raise TypeError(
                f"fetch must be a function, but was {fetch!r}. Pass the function "
                "and not its result, as in Source(read_battery, interval=10.0)"
            )
        elif interval is None:
            raise TypeError(
                "a source that fetches needs an interval, the seconds from one poll "
                "to the next, as in Source(read_battery, interval=10.0)"
            )
        else:
            self._interval = self._timeout = positive_seconds("interval", interval)
            self._every = max(1, round(self._interval * SECOND))
            if timeout is not None:
                self._timeout = positive_seconds("timeout", timeout)
            if idle_timeout is not None:
                self._idle_after = _nanoseconds(
                    positive_seconds("idle_timeout", idle_timeout)
                )
            if cooldown is not None:
                self._cooldown = round(positive_seconds("cooldown", cooldown) * SECOND)
                if cooldown > interval:
                    raise ValueError(
                        f"cooldown must be at most the interval, {interval!r} s, but "
                        f"was {cooldown!r}. A longer one would keep the polls from "
                        "their rate, so poll less often or let calls fetch sooner"
                    )
        self._fresh_for = 2 * self._interval
        if fresh_for is not None:
            self._fresh_for = positive_seconds("fresh_for", fresh_for, limit=math.inf)
        self._expires_after = math.inf
        if expires_after is not None:
            self._expires_after = positive_seconds("expires_after", expires_after)
        self._gone_after = _nanoseconds(self._expires_after)
        # At what age a reading with each status gets another, in nanoseconds.
        self._changes_after = {
            "fresh": _nanoseconds(min(self._fresh_for, self._expires_after)),
            "stale": self._gone_after,
            "empty": None,
        }
        if name is None:
            name = "pushed" if fetch is None else name_of(fetch)
        self._name = name
        self._is_async = fetch is not None and is_async(fetch)
        self._held = Held(REAL_CLOCK)
        # Held to change what the source holds or who runs it, never to read.
        self._lock = threading.Lock()
        self._poller: object | None = None
        # The name of the group that it is of, which a poller runs whole, and what
        # opens that, if it has to be.
        self._group: str | None = None
        self._connection: Connection | None = None
        # How soon after a fetch that failed the next is, if before the next poll.
        self._retry: float | None = None
        # What fetches it, from when its poller starts until that is to stop.
        self._fetcher: Fetcher | None = None
        # How often a poller has stopped running it.
        self._stops = 0
        # The fetch that runs, even if its poller has stopped since.
        self._running: Fetch | None = None
        # When the next can start, by the clock of what it holds. That stays so
        # when another poller runs it.
        self._cooled = 0
        # Dicts, for their order.
        self._ears: dict[Ear, None] = {}
        self._subscribers: dict[Subscription[_T], None] = {}
        # What calls them, while a poller runs.
        self._caller: Caller | None = None
        # With an idle timeout: when it was last read, by the clock of what it
        # holds, and whether its polls have stopped since.
        self._read_at = 0
        self._asleep = False
        # The streams that are open, which keep it from sleeping.
        self._streams: dict[object, weakref.ref[Updates[_T]]] = {}
        # What is asked of its health. A read of it takes no lock either.
        self._vitals = Vitals(REAL_CLOCK.wall())
        # How long the latest fetch took, in nanoseconds.
        self._took: int | None = None
        # A success would change its state, so it is to be noted. Most do not,
        # and cost a poll nothing.
        self._awaits_success = False
        # What to log once no lock is held: a level, a message and its detail.
        self._unsaid: deque[tuple[int, str, object]] = deque()
        # A thread is logging that, and goes on until there is no more.
        self._reporting = False
        # It fails since its group could not be opened, which is logged once for
        # the group.
        self._muted = False

    @property
    def name(self) -> str:
        """What errors and logs call this source."""
        return self._name

    def latest(self) -> Reading[_T]:
        """Return the stored value as a reading, without waiting."""
        if self._idle_after is not None:
            self._touch()
        return self._read(self._held)

    def get(
        self, *, max_age: float | None = None, timeout: float | None = None
    ) -> Reading[_T]:
        """Return the stored reading if it is recent enough, or fetch one."""
        if _get_running_loop() is not None:
            refuse_to_block("source.get")
        self._check(self.get, max_age, timeout)
        reading = self.latest()
        if not is_recent(reading, max_age):
            with asking(self._roots(), timeout, enough_for(max_age)) as wait:
                if timeout != 0:
                    wait.block()
                    reading = self._peek()
        return reading

    async def get_async(
        self, *, max_age: float | None = None, timeout: float | None = None
    ) -> Reading[_T]:
        """Do as ``get`` does, without blocking the event loop."""
        self._check(self.get_async, max_age, timeout)
        reading = self.latest()
        if not is_recent(reading, max_age):
            with asking(self._roots(), timeout, enough_for(max_age)) as wait:
                if timeout != 0:
                    await wait.pause()
                    reading = self._peek()
        return reading

    def refresh(self, *, timeout: float | None = None) -> Reading[_T]:
        """Fetch now, and return the reading that comes of it."""
        if _get_running_loop() is not None:
            refuse_to_block("source.refresh")
        self._check(self.refresh, None, timeout)
        reading = self._peek()
        with asking(self._roots(), timeout) as wait:
            if timeout != 0:
                wait.block()
                reading = self._peek()
        return reading

    async def refresh_async(self, *, timeout: float | None = None) -> Reading[_T]:
        """Do as ``refresh`` does, without blocking the event loop."""
        self._check(self.refresh_async, None, timeout)
        reading = self._peek()
        with asking(self._roots(), timeout) as wait:
            if timeout != 0:
                await wait.pause()
                reading = self._peek()
        return reading

    def wait_for(
        self, predicate: Callable[[_T], object], *, timeout: float | None
    ) -> Reading[_T]:
        """Return the first reading whose value satisfies the predicate."""
        if _get_running_loop() is not None:
            refuse_to_block("source.wait_for")
        self._check(self.wait_for, None, timeout)
        with self._watching(predicate, timeout) as (wait, first):
            while (reading := first()) is None:
                if not wait.block():
                    raise self._too_late(timeout)
            return reading

    async def wait_for_async(
        self, predicate: Callable[[_T], object], *, timeout: float | None
    ) -> Reading[_T]:
        """Do as ``wait_for`` does, without blocking the event loop."""
        self._check(self.wait_for_async, None, timeout)
        with self._watching(predicate, timeout) as (wait, first):
            while (reading := first()) is None:
                if not await wait.pause():
                    raise self._too_late(timeout)
            return reading

    def push(
        self, value: _T, *, at: datetime | None = None, age: float | None = None
    ) -> None:
        """Store a value that arrived unasked as the new reading."""
        if isinstance(value, Fetched):
            raise TypeError(
                f"source {self._name!r} was pushed a Fetched, which is for a fetch to "
                f"return. Push the value with its age, as in source.push(value, "
                f"age={value.age!r})"
            )
        if inspect.isawaitable(value):
            if inspect.iscoroutine(value):
                value.close()
            raise TypeError(
                f"source {self._name!r} was pushed an awaitable, {value!r}, which "
                "is not a value yet. Push what comes of it, as in "
                "source.push(await client.read())"
            )
        since = None
        if at is not None:
            if age is not None:
                raise TypeError(
                    "push takes at or age, and was given both. Pass at for a time "
                    "that this machine noted, and age for one that another did"
                )
            at = in_utc(at)
        elif age is not None:
            since = round(check_age(age) * SECOND)
        with self._lock:
            held = self._held
            clock = held.clock
            now, wall = clock.now(), clock.wall()
            number = held.number + 1
            order: Order = (now, number)
            floor: float = now
            arrived = now
            if since is not None:
                arrived -= since
                at = wall - timedelta(microseconds=since // 1000)
                if since > 0:
                    order = (arrived, -1)
                if arrived < held.floor - MARGIN:
                    return
                floor = held.floor
            elif at is None or at >= wall:
                at = wall
            else:
                arrived -= (wall - at) // _MICROSECOND * 1000
                order = (arrived, -1)
                floor = max(held.floor, arrived)
                # Unless that is far from true by the other clock, which means
                # that the system's was set back.
                late = held.arrived + SECOND
                if held.at is not None and at < held.at and arrived < late:
                    return
            if self._gone_after is not None and now - arrived >= self._gone_after:
                return
            # The error of a fetch that began since then is still news.
            error = held.error if order < held.order else None
            order = max(order, held.order)
            held = Held(
                clock,
                value,
                at,
                arrived,
                error,
                order,
                number,
                held.news + 1,
                floor,
                came_stale=(now - arrived) / SECOND >= self._fresh_for,
            )
            if self._awaits_success and error is None:
                self._note(held)
            self._change(held, PUSHED)
        if self._unsaid:
            self._report()

    def updates(self, *, changed: bool = False) -> Updates[_T]:
        """Return an async iterator over the readings, from the stored one."""
        self._check(self.updates, None, None)
        return Updates(self, changed)

    def subscribe(
        self, callback: Callable[[Reading[_T]], object], *, changed: bool = False
    ) -> Subscription[_T]:
        """Call back with each reading, from the stored one, until closed."""
        if not callable(callback):
            raise TypeError(
                f"callback must be a function of a reading, but was {callback!r}. "
                "Pass one, as in source.subscribe(lambda reading: print(reading))"
            )
        if is_async(callback):
            raise TypeError(
                f"callback is an async function, {callback!r}, and is called with "
                "nothing to await it. Use `async for reading in source.updates()`"
            )
        subscription = Subscription(self, callback, changed)
        self._tune_in()
        with self._lock:
            self._subscribers[subscription] = None
            held = self._holds()
            if held.news:
                self._publish([subscription], held)
        self._touch()
        return subscription

    def health(self) -> SourceHealth:
        """Return how the source is doing, which is no read of it."""
        vitals, took = self._vitals, self._took
        return SourceHealth(
            state=vitals.state,
            since=vitals.since,
            consecutive_failures=self._failures(vitals),
            last_error=vitals.last_error,
            last_duration=None if took is None else took / SECOND,
        )

    @contextmanager
    def _watching(
        self, predicate: Callable[[_T], object], timeout: float | None
    ) -> Iterator[tuple[Wait, Callable[[], Reading[_T] | None]]]:
        """Give a wait for new values, and what tests the next that came."""
        if not callable(predicate):
            raise TypeError(
                f"predicate must be a function of the value, but was {predicate!r}. "
                "Pass one, as in source.wait_for(lambda t: t > 30.0, timeout=60.0)"
            )
        news: deque[Held] = deque()
        count = 0
        coming = True

        def hear(ended: object) -> bool:
            nonlocal coming, count
            held = self._holds()
            if ended is None:
                coming = False
            elif held.number == count:
                return False  # The fetch gave no value, or an older one.
            else:
                count = held.number
                if self._comes_stale(held):
                    return False
                news.append(held)
            wait.wake()
            return ended is None

        def first() -> Reading[_T] | None:
            """Return the next reading that came, if it will do."""
            stopped = not coming
            held = news.popleft() if news else None
            if held is not None:
                reading = self._read(held)
                if reading.status != "empty" and _is_true(
                    wait.run(functools.partial(predicate, reading.value))
                ):
                    reading = self._read(held)
                    # The predicate can be slow, and the value have expired by now.
                    if reading.status != "empty":
                        return reading
            if stopped and not news:
                raise TimeoutError(
                    f"no value of source {self._name!r} satisfied the predicate, "
                    f"{self._why_none_comes()}. Wait while a poller runs it, as inside "
                    "the block of `with Poller(source):`"
                )
            # Asked between values too, since a predicate can be slower than they
            # come, and a wait would then never begin.
            if wait.over:
                raise self._too_late(timeout)
            if news:
                wait.wake()
            return None

        # All within the wait, outside of which a manual clock moves on.
        with Wait(self._holds().clock, timeout) as wait:
            self._tune_in()
            try:
                with self._lock:
                    held = self._holds()
                    count = held.number
                    if self._offer(held).status == "fresh":
                        news.append(held)
                    if self._is_run():
                        self._ears[hear] = None
                    else:
                        coming = False
                self._touch()
                yield wait, first
            finally:
                self._ignore(hear)

    def _why_none_comes(self) -> str:
        if self._fetch is None:
            return "before its poller stopped or removed it"
        return "and none will come, since no poller is running it"

    def _too_late(self, timeout: float | None) -> TimeoutError:
        held = self._holds()
        reading = self._read(held)
        why = (
            reading._why
            if reading.status == "empty"
            else f"the last value was {reading.age:.1f} s old"
        )
        late = self._came_stale(held)
        if reading.status == "stale" and late is not None:
            which = "the source" if late is self else f"source {late._name!r}"
            why = (
                f"values that come stale do not count, and the last was "
                f"{reading.age:.1f} s old. Give {which} a fresh_for with room for "
                f"the age that its values come with. It is {late._fresh_for} s"
            )
        error = TimeoutError(
            f"no value of source {self._name!r} satisfied the predicate within "
            f"{timeout} s: {why}"
        )
        error.__cause__ = reading.error
        return error

    def _check(
        self, call: Callable[..., Any], max_age: float | None, timeout: float | None
    ) -> None:
        """Refuse a call that cannot mean what it says."""
        if max_age is not None:
            check_max_age(max_age)
        if timeout is not None:
            check_timeout(timeout)
        here = fetch_here.get()
        if here is None or not here.running:
            return
        for root in self._roots():
            connection = root._connection
            if connection is None or root._fetch is None:
                continue
            if here.source is connection.door:
                raise RuntimeError(
                    f"the open of group {connection.name!r} called {call.__name__} on "
                    f"source {self._name!r}, which is fetched once the group is open, "
                    "and would wait for itself to end. Ask the client itself there"
                )
        if here.source in self._roots():
            which = (
                "its own source,"
                if here.source is self
                else f"source {self._name!r}, which is computed from that,"
            )
            raise RuntimeError(
                f"the fetch of source {here.source.name!r} called {call.__name__} on "
                f"{which} and would wait for itself to end. Read the last value "
                "with source.latest()"
            )

    def _enough(self, max_age: float | None) -> Callable[[], bool]:
        """Give what says whether ``get``, called now, can take what is held."""
        if max_age is None:
            return lambda: self._peek().status == "fresh"
        # What comes after the call is new enough, however long the call waits.
        oldest = self._held.clock.now() - max_age * SECOND

        def enough() -> bool:
            held = self._held
            return held.arrived >= oldest and not self._is_empty(held)

        return enough

    def _peek(self) -> Reading[_T]:
        """Do as ``latest`` does, but for that it is no use of the source."""
        return self._read(self._held)

    # What a source that is derived from others does in its own way.

    def _roots(self) -> tuple[Source[Any], ...]:
        """Return the sources that are fetched or pushed for this one."""
        return (self,)

    def _holds(self) -> Held:
        """Return what there is to read now."""
        return self._held

    def _offer(self, held: Held) -> Reading[_T] | Later[_T]:
        """Return a reading, or what computes it where no lock is held."""
        return self._read(held)

    def _obtained(self, held: Held) -> int:
        """Return when the value was obtained, by the clock of what is held."""
        return held.arrived

    def _comes_stale(self, held: Held) -> bool:
        """Return whether the value is not fresh, now that it comes."""
        return held.came_stale

    def _came_stale(self, held: Held) -> Source[Any] | None:
        """Return the root whose value was stale as it came, if one was."""
        return self if held.came_stale else None

    def _leaves_out(self, last: Reading[_T] | None, new: Reading[_T]) -> bool:
        """Return whether a reading is no news to who was given the last."""
        return False

    def _tune_in(self) -> None:
        """Begin to hear of changes. The caller holds no lock."""

    def _tune_out(self) -> None:
        """Undo one ``_tune_in``. The caller holds no lock."""

    def _is_run(self) -> bool:
        """Return whether a poller runs all that has to be fetched for it."""
        for root in self._roots():
            if root._fetch is not None and root._fetcher is None:
                return False
        return True

    def _touch(self) -> None:
        """Note that the source is of use now, and wake it if it is asleep."""
        if self._idle_after is None:
            return
        here = fetch_here.get()
        if here is not None and here.source is self and here.running:
            # Its own fetch would keep it awake for good.
            return
        now = self._held.clock.now()
        # A source whose time is about to run out may be falling asleep.
        if 2 * (now - self._read_at) < self._idle_after and not self._asleep:
            self._read_at = now
            return
        with self._lock:
            self._read_at = now
            fetcher = self._fetcher
        if self._asleep and fetcher is not None:
            fetcher.wake(self)

    def _is_wanted(self, due: float) -> bool:
        """Return whether to make a poll that is due then, by the source's clock."""
        if self._idle_after is None or self._ears or self._subscribers or self._streams:
            return True
        return due - self._read_at < self._idle_after

    def _read(self, held: Held, now: int | None = None) -> Reading[_T]:
        """Return a reading of what is held, as of now by its clock."""
        if held.at is None:
            return empty_reading(held.error, self._why_empty(held))
        if now is None:
            now = held.clock.now()
        age = max(0, now - held.arrived) / SECOND
        if age >= self._expires_after:
            # Let go of it now, or at a later read if the lock is taken, which it
            # may be by this very thread.
            if self._lock.acquire(blocking=False):
                try:
                    self._expire()
                finally:
                    self._lock.release()
            return empty_reading(held.error, self._why_empty(held))
        return Reading(
            held.value,
            at=held.at,
            age=age,
            status="fresh" if age < self._fresh_for else "stale",
            error=held.error,
        )

    def _is_empty(self, held: Held) -> bool:
        """Return whether there is no value, or one that is too old."""
        if held.at is None:
            return True
        gone = self._gone_after
        return gone is not None and held.clock.now() - held.arrived >= gone

    def _expire(self) -> None:
        """Let go of a value that is too old. The caller holds the lock."""
        if self._gone_after is not None and self._is_empty(self._held):
            self._held = self._held._replace(value=None, at=None)

    def _changes_at(self, held: Held, status: str) -> int | None:
        """Return when a reading's status will be another, by its clock."""
        age = self._changes_after[status]
        return None if age is None else held.arrived + age

    def _why_empty(self, held: Held) -> str:
        if held.number > 0:
            if self._fetch is None:
                hint = "Give it a new one with source.push(value)"
            elif self._poller is None:
                hint = "Run a poller to fetch a new one, with `with Poller(source):`"
            elif held.error is None:
                hint = "Wait for the next fetch, or ask for one with source.refresh()"
            else:
                hint = "The reading's error says why the last fetch gave no new one"
            return (
                f"the last value of source {self._name!r} has expired, at an age of "
                f"{self._expires_after} s. {hint}"
            )
        if self._fetch is None:
            return (
                f"nothing has been pushed to source {self._name!r} yet. "
                "Give it a value with source.push(value)"
            )
        if self._poller is None:
            return (
                f"no poller is running source {self._name!r}. "
                "Run one with `with Poller(source):`"
            )
        if self._connection is not None and not self._connection.is_open:
            why = "has not opened yet" if held.error is None else "could not be opened"
            return (
                f"nothing has been fetched for source {self._name!r}, since its group "
                f"{why}"
            )
        if held.error is None:
            return f"the first fetch of source {self._name!r} has not finished"
        return f"no fetch of source {self._name!r} has succeeded yet"

    def __repr__(self) -> str:
        how = "pushed" if self._fetch is None else f"every {self._interval} s"
        return f"<Source {self._name!r}, {how}, {self._peek().status}>"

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
            later = ahead(clock, of=held.clock)
            self._cooled += later
            self._held = held._replace(
                clock=clock,
                arrived=held.arrived + later,
                order=(held.order[0] + later, held.order[1]),
                floor=held.floor + later,
            )
            # What waits for the value to turn stale does so by its clock.
            self._tell(clock)

    def _release(self) -> None:
        with self._lock:
            self._poller = None

    def _attach(self, caller: Caller) -> None:
        """Call back from now on, first with the readings that wait for that."""
        with self._lock:
            self._caller = caller
            self._call_from(caller)
            self._tell(caller)

    def _call_from(self, caller: Caller) -> None:
        """Have another caller call back. The source's lock is held."""
        for subscription in self._subscribers:
            subscription._move(caller)
        self._notice_change(caller)

    def _detach(self) -> None:
        with self._lock:
            self._caller = None
            self._tell(self)

    def _change(self, held: Held, came_of: object) -> None:
        """Store what came of a fetch, or of a push. The caller holds the lock."""
        is_news = held is not self._held
        self._held = held
        self._expire()
        if is_news and self._subscribers:
            self._publish(self._subscribers, self._held)
        # After that, since a source that is computed from it tells its own.
        if self._ears:
            self._tell(came_of)

    def _publish(self, subscriptions: Iterable[Subscription[_T]], held: Held) -> None:
        """Give subscriptions what is held. The caller holds the lock."""
        reading = self._offer(held)
        if reading.status == "empty":
            self._expire()
        for subscription in subscriptions:
            subscription._put(reading, held.news, self._caller)
        due = self._changes_at(held, reading.status)
        if due is not None and self._caller is not None:
            self._caller.expect(self, due)

    def _look(self, caller: Caller) -> None:
        """Tell the subscriptions if the value has turned stale, or expired."""
        with self._lock:
            if self._caller is caller:
                self._notice_change(caller)

    def _notice_change(self, caller: Caller) -> None:
        if not self._subscribers:
            return
        held = self._holds()
        status = self._offer(held).status
        behind = [each for each in self._subscribers if each._status != status]
        if behind:
            self._publish(behind, held)
        else:
            due = self._changes_at(held, status)
            if due is not None:
                caller.expect(self, due)

    def _join(self, fetcher: Fetcher, stuck: int | None = None) -> None:
        """Begin to be run by a poller. The caller holds the lock."""
        self._fetcher = fetcher
        self._note(self._held, stuck)

    def _report(self) -> None:
        """Log that it has started to fail, or recovered, if it has.

        The caller holds no lock, since a log can have handlers of any kind. One
        thread at a time does this, or a recovery could be logged before the
        failure. A handler that raises must not end the thread that polls.
        """
        with self._lock:
            if self._reporting:
                return
            self._reporting = True
        try:
            while True:
                with self._lock:
                    if not self._unsaid:
                        self._reporting = False
                        return
                    level, message, detail = self._unsaid.popleft()
                with suppress(Exception):
                    log.log(level, message, self._name, detail)
        except BaseException:
            # Ctrl-C, on the program's own thread.
            self._reporting = False
            raise

    def _took_too_long(self, fetch: Fetch) -> TimeoutError:
        """Return the error of a fetch whose time is up."""
        return TimeoutError(
            f"the fetch of source {self._name!r} took longer than its timeout of "
            f"{self._timeout} s"
        )

    def _fail_to_open(self, error: BaseException, began: int, door: object) -> None:
        """Hold the error for which its group could not be opened since then."""
        with self._lock:
            held = self._held
            if held.order[0] > began:
                # What was pushed meanwhile is newer.
                return
            order = max(held.order, (began, held.number))
            held = held._replace(error=error, order=order, news=held.news + 1)
            self._note(held, error=error, of_group=True)
            self._change(held, door)

    def _has_opened(self, door: object) -> None:
        """Hold that error no longer, since nothing else would end it."""
        with self._lock:
            if self._held.error is not None:
                held = self._held._replace(error=None, news=self._held.news + 1)
                self._note(held)
                self._change(held, door)

    def _part(self) -> None:
        """Release every call that waits, because the poller is to stop."""
        with self._lock:
            if self._fetcher is not None:
                self._fetcher = None
                self._stops += 1
                self._asleep = False
                self._streams.clear()
                self._note(self._held)
                self._tell(None)

    def _sleep(self, asleep: bool) -> None:
        """Note whether its polls have stopped. The caller holds the lock."""
        self._asleep = asleep
        self._note(self._held)

    def _state(self, held: Held) -> _State:
        """Return the state that it is in if this is what it holds."""
        if self._fetcher is None:
            return "stopped"
        if self._asleep:
            return "idle"
        if held.error is not None:
            return "failing"
        return "ok" if held.number > 0 else "starting"

    def _failures(self, vitals: Vitals, ago: int = 0) -> int:
        """Return how many fetches have failed in a row, polls missed included.

        That is of the polls due by now, or by so many nanoseconds ago.
        """
        if vitals.stuck is None:
            return vitals.failures
        since = self._held.clock.now() - ago - vitals.stuck
        return vitals.failures + max(0, since // self._every)

    def _note(
        self,
        held: Held,
        stuck: int | None = None,
        error: BaseException | None = None,
        of_group: bool = False,
    ) -> None:
        """Note how the source is doing, now that it holds this.

        With an error, a fetch has failed, or an attempt to open its group. The
        caller holds the lock.
        """
        was, state = self._vitals, self._state(held)
        # It holds an error for as long as its fetches fail. One that a push has
        # made old news is not held, and does not count.
        fails, failures = held.error is not None, self._failures(was)
        if of_group:
            self._muted = self._muted or failures == 0
        elif fails and (failures == 0 or (self._muted and error is not None)):
            self._unsaid.append((logging.WARNING, self._FAILS, error))
            self._muted = False
        elif failures > 0 and not fails:
            if not self._muted:
                self._unsaid.append((logging.INFO, self._RECOVERS, failures))
            self._muted = False
        self._vitals = Vitals(
            was.since if state == was.state else held.clock.wall(),
            state,
            failures + (error is not None) if fails else 0,
            was.last_error if error is None else error,
            stuck if fails else None,
        )
        self._awaits_success = fails or state == "starting"

    def _listen(self, ear: Ear) -> None:
        with self._lock:
            self._ears[ear] = None

    def _ignore(self, ear: Ear) -> None:
        with self._lock:
            self._ears.pop(ear, None)
            self._leave()

    def _leave(self) -> None:
        """Count the time with no read from now, since something let go of it."""
        if self._idle_after is not None:
            self._read_at = self._held.clock.now()

    def _tell(self, ended: object) -> None:
        for ear in [ear for ear in self._ears if ear(ended)]:
            del self._ears[ear]


@contextmanager
def asking(
    roots: Sequence[Source[Any]],
    timeout: float | None,
    enough: Callable[[Source[Any]], Callable[[], bool]] | None = None,
) -> Iterator[Wait]:
    """Ask for a fetch of each of these, and give the wait for the last to end.

    None of them is derived. ``enough`` gives what one can have that needs no
    fetch.
    """
    ears: list[tuple[Source[Any], Ear | None]] = []
    with Wait(clock_of(roots), timeout) as wait:
        left: set[Share] = set()
        wakers: list[Waker] = (
            [wait] if len(roots) == 1 else [Share(wait, left) for _ in roots]
        )
        try:
            for root, waker in zip(roots, wakers, strict=True):
                fetcher = root._fetcher
                will_do = None if enough is None else enough(root)
                ear = None if fetcher is None else fetcher.ask(root, waker, will_do)
                ears.append((root, ear))
                if ear is None:
                    waker.wake()
            yield wait
        finally:
            for root, ear in ears:
                if ear is None:
                    root._touch()
                else:
                    root._ignore(ear)


def enough_for(max_age: float | None) -> Callable[[Source[Any]], Callable[[], bool]]:
    """Give what ``asking`` needs, for a value of this age or a fresh one."""
    return lambda root: root._enough(max_age)


def clock_of(roots: Sequence[Source[Any]]) -> Clock:
    """Return the clock to wait by: that of the first which a poller runs."""
    for root in roots:
        if root._caller is not None:
            return root._held.clock
    return roots[0]._held.clock


def positive_seconds(name: str, value: float, limit: float = 1e9) -> float:
    check_seconds(name, value)
    if not 0 < value <= limit:
        most = "" if limit == math.inf else f" and at most {limit:.0e}"
        raise ValueError(
            f"{name} must be more than 0 seconds{most}, but was {value!r}. "
            f"It is in seconds, as in {name}=2.0"
        )
    return float(value)


def _nanoseconds(seconds: float) -> int | None:
    """Return the first whole age, in seconds, that is not less than this."""
    if seconds == math.inf:
        return None
    first = math.ceil(Fraction(seconds) * SECOND)
    # Most decimals are a little more or less than they say.
    return first - 1 if (first - 1) / SECOND >= seconds else first


def _is_true(answer: object) -> bool:
    if inspect.isawaitable(answer):
        if inspect.iscoroutine(answer):
            answer.close()
        raise TypeError(
            f"the predicate returned an awaitable, {answer!r}, which is always true. "
            "Pass a plain function that returns a bool"
        )
    return bool(answer)


def is_recent(reading: Reading[Any], max_age: float | None) -> bool:
    if max_age is None:
        return reading.status == "fresh"
    return reading.status != "empty" and reading.age <= max_age


def name_of(fetch: Callable[..., Any]) -> str:
    fetch = _unbound(fetch)
    return getattr(fetch, "__name__", type(fetch).__name__)


def _unbound(fetch: Callable[..., Any]) -> Callable[..., Any]:
    while isinstance(fetch, functools.partial):
        fetch = fetch.func
    return fetch


def is_async(fetch: Callable[..., Any]) -> bool:
    """Return whether calling it gives a coroutine."""
    fetch = _unbound(fetch)
    # An object can be called as an async def too, by its class's method.
    return inspect.iscoroutinefunction(fetch) or inspect.iscoroutinefunction(
        type(fetch).__call__
    )
