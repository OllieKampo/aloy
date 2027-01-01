"""The public snapshot: several sources read together."""

from __future__ import annotations

from asyncio import _get_running_loop
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, final

from aloy.polling._derive import View
from aloy.polling._reading import EmptyReadingError, Reading
from aloy.polling._source import Source, asking, enough_for, is_recent
from aloy.polling._waits import check_max_age, check_timeout, refuse_to_block


@final
class Snapshot(Mapping[Source[Any], Reading[Any]]):
    """Readings of several sources, each looked up by its source.

    ``snapshot(...)`` returns one. It is fixed when it is handed out.

    >>> from aloy.polling import ManualClock, Poller, Source, snapshot
    >>> battery = Source(lambda: 81.5, name="battery", interval=10.0)
    >>> pose: Source[str] = Source(name="pose")
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(battery, pose, clock=clock):
    ...     clock.advance(4.0)
    ...     pose.push("at the dock")
    ...     clock.advance(1.0)
    ...     snap = snapshot(battery, pose)
    >>> snap[battery].value, snap[pose].value
    (81.5, 'at the dock')
    >>> snap.oldest_age, snap.skew
    (5.0, 4.0)

    - ``snap[source]``: the reading of that source, or ``KeyError`` if it was
      not asked for. O(1).
    - ``oldest_age``: the age of the oldest value, in seconds. O(n) for n
      sources.
    - ``skew``: how far apart they are, which is the oldest age less the
      newest. It is 0 for the parts of one message. O(n).

    Both are of all the readings, so they raise ``EmptyReadingError`` while any
    of them is empty. The others can still be looked up.

    It is a mapping from each source to its reading, in the order in which they
    were given. So ``items()``, ``values()``, ``len`` and ``in`` work as they do
    for a dict, and iteration gives the sources.

    ``snapshot`` makes these, and a test makes its own from a dict of readings.
    Two are equal if they have equal readings of the same sources. It does not
    hash. Nor does it pickle or copy, since a source does not: send
    ``list(snap.values())``. It can be shared between threads.
    """

    __slots__ = ("_readings",)

    _readings: dict[Source[Any], Reading[Any]]

    def __init__(self, readings: Mapping[Source[Any], Reading[Any]]) -> None:
        if not isinstance(readings, Mapping):
            raise _wrong(repr(readings))
        self._readings = dict(readings)
        for source, reading in self._readings.items():
            if not isinstance(source, Source) or not isinstance(reading, Reading):
                raise _wrong(f"{source!r}: {reading!r}")

    def __getitem__[T](self, source: Source[T]) -> Reading[T]:
        """Return the reading of a source."""
        try:
            return self._readings[source]
        except KeyError:
            pass
        names = ", ".join([repr(each._name) for each in self._readings]) or "none"
        if isinstance(source, Source):
            why = (
                f"source {source._name!r} is not in this snapshot, which has {names}. "
                "Pass it to snapshot too"
            )
        else:
            why = (
                f"{source!r} is not a source, and readings are looked up by theirs, "
                f"as in snap[pose]. This snapshot has {names}"
            )
        raise KeyError(why)

    def __iter__(self) -> Iterator[Source[Any]]:
        return iter(self._readings)

    def __len__(self) -> int:
        return len(self._readings)

    @property
    def oldest_age(self) -> float:
        """The age of the oldest value in seconds, or ``EmptyReadingError``."""
        return max(self._ages("oldest_age"))

    @property
    def skew(self) -> float:
        """The oldest age less the newest, or ``EmptyReadingError``."""
        ages = self._ages("skew")
        return max(ages) - min(ages)

    def _ages(self, member: str) -> list[float]:
        empty = [
            (source, reading)
            for source, reading in self._readings.items()
            if reading._status == "empty"
        ]
        if empty:
            names = ", ".join([repr(source._name) for source, _ in empty])
            first = empty[0][1]
            error = EmptyReadingError(
                f"this snapshot has no {member}, since it has no value of {names}: "
                f"{first._why}. Check the status of each reading first"
            )
            error.__cause__ = first._error
            raise error
        if not self._readings:
            raise EmptyReadingError(
                f"this snapshot has no {member}, since it is of no sources. "
                "Check len(snap) first"
            )
        return [reading._age for reading in self._readings.values()]

    def __repr__(self) -> str:
        each = [f"{source._name!r}: {self[source]!r}" for source in self]
        return f"<Snapshot of {', '.join(each) or 'no sources'}>"

    def __reduce__(self) -> str:
        raise TypeError(
            "a Snapshot cannot be pickled or copied, since it is looked up by "
            "source. Send its readings, as in list(snap.values())"
        )


def _wrong(given: str) -> TypeError:
    return TypeError(
        f"a Snapshot is made of a dict with a Reading for each Source, but was given "
        f"{given}. To read sources together, call snapshot(pose, battery)"
    )


def snapshot(
    *sources: Source[Any],
    max_age: float | None = None,
    timeout: float | None = None,
) -> Snapshot:
    """Read several sources together, and fetch what is too old if asked to.

    Use it where an answer is made of several values: it says how old the
    oldest is, and how far apart they are.

    >>> from aloy.polling import ManualClock, Poller, Source, snapshot
    >>> battery = Source(lambda: 81.5, name="battery", interval=10.0)
    >>> pose = Source(lambda: "at the dock", name="pose", interval=1.0)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(battery, pose, clock=clock):
    ...     clock.advance(4.5)
    ...     stored = snapshot(pose, battery)
    ...     recent = snapshot(pose, battery, max_age=1.0)
    >>> stored[battery].age, stored[pose].age
    (4.5, 0.5)
    >>> recent[battery].age, recent[pose].age
    (0.0, 0.5)

    With no ``max_age`` it takes what the sources hold and never waits, as
    ``latest`` does. It can be called anywhere, on an event loop too.

    With a ``max_age``, in seconds, it fetches each source whose value is older,
    all at once, and waits for the last of them to end, as ``source.get`` does
    for one. ``timeout`` is the longest that it waits, in seconds. Once that
    has passed, or a fetch fails, the reading is the stored one, which says how
    old it is and what went wrong. What was recent enough at the call grows older
    while the rest is fetched, so look at ``oldest_age`` where that matters. On an
    event loop, use ``snapshot_async``. A ``timeout`` with no ``max_age`` raises
    ``TypeError``, since there is nothing to wait for.

    All ages are as of one moment, and what the sources hold is looked at once.
    So two that are derived from parts of one message never mix it with the
    next. Two that are fetched or pushed each on its own are only as close as
    ``skew`` says.

    Each source counts as read, for its ``idle_timeout``. One that is given
    twice is read once. With no sources the snapshot is empty, as for devices
    that are yet to connect. Any thread can call it. It costs O(n) for n sources
    and those that they are derived from, and then what it waits for.
    """
    view = _view(sources)
    if max_age is None:
        if timeout is not None:
            raise TypeError(
                "timeout is how long to wait for a fetch, and with no max_age "
                "snapshot fetches nothing. Pass the oldest that will do too, as in "
                "snapshot(pose, battery, max_age=1.0, timeout=0.5)"
            )
        view.touch()
        return _take(sources, view)
    if _get_running_loop() is not None:
        refuse_to_block("snapshot")
    old = _old(snapshot, sources, view, max_age, timeout)
    if not old:
        return _take(sources, view)
    with asking(old, timeout, enough_for(max_age)) as wait:
        if timeout != 0:
            wait.block()
        return _take(sources, view)


async def snapshot_async(
    *sources: Source[Any], max_age: float, timeout: float | None = None
) -> Snapshot:
    """Do as ``snapshot`` does with a ``max_age``, without blocking the event loop.

    >>> import asyncio
    >>> from aloy.polling import Poller, Source, snapshot_async
    >>> async def read_battery() -> float:
    ...     return 81.5  # ask the robot
    >>> battery = Source(read_battery, interval=10.0)
    >>> async def main() -> float:
    ...     async with Poller(battery):
    ...         snap = await snapshot_async(battery, max_age=1.0, timeout=5.0)
    ...         return snap[battery].value
    >>> asyncio.run(main())
    81.5

    It needs a ``max_age``, since without one nothing is waited for: call
    ``snapshot`` for what is stored, which never blocks. The fetches go on if
    the task is cancelled, for others who wait for them. It costs what
    ``snapshot`` does.
    """
    view = _view(sources)
    old = _old(snapshot_async, sources, view, max_age, timeout)
    if not old:
        return _take(sources, view)
    with asking(old, timeout, enough_for(max_age)) as wait:
        if timeout != 0:
            await wait.pause()
        return _take(sources, view)


def _view(sources: Sequence[Source[Any]]) -> View:
    for source in sources:
        if not isinstance(source, Source):
            raise TypeError(
                f"snapshot takes Source objects, but was given {source!r}. Pass each "
                "on its own, as in snapshot(pose, battery) or snapshot(*sources)"
            )
    return View(sources)


def _take(sources: Sequence[Source[Any]], view: View) -> Snapshot:
    """Read what all of the sources hold now."""
    helds = view.holds()
    numbers = [held.number for held in helds]
    readings = view.compute(numbers, view.at(helds))
    snap = object.__new__(Snapshot)
    snap._readings = dict(zip(sources, readings, strict=True))
    return snap


def _old(
    call: Callable[..., Any],
    sources: Sequence[Source[Any]],
    view: View,
    max_age: float,
    timeout: float | None,
) -> list[Source[Any]]:
    """Return what has to be fetched, after noting that all is of use."""
    # Here too, since there may be no sources.
    check_max_age(max_age)
    if timeout is not None:
        check_timeout(timeout)
    for source in sources:
        source._check(call, max_age, timeout)
    view.touch()
    return [
        root
        for root, reading in zip(view.roots, view.at(view.holds()), strict=True)
        if not is_recent(reading, max_age)
    ]
