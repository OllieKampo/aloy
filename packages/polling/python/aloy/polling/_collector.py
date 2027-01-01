"""The public Collector: a window of a source's past values."""

from __future__ import annotations

import logging
import operator
import sys
import weakref
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from types import TracebackType
from typing import Any, Generic, NamedTuple, Self, TypeVar, final

from aloy.polling._callbacks import BACKLOG, Caller, Later, is_for_the_program
from aloy.polling._clock import SECOND, Clock, ahead
from aloy.polling._reading import Reading, differs
from aloy.polling._source import Source, positive_seconds

log = logging.getLogger("aloy.polling")

# Not `class Collector[T]`, for the reason that _reading.py gives.
_T = TypeVar("_T")


class Entry(NamedTuple):
    """A value that has come."""

    # How many had come to the source by then.
    number: int
    # When it was obtained, by the clock of the window.
    obtained: int
    # Or what computes that.
    reading: Any


@final
class Collector(Generic[_T]):  # noqa: UP046
    """Keeps a window of a source's past values, limited by count, by age or both.

    Use it for a chart, an average over the last minutes, or to store values in
    batches.

    >>> from aloy.polling import Collector, ManualClock, Poller, Source
    >>> levels = iter([81.5, 81.5, 81.0, 80.5])
    >>> battery = Source(lambda: next(levels), name="battery", interval=10.0)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(battery, clock=clock):
    ...     with Collector(battery, max_len=1000, max_age=25.0) as history:
    ...         clock.advance(20.0)
    ...         print([reading.value for reading in history.readings()])
    ...         clock.advance(10.0)
    ...         print([reading.value for reading in history.readings()])
    [81.5, 81.5, 81.0]
    [81.5, 81.0, 80.5]

    It starts with the value that the source holds, if there is one, and has each
    that comes after as soon as the source does. There is one reading for each
    value, with the age and status that it came with. ``reading.at`` is when it
    was obtained. A fetch that fails adds nothing, and neither does a value that
    turns stale. For those, use ``source.subscribe`` or a poller's ``on_fetch``.

    - ``max_len``: how many values it keeps. The oldest makes way for the next.
    - ``max_age``: how old a value may be, in seconds, as for ``source.get``. It
      holds whenever you look, so the window of a source that has gone quiet
      empties. At least one of the two is required, or the window would never
      stop growing.
    - ``changed=True``: leave out a value that is equal to the one before it.

    What it does:

    - ``readings()``: the window as a new list, in the order in which the values
      came. O(n) for n values.
    - ``drain()``: the same, and the window is then empty. No value is in two
      batches, and none is missing but those that a limit dropped, so drain it
      before one does. O(n).
    - ``close()``: collect no more. The window stays, so it can be drained a last
      time. Leaving its ``with`` block closes it, in a coroutine too. Until then
      it goes on, whether or not it is kept, and keeps its source awake, whatever
      the ``idle_timeout``.

    To collect a value costs O(1). That of a source made with ``derive`` is
    computed for each collector, and with ``changed=True`` each is compared. A
    poller does so in turn with its callbacks, or ``readings`` and ``drain`` do if
    they are called first. Where no poller runs, look at the window now and then:
    1,000 values can wait for that, or all that the limits allow if those are
    more, and a derived one keeps all that it is computed from until it is done.
    A warning is logged if ``changed`` has missed some.

    Any thread or task can call it. It belongs to its source, so it does not
    pickle or copy: send its readings.
    """

    # The source's lock guards all of it. The source tells it of each change, as
    # it does a call that waits.

    def __init__(
        self,
        source: Source[_T],
        *,
        max_len: int | None = None,
        max_age: float | None = None,
        changed: bool = False,
    ) -> None:
        if not isinstance(source, Source):
            raise TypeError(
                f"a Collector takes a Source, but was given {source!r}. Pass the "
                "source and not its value, as in Collector(battery, max_len=1000)"
            )
        if max_len is None and max_age is None:
            raise TypeError(
                "a Collector needs max_len, max_age or both, since it would take "
                "ever more memory without. Pass how many values to keep, or for how "
                "many seconds, as in Collector(battery, max_len=1000, max_age=600.0)"
            )
        if max_len is not None:
            max_len = _count(max_len)
        self._max_age: int | None = None
        if max_age is not None:
            self._max_age = round(positive_seconds("max_age", max_age) * SECOND)
        self._source = source
        self._changed = changed
        self._window: deque[Entry] = deque(maxlen=max_len)
        # What has to be computed or compared before it is in the window. No lock is
        # held for that, as it runs the program's code. And how often what waits was
        # replaced, by which whoever does it finds that another was first.
        self._waiting: deque[Entry] = deque(
            maxlen=None if max_len is None else max(max_len, BACKLOG)
        )
        self._rounds = 0
        # The poller's caller that was asked for a turn to do it, until that comes.
        self._asked: Callable[[], Caller | None] = _nobody
        # How many were lost that were to be compared, since that was logged.
        self._lost = 0
        # The value that came last to the window, for what is compared with it.
        self._last: Reading[_T] | None = None
        # How many values the source had had by the last that was taken.
        self._number = 0
        self._clock: Clock = source._holds().clock
        self._closed = False
        source._listen(self._hear)
        with source._lock:
            self._take()
        source._touch()

    def readings(self) -> list[Reading[_T]]:
        """Return the window, in the order in which the values came."""
        self._settle()
        with self._source._lock:
            return self._look()

    def drain(self) -> list[Reading[_T]]:
        """Return the window as ``readings`` does, and empty it."""
        self._settle()
        with self._source._lock:
            readings = self._look()
            self._window.clear()
        return readings

    def close(self) -> None:
        """Collect no more, and keep the window as it is."""
        with self._source._lock:
            if self._closed:
                return
            self._closed = True
        self._source._ignore(self._hear)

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
        state = "closed" if self._closed else "open"
        return f"<Collector of {self._source.name!r}, {state}>"

    def __reduce__(self) -> str:
        raise TypeError(
            "a Collector cannot be pickled or copied. Send what it has collected, "
            "from history.readings()"
        )

    # All of this with the source's lock held.

    def _hear(self, came_of: object) -> bool:
        """Take what has come. The source calls it for each change."""
        self._take()
        return False

    def _take(self) -> None:
        """Take the value that the source holds, unless it is the last one still."""
        source = self._source
        held = source._holds()
        if held.clock is not self._clock:
            self._go_by(held.clock)
        if held.number != self._number:
            self._number = held.number
            offer = source._offer(held)
            if offer.status != "empty":
                self._add(Entry(held.number, source._obtained(held), offer))
        caller = source._caller
        if self._waiting and caller is not None and caller is not self._asked():
            self._asked = weakref.ref(caller)
            caller.ask(self)

    def _add(self, entry: Entry) -> None:
        if self._changed or isinstance(entry.reading, Later):
            if self._changed and len(self._waiting) == self._waiting.maxlen:
                self._lost += 1
            self._waiting.append(entry)
        else:
            self._window.append(entry)
        self._drop_old()

    def _drop_old(self) -> int | None:
        """Let go of what is too old, and return when the oldest was obtained.

        One that is behind another which is not stays for now.
        """
        if self._max_age is None:
            return None
        oldest = self._clock.now() - self._max_age
        # One that waits still counts. It can make way for no other under max_len,
        # and the next may be equal to it, which is then no change.
        for entries, spare in ((self._window, 0), (self._waiting, BACKLOG)):
            while len(entries) > spare and entries[0].obtained < oldest:
                entries.popleft()
        return oldest

    def _look(self) -> list[Reading[_T]]:
        oldest = self._drop_old()
        return [
            entry.reading
            for entry in self._window
            if oldest is None or entry.obtained >= oldest
        ]

    def _go_by(self, clock: Clock) -> None:
        """Go by another clock, now that another poller runs the source."""
        later = ahead(clock, of=self._clock)
        for entries in (self._window, self._waiting):
            moved = [
                entry._replace(obtained=entry.obtained + later) for entry in entries
            ]
            entries.clear()
            entries.extend(moved)
        self._clock = clock
        # Whoever is at work on some that wait has their time by the other.
        self._rounds += 1

    # And this with none.

    def _call(self, caller: Caller, moves: int) -> None:
        """Do what waits, on the poller, as its turn to be called back."""
        with self._source._lock:
            if self._asked() is caller:
                self._asked = _nobody
        self._settle(on_poller=True)

    def _settle(self, on_poller: bool = False) -> None:
        """Compute and compare what waits, and put it in the window.

        Two threads may do so at once. What the first comes to is kept.
        """
        lock = self._source._lock
        with lock:
            lost, self._lost = self._lost, 0
            upto = self._waiting[-1].number if self._waiting else 0
        if lost:
            # A log can have handlers of any kind, which must not fail a look.
            with suppress(Exception):
                log.warning(
                    "a collector of source %r has lost %d values, which came before "
                    "the last was compared. Run a poller for the source, or look more "
                    "often",
                    self._source.name,
                    lost,
                )
        while True:
            with lock:
                if not self._waiting or self._waiting[0].number > upto:
                    return
                waiting = list(self._waiting)
                last, rounds = self._last, self._rounds
            new = []
            for entry in waiting:
                try:
                    reading = self._reading(entry, last)
                except BaseException as error:
                    # It asks for the end of this thread, which is the poller's.
                    if not on_poller or is_for_the_program(error):
                        raise
                    with suppress(Exception):
                        log.exception("a value of source %r is lost", self._source.name)
                    continue
                if reading is not None:
                    last = reading
                    new.append(entry._replace(reading=reading))
            with lock:
                if self._rounds != rounds:
                    continue
                self._rounds += 1
                self._last = last
                while self._waiting and self._waiting[0].number <= waiting[-1].number:
                    self._waiting.popleft()
                self._window.extend(new)
                return

    def _reading(self, entry: Entry, last: Reading[_T] | None) -> Reading[_T] | None:
        """Compute a reading, unless nothing came of it or it is as the last."""
        reading: Reading[_T] | Later[_T] = entry.reading
        if isinstance(reading, Later):
            reading = reading.reading()
            if reading._status == "empty":
                # The function raised.
                return None
        if self._changed and last is not None:
            return reading if differs(last._value, reading._value) else None
        return reading


def _nobody() -> None:
    """Stand for a caller that is gone, as a weak reference to one does."""


def _count(max_len: int) -> int:
    try:
        count = operator.index(max_len)
    except TypeError:
        raise TypeError(
            f"max_len must be a whole number of values, such as 1000, but was "
            f"{max_len!r}. For a time, pass max_age in seconds"
        ) from None
    if not 1 <= count <= sys.maxsize:
        most = "1 or more" if count < 1 else f"at most {sys.maxsize}"
        raise ValueError(
            f"max_len must be {most}, but was {max_len!r}. It is how many values "
            "to keep, as in max_len=1000"
        )
    return count
