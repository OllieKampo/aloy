"""The public derive: a source whose value is computed from others."""

from __future__ import annotations

import functools
import inspect
import logging
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import datetime
from typing import Any, Literal, NamedTuple, NoReturn, TypeVar, final, overload

from aloy.polling._callbacks import Caller, Later
from aloy.polling._clock import Clock, ahead
from aloy.polling._fetched import Fetched
from aloy.polling._health import SourceHealth
from aloy.polling._reading import Reading, empty_reading, same_error
from aloy.polling._source import Ear, Held, Source, clock_of, is_async, name_of

log = logging.getLogger("aloy.polling")

# Not `class Derived[R]`, for the reason that _reading.py gives.
_R = TypeVar("_R")

# How badly a source does in each state, for the one that does worst.
_BADNESS = {"ok": 0, "idle": 1, "starting": 2, "failing": 3, "stopped": 4}


@overload
def derive[A, R](
    function: Callable[[A], R], a: Source[A], /, *, name: str | None = None
) -> Source[R]: ...
@overload
def derive[A, B, R](
    function: Callable[[A, B], R],
    a: Source[A],
    b: Source[B],
    /,
    *,
    name: str | None = None,
) -> Source[R]: ...
@overload
def derive[A, B, C, R](
    function: Callable[[A, B, C], R],
    a: Source[A],
    b: Source[B],
    c: Source[C],
    /,
    *,
    name: str | None = None,
) -> Source[R]: ...
@overload
def derive[A, B, C, D, R](
    function: Callable[[A, B, C, D], R],
    a: Source[A],
    b: Source[B],
    c: Source[C],
    d: Source[D],
    /,
    *,
    name: str | None = None,
) -> Source[R]: ...
@overload
def derive[R](
    function: Callable[..., R],
    a: Source[Any],
    b: Source[Any],
    c: Source[Any],
    d: Source[Any],
    e: Source[Any],
    /,
    *more: Source[Any],
    name: str | None = None,
) -> Source[R]: ...
def derive(
    function: Callable[..., Any], /, *sources: Source[Any], name: str | None = None
) -> Source[Any]:
    """Return a source whose value is computed from the values of others.

    Use it for the parts of one message, or for what several sources say
    together. Its readings are as old as the oldest value that they are
    computed from, which a value worked out by hand soon forgets.

    >>> from aloy.polling import ManualClock, Poller, Source, derive
    >>> def read_state() -> dict[str, float]:
    ...     return {"charge": 0.8, "speed": 1.5}  # ask the robot
    >>> state = Source(read_state, interval=10.0)
    >>> charge = derive(lambda message: message["charge"], state, name="charge")
    >>> load: Source[float] = Source(name="load")
    >>> def estimate_range(charge: float, load: float) -> float:
    ...     return 1000.0 * charge / (1.0 + load)
    >>> range_left = derive(estimate_range, charge, load)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(state, load, clock=clock):  # and not what is derived
    ...     clock.advance(4.0)
    ...     load.push(1.0)
    ...     reading = range_left.latest()
    >>> reading.value, reading.age, reading.status
    (400.0, 4.0, 'fresh')

    ``function`` takes the value of each source, in their order, and returns
    the value of the new one. It is called by the first read after one of them
    has changed, on the thread or task that reads, and later reads share what
    came of it. So it must be quick, and use nothing but what it is given. Two
    threads that read at the same moment can both call it. An ``async def``
    raises ``TypeError``, since a read has nothing to await it.

    A reading of the new source

    - is as old as the oldest of its inputs, and has the ``at`` of that one,
    - is stale if any input is, and empty if any is, when the function is not
      called,
    - has the ``error`` of an input that is empty, or else of the first input
      that has one,
    - is empty if the function raises, with that as its ``error``. It keeps
      no older value, as a fetch that fails does. The ``aloy.polling`` logger
      has one line as this starts, and one as it ends.

    It is a ``Source`` like any other for who reads it, and others can be
    derived from it:

    - ``get`` fetches the inputs that are too old, and ``refresh`` all of
      them. They wait once, for the last to end.
    - ``updates``, ``subscribe`` and ``wait_for`` hear of each change of an
      input, one that turns stale or fails included. For a callback, the
      function runs where that does, on the poller. One empty reading after
      another with the same error is told once. The first two are open demand
      for the inputs, and all reads count as reads of them, for their
      ``idle_timeout``.
    - ``health`` is that of the input which does worst. A derived source
      fetches nothing that could fail.
    - ``push`` raises ``TypeError``, and so does a ``Poller`` that is given one.
      Push to its inputs, and poll those. It can be read for as long as they
      can, with a poller or without.

    Everything is computed from one look at the inputs. So what is derived
    from two parts of one message never mixes them with those of the next.

    ``name`` is what errors and logs call it, by default the function's name.
    A lambda has none, so give one with it. Any thread or task can read it, as
    any source. To make one and to read it cost O(n) for the n sources that it
    is computed from, those in between included, and the calls of functions
    that a read makes come on top. An input keeps nothing of one that nobody
    follows.
    """
    if not callable(function):
        raise TypeError(
            f"function must be a function of the sources' values, but was "
            f"{function!r}. Pass it first, as in derive(estimate_range, battery, pose)"
        )
    if not sources:
        raise TypeError(
            "derive needs the sources whose values to give the function, as in "
            "derive(estimate_range, battery, pose)"
        )
    for source in sources:
        if not isinstance(source, Source):
            raise TypeError(
                f"derive takes Source objects after the function, but was given "
                f"{source!r}. Pass the source and not its value, as in "
                "derive(estimate_range, battery, pose)"
            )
    if name is None:
        name = name_of(function)
    check_function(function, name, len(sources))
    return Derived(function, sources, name)


class View:
    """How to read several sources from one look at what they start from.

    That is their roots, each of which is fetched or pushed, and none derived.
    So what comes of one value of a root never mixes with what comes of another.
    """

    def __init__(self, sources: Sequence[Source[Any]]) -> None:
        roots = dict.fromkeys(root for each in sources for root in each._roots())
        self.roots = tuple(roots)
        # All that is derived on the way, in an order in which each comes after
        # its inputs.
        steps: dict[Derived[Any], None] = {}
        for each in sources:
            if isinstance(each, Derived):
                steps.update(dict.fromkeys((*each._view.steps, each)))
        self.steps: tuple[Derived[Any], ...] = tuple(steps)
        # Where each is in a list of the roots and then of these. By that, where
        # the inputs and the roots of each of these are, and then the sources.
        place: dict[Source[Any], int] = {
            each: i for i, each in enumerate((*roots, *steps))
        }
        self._ways = [
            (
                step,
                [place[each] for each in step._inputs],
                [place[root] for root in step._rooted],
            )
            for step in steps
        ]
        self._places = [place[each] for each in sources]
        self._sleepers = [root for root in roots if root._idle_after is not None]

    def touch(self) -> None:
        """Note that all of it is of use now."""
        for root in self._sleepers:
            root._touch()

    def holds(self) -> tuple[Held, ...]:
        """Return what each root holds."""
        return tuple([root._held for root in self.roots])

    def at(self, helds: Sequence[Held]) -> list[Reading[Any]]:
        """Return a reading of each root, all as of one moment."""
        if len(helds) == 1:
            return [self.roots[0]._read(helds[0])]
        nows: dict[Clock, int] = {}
        for held in helds:
            if held.clock not in nows:
                nows[held.clock] = held.clock.now()
        return [
            root._read(held, nows[held.clock])
            for root, held in zip(self.roots, helds, strict=True)
        ]

    def compute(
        self, numbers: Sequence[int], readings: Sequence[Reading[Any]]
    ) -> list[Reading[Any]]:
        """Return a reading of each source, from those of the roots.

        ``numbers`` says which value of each root that is. What is used twice on
        the way is computed once.
        """
        results = list(readings)
        for step, inputs, roots in self._ways:
            parts = [results[i] for i in inputs]
            results.append(step._combine(parts, tuple([numbers[i] for i in roots])))
        return [results[i] for i in self._places]


class Computed(NamedTuple):
    """What came of calling the function, and what it was called for."""

    # How many values each root had had by then.
    numbers: tuple[int, ...]
    value: Any = None
    error: Exception | None = None


@final
class Derived(Source[_R]):  # type: ignore[misc]  # Final for programs, not here.
    """A source that holds nothing, and computes its readings from others.

    Its roots are the sources at the start of it: each is fetched or pushed,
    and none is derived. It looks at what they hold, and only once for each
    reading, whatever is derived from what in between.

    What listens to it, listens to them: it has an ear on each while anything
    does. That ear is called under the lock of its root and then takes its own,
    so nothing here takes a root's lock while it holds that.
    """

    def __init__(
        self, function: Callable[..., _R], inputs: Sequence[Source[Any]], name: str
    ) -> None:
        super().__init__(name=name)
        self._function = function
        self._inputs = tuple(inputs)
        self._view = View(inputs)
        self._rooted = self._view.roots
        self._kept = Computed(())
        # Held to replace that, and never waited for.
        self._keeping = threading.Lock()
        # How many calls, streams and callbacks follow it.
        self._followers = 0

    # What it does in place of a source that holds a value.

    def latest(self) -> Reading[_R]:
        """Return a reading computed from what the inputs hold."""
        self._view.touch()
        return self._peek()

    def push(
        self, value: _R, *, at: datetime | None = None, age: float | None = None
    ) -> NoReturn:
        """Refuse a value, since this has none of its own."""
        raise TypeError(
            f"source {self._name!r} is computed, so it cannot be pushed to. Push to "
            f"what it is computed from: {self._names()}"
        )

    def health(self) -> SourceHealth:
        """Return that of the input which does worst."""
        healths = [(root, root.health()) for root in self._rooted]

        def badness(each: tuple[Source[Any], SourceHealth]) -> tuple[int, int]:
            root, health = each
            if health.state == "stopped" and root._fetch is None:
                # It can be pushed to all the same.
                return -1, 0
            return _BADNESS[health.state], health.consecutive_failures

        return max(healths, key=badness)[1]

    def __repr__(self) -> str:
        # With no status, which could take a call of the function.
        return f"<Source {self._name!r}, computed from {self._names()}>"

    def _names(self) -> str:
        return ", ".join([repr(root._name) for root in self._rooted])

    def _roots(self) -> tuple[Source[Any], ...]:
        return self._rooted

    def _touch(self) -> None:
        self._view.touch()

    def _holds(self) -> Held:
        """Return what the roots hold, as the value to compute from."""
        helds = self._view.holds()
        number = sum([held.number for held in helds])
        news = sum([held.news for held in helds])
        return Held(clock_of(self._rooted), helds, number=number, news=news)

    def _peek(self) -> Reading[_R]:
        helds = self._view.holds()
        return self._compute(helds, self._view.at(helds))

    def _read(self, held: Held, now: int | None = None) -> Reading[_R]:
        return self._compute(held.value, self._view.at(held.value))

    def _offer(self, held: Held) -> Later[_R]:
        readings = self._view.at(held.value)
        statuses = [reading._status for reading in readings]
        status: Literal["fresh", "stale", "empty"] = "fresh"
        if "empty" in statuses:
            status = "empty"
        elif "stale" in statuses:
            status = "stale"
        return Later(status, functools.partial(self._compute, held.value, readings))

    def _changes_at(self, held: Held, status: str) -> int | None:
        if status == "empty":
            return None
        dues = [
            due + ahead(held.clock, of=each.clock)
            for root, each in zip(self._rooted, held.value, strict=True)
            if (due := root._changes_at(each, status)) is not None
        ]
        return min(dues, default=None)

    def _obtained(self, held: Held) -> int:
        helds: tuple[Held, ...] = held.value
        return min([each.arrived + ahead(held.clock, of=each.clock) for each in helds])

    def _comes_stale(self, held: Held) -> bool:
        return self._offer(held).status != "fresh"

    def _came_stale(self, held: Held) -> Source[Any] | None:
        for root, each in zip(self._rooted, held.value, strict=True):
            if each.came_stale:
                return root
        return None

    def _leaves_out(self, last: Reading[_R] | None, new: Reading[_R]) -> bool:
        """Return whether it is empty still, for the same reason.

        Most are when the inputs get their first values one by one.
        """
        if new._status != "empty":
            return False
        if last is None:
            return new._error is None
        return last._status == "empty" and same_error(last, new)

    def _why_none_comes(self) -> str:
        for root in self._rooted:
            if root._fetch is not None and root._fetcher is None:
                return (
                    f"and none will come, since no poller is running source "
                    f"{root._name!r}, which it is computed from"
                )
        return "before a poller stopped or removed what it is computed from"

    # Computing a reading.

    def _compute(
        self, helds: Sequence[Held], readings: Sequence[Reading[Any]]
    ) -> Reading[_R]:
        """Compute a reading from what each root held, and how old that was."""
        numbers = tuple([held.number for held in helds])
        return self._combine(self._view.compute(numbers, readings), numbers)

    def _combine(
        self, parts: Sequence[Reading[Any]], numbers: tuple[int, ...]
    ) -> Reading[_R]:
        """Give the reading that comes of those of the inputs."""
        oldest = parts[0]
        status: Literal["fresh", "stale"] = "fresh"
        error = None
        for part in parts:
            if part._status == "empty":
                return self._empty(parts)
            if part._status == "stale":
                status = "stale"
            if part._age > oldest._age:
                oldest = part
            if error is None:
                error = part._error
        kept = self._kept
        if kept.numbers != numbers:
            kept = self._keep(self._call(numbers, parts))
        if kept.error is not None:
            why = f"the function of source {self._name!r} raised"
            # Two calls for the same values can both raise, and that is one failure.
            return empty_reading(kept.error, why, (id(self), numbers))
        return Reading(
            kept.value, at=oldest._at, age=oldest._age, status=status, error=error
        )

    def _empty(self, parts: Sequence[Reading[Any]]) -> Reading[_R]:
        """Say which input is empty, and why. One with an error says more."""
        empty = [i for i, part in enumerate(parts) if part._status == "empty"]
        first = next((i for i in empty if parts[i]._error is not None), empty[0])
        error, cause = parts[first]._error, parts[first]._cause
        if error is None:
            error = next((p._error for p in parts if p._error is not None), None)
        why = (
            f"source {self._name!r} is computed from source "
            f"{self._inputs[first]._name!r}, and {parts[first]._why}"
        )
        return empty_reading(error, why, cause)

    def _call(
        self, numbers: tuple[int, ...], parts: Sequence[Reading[Any]]
    ) -> Computed:
        """Call the function, whose exception is an answer too."""
        try:
            value = self._function(*[part._value for part in parts])
            if inspect.isawaitable(value):
                if inspect.iscoroutine(value):
                    value.close()
                raise TypeError(
                    f"the function of source {self._name!r} returned an awaitable, "
                    f"{value!r}, which nothing awaits. Await in the fetch of a source, "
                    "and derive from that"
                )
            if isinstance(value, Fetched):
                raise TypeError(
                    f"the function of source {self._name!r} returned a Fetched, which "
                    "is for a fetch to return. Return the value, whose age is that of "
                    "what it is computed from"
                )
            return Computed(numbers, value)
        except Exception as error:
            return Computed(numbers, error=error)

    def _keep(self, new: Computed) -> Computed:
        """Keep what was computed for the next read, and return what to use.

        This is no place to wait, since ``latest`` never does. If another
        thread is here, the worst that comes of it is one more call.
        """
        if not self._keeping.acquire(blocking=False):
            return new
        try:
            kept = self._kept
            if kept.numbers == new.numbers:
                # Another thread was first.
                return kept
            if sum(kept.numbers) > sum(new.numbers):
                return new
            self._kept = new
        finally:
            self._keeping.release()
        if (new.error is None) != (kept.error is None):
            # A log can have handlers of any kind, which must not fail a read.
            with suppress(Exception):
                if new.error is None:
                    log.info("source %r has recovered", self._name)
                else:
                    message = "source %r has started to fail: %r"
                    log.warning(message, self._name, new.error)
        return new

    # Following the roots, while anything follows this.

    def _tune_in(self) -> None:
        with self._lock:
            self._followers += 1
        for root in self._rooted:
            with root._lock:
                root._ears[self._hear] = None
        with self._lock:
            self._choose_caller()

    def _tune_out(self) -> None:
        with self._lock:
            self._followers -= 1
            if self._followers == 0 and self._caller is not None:
                self._caller.forget(self)
                self._caller = None
        for root in self._rooted:
            with root._lock:
                # Another may have begun to follow it, and has its ears by now or
                # waits for this lock to put them back.
                if self._followers == 0:
                    root._ears.pop(self._hear, None)
                root._leave()

    def _listen(self, ear: Ear) -> None:
        self._tune_in()
        super()._listen(ear)

    def _ignore(self, ear: Ear) -> None:
        super()._ignore(ear)
        self._tune_out()

    def _hear(self, came_of: object) -> bool:
        """Pass on what a root has told, whose lock the caller holds."""
        with self._lock:
            self._choose_caller()
            held = self._holds()
            # Another root may have told of this one's news with its own.
            behind = [each for each in self._subscribers if each._news != held.news]
            if behind:
                self._publish(behind, held)
            if self._ears:
                self._tell(came_of)
        return False

    def _choose_caller(self) -> None:
        """Have the first poller that runs a root call back.

        One does, since callbacks are called one at a time.
        """
        callers = [root._caller for root in self._rooted]
        caller: Caller | None = next((each for each in callers if each), None)
        if caller is not self._caller:
            self._caller = caller
            if caller is not None:
                self._call_from(caller)


def check_function(
    function: Callable[..., Any], name: str, count: int, *, after_self: bool = False
) -> None:
    """Refuse a function that cannot compute something of so many values.

    One that is a method takes those after its ``self``.
    """
    if is_async(function):
        raise TypeError(
            f"{name!r} is an async function, and a read of a derived source has "
            "nothing to await it. Await in the fetch of a source, and derive from that"
        )
    signature = signature_of(function)
    if signature is None:
        return
    try:
        signature.bind(*[None] * (count + after_self))
    except TypeError as error:
        raise TypeError(
            f"{name!r} cannot take the values of {count} source"
            f"{'' if count == 1 else 's'}: {error}. It is given one for each, in "
            f"their order{', after self' if after_self else ''}"
        ) from None


def signature_of(function: Callable[..., Any]) -> inspect.Signature | None:
    """Return what a function can be called with, if it says so."""
    # Of what is called, and not of what it wraps.
    settings: dict[str, Any] = {"follow_wrapped": False}
    if sys.version_info >= (3, 14):
        from annotationlib import Format  # It is new in 3.14.

        # An annotation can name what only a type checker imports.
        settings["annotation_format"] = Format.STRING
    try:
        return inspect.signature(function, **settings)
    except Exception:
        # Some that are written in C have none.
        return None
