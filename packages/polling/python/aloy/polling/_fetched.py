"""The public Fetched: a value from a fetch, and how old it was by then."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Generic, TypeVar, final

from aloy.polling._clock import check_seconds

# Not `class Fetched[T]`, for the reason that _reading.py gives.
_T_co = TypeVar("_T_co", covariant=True)

# Some 300 years, in seconds. One much older has no date, such as an age counted
# from a time of 0 by mistake.
OLDEST = 1e10


@final
@dataclass(frozen=True, slots=True)
class Fetched(Generic[_T_co]):  # noqa: UP046
    """What a fetch returns when its value was already some seconds old.

    Use it for data from another service, or from a device that says when it
    measured. Counted from its arrival, such a value would look new. Have the
    service send the age that its own reading gives, and return both:

    >>> from aloy.polling import Fetched, ManualClock, Poller, Source
    >>> def ask_fleet() -> Fetched[str]:
    ...     state, age = "docked", 2.5  # both are in the service's reply
    ...     return Fetched(state, age=age)
    >>> fleet = Source(ask_fleet, interval=1.0, fresh_for=5.0)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(fleet, clock=clock):
    ...     clock.advance(0.5)
    ...     reading = fleet.latest()
    >>> reading.value, reading.age, reading.status
    ('docked', 3.0, 'fresh')

    - ``value``: what the source is to hold, which is not an awaitable.
    - ``age``: how old it was as the fetch began, in seconds. The time that
      the fetch took is added, so a slow reply looks no newer than it is. It
      is 0 or more, and at most 1e10, or ``ValueError``. Send an age and not a
      time, since the clocks of two machines seldom agree. Whole seconds will
      do, as in HTTP's ``Age``, but each service that rounds it adds an error.

    Give the source a ``fresh_for`` that leaves room for the age. The default,
    two intervals, seldom does.

    One from over a second before a value that the source has held replaces
    nothing, and the fetch has succeeded all the same. So a service can answer
    from several copies, some of them behind the others. A value that was
    pushed with an age does not count for this, since nobody knows how long it
    took to arrive. One that has expired as it comes replaces nothing either.

    A fetch that returns this does so each time, with ``age=0.0`` for a value
    that is new, or a type checker cannot tell what the source holds: it is
    a ``Source[str]`` above. Making one costs O(1). It is fixed, and can be
    shared between threads if its value can. It pickles, copies, compares and
    hashes as a tuple of both does.
    """

    value: _T_co
    age: float = field(kw_only=True)

    def __post_init__(self) -> None:
        if inspect.isawaitable(self.value):
            if inspect.iscoroutine(self.value):
                self.value.close()
            raise TypeError(
                f"Fetched was given an awaitable, {self.value!r}, which is not a "
                "value yet. Await it first, as in Fetched(await read(), age=2.0)"
            )
        if isinstance(self.value, Fetched):
            raise TypeError(
                f"Fetched was given a Fetched, {self.value!r}. Pass the value in it, "
                "with the one age that it has"
            )
        object.__setattr__(self, "age", check_age(self.age))


def check_age(age: float) -> float:
    """Return the age of a value, in seconds, or refuse what cannot be one."""
    check_seconds("age", age)
    if not 0 <= age <= OLDEST:
        raise ValueError(
            f"age must be from 0 to {OLDEST:.0e} seconds, but was {age!r}. It is "
            "how long ago the value was obtained, as in age=2.0"
        )
    return float(age)
