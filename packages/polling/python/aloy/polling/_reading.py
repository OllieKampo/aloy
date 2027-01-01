"""The public Reading: what a source hands out, fixed at that moment."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Generic, Literal, TypeVar, final, overload

from aloy.polling._clock import check_seconds

# Not `class Reading[T]`: stubtest reports the __type_params__ such a class
# gets at runtime as missing. A reading cannot change, so it is covariant.
_T_co = TypeVar("_T_co", covariant=True)


class _Nothing:
    """Stands for an argument left out, since None is a value."""

    def __repr__(self) -> str:
        return "..."


_NOTHING: Any = _Nothing()


class EmptyReadingError(LookupError):
    """Raised by asking an empty reading for its value, its age or its time.

    A reading is empty until its source's first fetch succeeds, and again once
    the value has expired. Check ``reading.status`` first, or give a fallback
    with ``value_or``. Asking costs O(1), as does raising.

    >>> from aloy.polling import EmptyReadingError, Reading
    >>> try:
    ...     Reading().value
    ... except EmptyReadingError:
    ...     print("no value yet")
    no value yet
    """


@final
class Reading(Generic[_T_co]):  # noqa: UP046
    """The latest value of a source, with its age and whether the last fetch worked.

    ``source.latest()`` returns one. It is fixed when it is handed out: its
    age and status never change, so read the source again to learn how things
    stand now.

    >>> from datetime import UTC, datetime
    >>> from aloy.polling import Reading
    >>> reading = Reading(21.5, at=datetime(2026, 12, 23, 9, 30, tzinfo=UTC), age=0.4)
    >>> reading.value, reading.age, reading.status, reading.error
    (21.5, 0.4, 'fresh', None)

    An empty reading, from a source that has no value yet or whose value has
    expired, has only a status and an error:

    >>> empty = Reading(error=TimeoutError("no reply"))
    >>> empty.status, empty.error, empty.value_or(0.0)
    ('empty', TimeoutError('no reply'), 0.0)
    >>> empty.value
    Traceback (most recent call last):
    aloy.polling._reading.EmptyReadingError: this reading is empty, ...

    Every member costs O(1).

    - ``value``: the newest that a fetch or a push has brought.
      Every reader of a source gets the same object, so copy it before
      changing it.
    - ``at``: when that value arrived, or was obtained if a push or a
      ``Fetched`` said so, as a UTC ``datetime``, to store beside it.
    - ``age``: the seconds since then, when the reading was handed out. It is
      measured on a clock that a change of the system's time does not move.
    - ``status``: ``"fresh"``, ``"stale"`` once the value is as old as the
      source's ``fresh_for``, or ``"empty"`` if there is none or it is as old
      as ``expires_after``. It describes the value, not the last fetch.
    - ``error``: the exception from the latest fetch if it failed, otherwise
      ``None``. A failed fetch keeps the last value, so a reading can hold
      both.
    - ``value_or(default)``: the value, or ``default`` if there is none.

    ``value``, ``at`` and ``age`` raise ``EmptyReadingError`` on an empty
    reading. ``None`` is a value like any other, since a fetch may return it.

    A source makes readings, and a test makes its own as above: ``at`` is
    required beside a value, ``age`` is 0 and ``status`` is ``"fresh"``
    unless given. A reading pickles, copies and hashes if its value and its
    error do, as a tuple does. Two are equal if their members are, where
    errors are compared by type and arguments. It can be shared between
    threads.
    """

    __slots__ = ("_age", "_at", "_cause", "_error", "_status", "_value", "_why")

    _value: _T_co
    _at: datetime
    _age: float
    _status: Literal["fresh", "stale", "empty"]
    _error: BaseException | None
    _why: str
    # Of an empty one: which call of a function raised its error, if one did.
    _cause: object

    @overload
    def __init__(
        self, *, at: None = None, error: BaseException | None = None
    ) -> None: ...
    @overload
    def __init__(
        self,
        value: _T_co,
        *,
        at: datetime,
        age: float = 0.0,
        status: Literal["fresh", "stale"] = "fresh",
        error: BaseException | None = None,
    ) -> None: ...
    def __init__(
        self,
        value: _T_co = _NOTHING,
        *,
        at: datetime | None = None,
        age: float = 0.0,
        status: Literal["fresh", "stale"] = "fresh",
        error: BaseException | None = None,
    ) -> None:
        if value is _NOTHING:
            if at is not None or age != 0.0 or status != "fresh":
                raise TypeError(
                    "a reading with no value is empty and takes only error. "
                    "Pass the value first, as in Reading(21.5, at=...)"
                )
            self._status, self._error = "empty", error
            self._why, self._cause = "it was made without a value", None
            return
        if at is None:
            raise TypeError(
                "a reading with a value needs at, the time the value was obtained, "
                "such as at=datetime.now(UTC)"
            )
        at = in_utc(at)
        check_seconds("age", age)
        if not 0.0 <= age < math.inf:
            raise ValueError(f"age must be 0 or more seconds, but was {age!r}")
        if status not in ("fresh", "stale"):
            raise ValueError(
                f"status must be 'fresh' or 'stale' beside a value, but was {status!r}"
            )
        self._value, self._at, self._age = value, at, age
        self._status, self._error = status, error

    @property
    def value(self) -> _T_co:
        """The value, or ``EmptyReadingError`` if there is none."""
        if self._status == "empty":
            raise self._empty("value")
        return self._value

    @property
    def at(self) -> datetime:
        """When the value arrived, in UTC, or ``EmptyReadingError``."""
        if self._status == "empty":
            raise self._empty("at")
        return self._at

    @property
    def age(self) -> float:
        """The value's age in seconds, or ``EmptyReadingError``."""
        if self._status == "empty":
            raise self._empty("age")
        return self._age

    @property
    def status(self) -> Literal["fresh", "stale", "empty"]:
        """Whether the value is fresh, stale or missing."""
        return self._status

    @property
    def error(self) -> BaseException | None:
        """The exception from the latest fetch, or ``None`` if it worked."""
        return self._error

    def value_or[D](self, default: D) -> _T_co | D:
        """Return the value, or ``default`` if the reading is empty."""
        return default if self._status == "empty" else self._value

    def _empty(self, member: str) -> EmptyReadingError:
        error = EmptyReadingError(
            f"this reading is empty, so it has no {member}: {self._why}. "
            "Check reading.status first, or use reading.value_or(default)"
        )
        error.__cause__ = self._error
        return error

    def _members(self) -> tuple[object, ...]:
        if self._status == "empty":
            return ("empty",)
        return (self._status, self._value, self._at, self._age)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Reading):
            return NotImplemented
        return self._members() == other._members() and (
            comparable(self._error) == comparable(other._error)
        )

    def __hash__(self) -> int:
        # An error's arguments may not hash, and equal readings still agree.
        return hash((self._members(), type(self._error)))

    def __repr__(self) -> str:
        error = "" if self._error is None else f"error={self._error!r}"
        if self._status == "empty":
            return f"Reading({error})"
        return (
            f"Reading({self._value!r}, at={self._at!r}, age={self._age!r}, "
            f"status={self._status!r}{error and ', '}{error})"
        )

    def __reduce__(self) -> tuple[Callable[..., Reading[Any]], tuple[object, ...]]:
        if self._status == "empty":
            return empty_reading, (self._error, self._why)
        members = (self._value, self._at, self._age, self._status, self._error)
        return filled_reading, members


def filled_reading[T](
    value: T,
    at: datetime,
    age: float,
    status: Literal["fresh", "stale"],
    error: BaseException | None,
) -> Reading[T]:
    """Make a reading that holds a value."""
    return Reading(value, at=at, age=age, status=status, error=error)


def empty_reading(
    error: BaseException | None, why: str, cause: object = None
) -> Reading[Any]:
    """Make an empty reading, whose errors say why it is empty.

    Two with an equal ``cause`` say the same, though each has its own error.
    """
    reading: Reading[Any] = Reading(error=error)
    reading._why, reading._cause = why, cause
    return reading


def in_utc(at: datetime) -> datetime:
    """Give the time that a value was obtained in UTC, or refuse it."""
    if not isinstance(at, datetime):
        raise TypeError(
            f"at must be a datetime, such as datetime.now(UTC), but was {at!r}"
        )
    if at.utcoffset() is None:
        raise ValueError(
            f"at must have a time zone, but was {at!r}. "
            "Pass one in UTC, such as datetime.now(UTC)"
        )
    return at.astimezone(UTC)


def same_error(last: Reading[Any], new: Reading[Any]) -> bool:
    """Return whether both tell of one failure, and not of two that are alike."""
    if last._error is new._error:
        return True
    if not last._status == new._status == "empty":
        return False
    return last._cause is not None and last._cause == new._cause


def is_change(last: Reading[Any], new: Reading[Any]) -> bool:
    """Return whether the value, the error or the status is another."""
    if last._status != new._status:
        return True
    try:
        if comparable(last._error) != comparable(new._error):
            return True
    except Exception:
        return True
    return new._status != "empty" and differs(last._value, new._value)


def differs(last: object, new: object) -> bool:
    """Return whether a value is another than the last."""
    if new is last:
        return False
    try:
        return bool(new != last)
    except Exception:
        # As with an array, whose comparison is itself an array.
        return True


def comparable(part: object) -> object:
    """Give an error as its type and arguments, and so any error in those."""
    if isinstance(part, BaseException):
        return type(part), comparable(part.args)
    if isinstance(part, list | tuple):
        return type(part), [comparable(each) for each in part]
    return part
