"""The public Reading: what it holds, and how it behaves as a plain value."""

import copy
import datetime
import math
import pickle
from collections.abc import Callable
from datetime import UTC, timedelta, timezone
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import EmptyReadingError, Reading

NOON = datetime.datetime(2026, 12, 23, 12, tzinfo=UTC)

errors = st.none() | st.builds(RuntimeError, st.text(max_size=5))
filled = st.builds(
    Reading,
    st.none() | st.integers() | st.lists(st.text(max_size=3)),
    at=st.datetimes().map(lambda at: at.replace(tzinfo=UTC, fold=0)),
    age=st.floats(0, 1e9),
    status=st.sampled_from(["fresh", "stale"]),
    error=errors,
)
readings = filled | st.builds(Reading, error=errors)


def test_a_reading_holds_what_it_was_given() -> None:
    error = OSError("no route")
    reading = Reading(None, at=NOON, age=3.0, status="stale", error=error)
    assert (reading.value, reading.at, reading.age) == (None, NOON, 3.0)
    assert (reading.status, reading.error) == ("stale", error)
    assert reading.value_or(1) is None


def test_a_reading_cannot_be_changed() -> None:
    reading = Reading(1, at=NOON)
    for member in ("value", "at", "age", "status", "error"):
        with pytest.raises(AttributeError):
            setattr(reading, member, None)
    with pytest.raises(AttributeError):
        reading.note = "x"  # type: ignore[attr-defined]


@pytest.mark.parametrize("member", ["value", "at", "age"])
def test_an_empty_reading_says_what_to_do(member: str) -> None:
    error = TimeoutError("no reply")
    empty: Reading[int] = Reading(error=error)
    assert (empty.status, empty.error, empty.value_or(7)) == ("empty", error, 7)
    with pytest.raises(EmptyReadingError) as raised:
        getattr(empty, member)
    assert str(raised.value) == (
        f"this reading is empty, so it has no {member}: it was made without a "
        "value. Check reading.status first, or use reading.value_or(default)"
    )
    assert isinstance(raised.value, LookupError)
    assert raised.value.__cause__ is error


def test_a_time_is_kept_in_utc() -> None:
    paris = timezone(timedelta(hours=1))
    reading = Reading(1, at=NOON.astimezone(paris))
    assert reading.at == NOON
    assert reading.at.tzinfo is UTC


@settings(deadline=None)
@given(readings)
def test_a_reading_survives_a_pickle_a_copy_and_its_repr(reading: Reading[Any]) -> None:
    again: list[Callable[[], Reading[Any]]] = [
        *(
            lambda protocol=protocol: pickle.loads(pickle.dumps(reading, protocol))
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
        ),
        lambda: copy.copy(reading),
        lambda: copy.deepcopy(reading),
        lambda: eval(repr(reading), {"Reading": Reading, "datetime": datetime}),
    ]
    for make in again:
        assert make() == reading
        assert repr(make()) == repr(reading)


def test_a_copy_keeps_the_reason_a_reading_is_empty() -> None:
    empty: Reading[int] = Reading()
    empty._why = "its source has not been read"
    with pytest.raises(EmptyReadingError, match="its source has not been read"):
        pickle.loads(pickle.dumps(empty)).value  # noqa: B018


def test_readings_are_equal_when_their_members_are() -> None:
    def make(**changes: Any) -> Reading[Any]:
        members = {"value": 1, "at": NOON, "age": 2.0, "error": OSError(5, "io")}
        members |= changes
        return Reading(members.pop("value"), **members)

    assert make() == make()
    assert hash(make()) == hash(make())
    later = NOON + timedelta(seconds=1)
    others = [
        make(value=2),
        make(at=later),
        make(age=2.5),
        make(status="stale"),
        make(error=None),
        make(error=OSError(6, "io")),
        make(error=ValueError(5, "io")),
        Reading(error=OSError(5, "io")),
        Reading(),
    ]
    for other in others:
        assert make() != other
    # As a fetch that fails in an asyncio.TaskGroup gives.
    group = make(error=ExceptionGroup("two", [OSError(5, "io"), ValueError("no")]))
    assert group == pickle.loads(pickle.dumps(group))
    assert group != make(error=ExceptionGroup("two", [OSError(6, "io")]))
    assert Reading() == Reading()
    assert Reading() != None  # noqa: E711
    assert make() != 1


def test_a_reading_hashes_only_if_its_value_does() -> None:
    assert len({Reading(1, at=NOON), Reading(1, at=NOON), Reading()}) == 2
    # Arguments that do not hash do not matter, since equality checks them.
    hash(Reading(1, at=NOON, error=ValueError(["a", "list"])))
    with pytest.raises(TypeError, match="unhashable"):
        hash(Reading([], at=NOON))


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Reading(1, at=NOON.replace(tzinfo=None)), "at must have a time zone"),
        (lambda: Reading(1, at=NOON, age=-1.0), "age must be 0 or more seconds"),
        (lambda: Reading(1, at=NOON, age=math.nan), "but was nan"),
        (lambda: Reading(1, at=NOON, age=math.inf), "but was inf"),
        (lambda: Reading(1, at=NOON, status="empty"), "'fresh' or 'stale' beside"),
        (lambda: Reading(1, at=NOON, status="old"), "but was 'old'"),
    ],
)
def test_a_value_that_cannot_be_is_refused(
    make: Callable[[], object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        make()


def test_a_value_needs_its_time() -> None:
    with pytest.raises(TypeError, match=r"such as at=datetime\.now\(UTC\)"):
        Reading(1)  # type: ignore[call-overload]


@pytest.mark.parametrize("extra", [{"at": NOON}, {"age": 1.0}, {"status": "empty"}])
def test_a_reading_with_no_value_takes_only_an_error(extra: dict[str, Any]) -> None:
    with pytest.raises(TypeError, match="Pass the value first"):
        Reading(**extra)
