"""What a type checker makes of a reading. mypy checks this file; nothing runs it."""

from datetime import UTC, datetime
from typing import Literal, assert_type

from aloy.polling import Reading

level = Reading(21.5, at=datetime.now(UTC))
assert_type(level, Reading[float])
assert_type(level.value, float)
assert_type(level.value_or(None), float | None)
assert_type(level.status, Literal["fresh", "stale", "empty"])
assert_type(level.error, BaseException | None)

# A reading cannot change, so one of an int serves where a float is wanted.
count: Reading[int] = Reading(3, at=datetime.now(UTC))
number: Reading[float] = count

nothing: Reading[int] = Reading(error=TimeoutError("no reply"))
