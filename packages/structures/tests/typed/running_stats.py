"""What a type checker sees of RunningStats. Checked by mypy, never run.

`just types` runs mypy over this folder in strict mode. Each expected error
is marked with its code, and strict mode fails on a mark that no longer
matches an error, so the refusals are checked as well as the types.
"""

import array
from decimal import Decimal
from fractions import Fraction
from typing import assert_type

from aloy.structures import RunningStats


def reads_are_numbers() -> None:
    stats = RunningStats([1, 2.5, 3])
    assert_type(stats.count, int)
    assert_type(stats.mean, float)
    assert_type(stats.variance, float)
    assert_type(stats.skewness, float)
    assert_type(stats.zscore(4), float)
    assert_type(stats.zscore_many([4, 5.0]), list[float])
    assert_type(stats.state(), dict[str, int | float | str | list[float]])
    assert_type(stats.window, int | None)
    assert_type(stats.duration, float | None)
    assert_type(stats.halflife, float | None)
    RunningStats(halflife=10)
    RunningStats(halflife=2.5)


def a_window_reads_its_values() -> None:
    recent = RunningStats(window=200)
    assert_type(recent.slope, float)
    assert_type(recent.quantile(0.95), float)
    assert_type(recent.quantile_many([0.5, 0.95]), list[float])
    assert_type(recent.values(), array.array[float])
    RunningStats(window=2.5)  # type: ignore[arg-type]


def a_time_window_takes_times() -> None:
    recent = RunningStats(duration=60)
    RunningStats([1, 2.5], duration=0.5)
    recent.push(81.4)
    recent.push(81.1, time=12.5)
    recent.push(81.1, 13)
    recent.push_many([1, 2], times=[14, 15.5])
    recent.push_many(array.array("d", [1.0]), array.array("d", [16.0]))
    assert_type(recent.slope, float)
    assert_type(recent.values(), array.array[float])
    RunningStats(duration="60")  # type: ignore[arg-type]
    recent.push(81.1, time="now")  # type: ignore[arg-type]
    recent.push_many([1, 2], times=14)  # type: ignore[arg-type]


def any_real_number_can_be_pushed() -> None:
    stats = RunningStats()
    stats.push(1)
    stats.push(1.5)
    stats.push(Fraction(1, 3))
    stats.push(Decimal("2.5"))
    stats.push_many(array.array("d", [1.0, 2.0]))
    stats.push_many(range(10))
    stats.push("1.5")  # type: ignore[arg-type]
    stats.push_many("1 2 3")  # type: ignore[arg-type]


def summaries_copy_merge_and_rebuild_as_their_own_class() -> None:
    stats = RunningStats()
    stats.merge(RunningStats([1, 2]))
    assert_type(RunningStats(stats), RunningStats)
    assert_type(stats.snapshot(), RunningStats)
    assert_type(RunningStats.from_state(stats.state()), RunningStats)
    stats.merge([1, 2])  # type: ignore[arg-type]
