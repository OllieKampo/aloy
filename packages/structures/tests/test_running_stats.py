"""RunningStats through the binding: behaviour, errors, protocols, threads."""

import array
import copy
import ctypes
import json
import math
import pickle
import re
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from unittest import mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.structures import RunningStats

nan = math.nan
inf = math.inf

# scipy.stats.skew and scipy.stats.kurtosis of these values, at their defaults.
SKEWED = [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 10.0]
SKEWED_SKEWNESS = 1.770149282475531
SKEWED_KURTOSIS = 1.6292157084653702

finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False)


def close(a: float, b: float, rel: float = 1e-12) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=rel)


# The design's examples.


def test_the_merge_example_combines_workers_without_their_data() -> None:
    workers = [RunningStats([3.0, 5.0, 4.0]), RunningStats([10.0, 2.0])]
    total = RunningStats()
    for worker in workers:
        total.merge(worker)
    everything = [3.0, 5.0, 4.0, 10.0, 2.0]
    assert total.count == 5
    assert close(total.mean, statistics.fmean(everything))
    assert close(total.stdev, statistics.stdev(everything))
    assert close(total.skewness, RunningStats(everything).skewness)


def test_the_outlier_example_reports_only_the_outlier() -> None:
    samples = [10.0 + (i % 5) * 0.5 for i in range(100)]
    samples[60] = 40.0
    latency = RunningStats()
    outliers = []
    for sample in samples:
        if latency.count >= 30 and abs(latency.zscore(sample)) > 3:
            outliers.append(sample)
        latency.push(sample)
    assert outliers == [40.0]
    assert latency.all_time_max == 40.0


def test_the_latency_example_reads_its_window() -> None:
    latency = RunningStats(window=200)
    samples = [20.0 + (i * 7) % 13 for i in range(1_000)]
    samples[500] = 400.0
    outliers = []
    for sample in samples:
        if latency.count >= 30 and abs(latency.zscore(sample)) > 3:
            outliers.append(sample)
        latency.push(sample)
    window = samples[-200:]
    assert outliers == [400.0]
    assert latency.count == 200
    assert (
        latency.quantile(0.95)
        == statistics.quantiles(window, n=20, method="inclusive")[18]
    )
    assert (latency.min, latency.max) == (min(window), max(window))
    assert latency.all_time_max == 400.0


# Behaviour.


def test_an_empty_summary_reads_as_nan() -> None:
    stats = RunningStats()
    assert stats.count == 0
    assert stats.sum == 0.0
    reads = [
        stats.mean,
        stats.variance,
        stats.stdev,
        stats.min,
        stats.max,
        stats.all_time_min,
        stats.all_time_max,
        stats.coefficient_of_variation,
        stats.skewness,
        stats.kurtosis,
        stats.zscore(1.0),
    ]
    assert all(math.isnan(read) for read in reads)


def test_one_value_has_a_mean_but_no_spread() -> None:
    stats = RunningStats([7])
    assert (stats.count, stats.sum, stats.mean) == (1, 7.0, 7.0)
    assert (stats.min, stats.max) == (7.0, 7.0)
    assert math.isnan(stats.variance)
    assert math.isnan(stats.zscore(7.0))
    assert math.isnan(stats.skewness)


def test_the_basic_summary_agrees_with_the_statistics_module() -> None:
    values = [2.5, 3.0, 8.25, -1.0, 4.0, 4.0, 10.5]
    stats = RunningStats()
    for value in values:
        stats.push(value)
    assert stats.count == len(values)
    assert close(stats.sum, math.fsum(values))
    assert close(stats.mean, statistics.fmean(values))
    assert close(stats.variance, statistics.variance(values))
    assert close(stats.stdev, statistics.stdev(values))
    assert (stats.min, stats.max) == (-1.0, 10.5)
    assert close(stats.coefficient_of_variation, stats.stdev / abs(stats.mean))


def test_a_bulk_push_gives_the_statistics_modules_exact_answer() -> None:
    stats = RunningStats()
    stats.push_many([11, 12, 13, 14, 15])
    assert stats.variance == statistics.variance([11, 12, 13, 14, 15]) == 2.5


def test_skewness_and_kurtosis_match_scipys_defaults() -> None:
    stats = RunningStats(SKEWED)
    assert close(stats.skewness, SKEWED_SKEWNESS, 1e-9)
    assert close(stats.kurtosis, SKEWED_KURTOSIS, 1e-9)
    symmetric = RunningStats([1.0, 2.0, 3.0])
    assert symmetric.skewness == 0.0
    assert symmetric.kurtosis == pytest.approx(-1.5)


def test_a_constant_stream_has_no_spread_and_flags_any_departure() -> None:
    stats = RunningStats([0.1] * 10)
    assert stats.variance == 0.0
    assert stats.stdev == 0.0
    assert stats.zscore(0.1) == 0.0
    assert stats.zscore(0.2) == inf
    assert stats.zscore(-5) == -inf
    assert math.isnan(stats.skewness)
    assert math.isnan(stats.kurtosis)


def test_zscore_measures_distance_in_standard_deviations() -> None:
    stats = RunningStats([2, 4, 4, 4, 5, 5, 7, 9])
    stdev = statistics.stdev([2, 4, 4, 4, 5, 5, 7, 9])
    assert close(stats.zscore(5 + 2 * stdev), 2.0)
    assert stats.zscore(5) == 0.0
    assert math.isnan(stats.zscore(nan))
    assert stats.zscore(inf) == inf
    assert stats.zscore_many([5, 5 + stdev, nan]) == [
        0.0,
        pytest.approx(1.0),
        pytest.approx(nan, nan_ok=True),
    ]


def test_merging_agrees_with_pushing_everything_into_one() -> None:
    left, right = [1.0, 5.0, 2.5], [9.0, -3.0, 4.0, 4.0]
    merged = RunningStats(left)
    merged.merge(RunningStats(right))
    whole = RunningStats(left + right)
    assert merged.count == whole.count
    for read in ("mean", "variance", "skewness", "kurtosis", "sum"):
        assert close(getattr(merged, read), getattr(whole, read), 1e-12), read
    assert (merged.min, merged.max) == (-3.0, 9.0)


def test_merging_a_summary_into_itself_counts_its_values_twice() -> None:
    stats = RunningStats([1.0, 2.0, 6.0])
    stats.merge(stats)
    doubled = RunningStats([1.0, 2.0, 6.0] * 2)
    assert stats.count == 6
    assert close(stats.mean, doubled.mean)
    assert close(stats.variance, doubled.variance)


def test_clear_empties_everything() -> None:
    stats = RunningStats([1, 2, 3])
    stats.clear()
    assert stats == RunningStats()
    assert stats.count == 0
    assert math.isnan(stats.all_time_max)


class Indexable:
    def __index__(self) -> int:
        return 4


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (3, 3.0),
        (True, 1.0),
        (2.5, 2.5),
        (Fraction(1, 4), 0.25),
        (Decimal("1.5"), 1.5),
        (Indexable(), 4.0),
    ],
)
def test_any_real_number_is_pushed_as_a_float(value: object, expected: float) -> None:
    stats = RunningStats()
    stats.push(value)  # type: ignore[arg-type]
    assert stats.mean == expected
    assert type(stats.mean) is float


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 2.0, 4.0],
        (1, 2, 4),
        (value for value in [1, 2, 4]),
        array.array("d", [1, 2, 4]),
        array.array("f", [1, 2, 4]),
        array.array("i", [1, 2, 4]),
        array.array("q", [1, 2, 4]),
        array.array("h", [1, 2, 4]),
        memoryview(array.array("d", [1, 2, 4])),
        memoryview(array.array("d", [0, 1, 0, 2, 0, 4]))[1::2],
        list(bytes([1, 2, 4])),
    ],
)
def test_push_many_takes_any_iterable_or_block_of_numbers(values: object) -> None:
    stats = RunningStats()
    stats.push_many(values)  # type: ignore[arg-type]
    assert stats == RunningStats([1.0, 2.0, 4.0])


def test_a_large_block_is_summarised_in_one_call() -> None:
    values = array.array("d", (i % 97 for i in range(50_000)))
    stats = RunningStats()
    stats.push_many(values)
    assert stats.count == 50_000
    assert close(stats.mean, statistics.fmean(values))
    assert close(stats.variance, statistics.variance(values), 1e-12)


# Errors.


@pytest.mark.parametrize("value", [nan, inf, -inf])
def test_pushing_a_value_that_is_not_finite_changes_nothing(value: float) -> None:
    stats = RunningStats([1, 2])
    before = stats.state()
    with pytest.raises(ValueError, match=r"push cannot take float\('(-?inf|nan)'\)"):
        stats.push(value)
    assert stats.state() == before


def test_the_message_for_nan_says_why_and_what_to_do() -> None:
    with pytest.raises(ValueError) as caught:
        RunningStats().push(nan)
    assert re.search(r"poison every later result", str(caught.value))
    assert re.search(r"skip a missing reading", str(caught.value))


def test_a_bulk_push_with_a_bad_value_names_it_and_pushes_nothing() -> None:
    stats = RunningStats([1, 2])
    before = stats.state()
    with pytest.raises(
        ValueError,
        match=r"push_many cannot take float\('nan'\) at index 2,.*nothing was pushed",
    ):
        stats.push_many([3.0, 4.0, nan, 5.0])
    with pytest.raises(ValueError, match=r"at index 1"):
        stats.push_many(array.array("d", [3.0, inf]))
    with pytest.raises(
        TypeError, match=r"element 1 is 'a' \(str\); nothing was pushed"
    ):
        stats.push_many([3.0, "a"])
    assert stats.state() == before


@pytest.mark.parametrize(
    ("value", "pattern"),
    [
        ("1.5", r"push takes a number, but got '1\.5' \(str\); convert text first"),
        (None, r"push takes a number, such as an int or a float, but got None"),
        ([1.0], r"push takes a number, .* but got \[1\.0\] \(list\)"),
    ],
)
def test_push_refuses_what_is_not_a_number(value: object, pattern: str) -> None:
    with pytest.raises(TypeError, match=pattern):
        RunningStats().push(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("data", [b"1 2", bytearray(b"12")])
def test_bytes_are_refused_as_text_is(data: bytes) -> None:
    with pytest.raises(
        TypeError,
        match=r"push_many takes an iterable of numbers, but got .*, whose elements are "
        r"character codes; decode and convert the text to numbers first, or pass "
        r"list\(data\)",
    ):
        RunningStats().push_many(data)  # type: ignore[arg-type]


def test_a_big_endian_buffer_is_read_by_value() -> None:
    # A buffer in the other byte order must not be read as native numbers.
    big = (ctypes.c_double.__ctype_be__ * 3)(1.0, 2.0, 4.0)
    assert memoryview(big).format == ">d"
    stats = RunningStats(big)
    assert stats.count == 3
    assert stats.mean == 7 / 3
    stats.push_many((ctypes.c_int32.__ctype_be__ * 2)(8, 16))
    assert (stats.count, stats.max) == (5, 16.0)


def test_a_buffer_of_two_dimensions_is_refused_as_nested_lists_are() -> None:
    grid = ((ctypes.c_double * 2) * 2)()
    with pytest.raises(
        TypeError,
        match=r"push_many takes numbers, but element 0 is .*nothing was pushed",
    ):
        RunningStats().push_many(grid)


@pytest.mark.parametrize(
    ("call", "argument", "pattern"),
    [
        (
            "quantile_many",
            0.5,
            r"^quantile_many takes an iterable of numbers, but got 0\.5 \(float\); "
            r"for one number, call quantile\(0\.5\)$",
        ),
        (
            "zscore_many",
            5,
            r"^zscore_many takes an iterable of numbers, but got 5 \(int\); for one "
            r"number, call zscore\(5\)$",
        ),
        (
            "zscore_many",
            [1, "a"],
            r"^zscore_many takes numbers, but element 1 is 'a' \(str\)$",
        ),
        (
            "quantile_many",
            [0.5, None],
            r"^quantile_many takes numbers, but element 1 is None \(NoneType\)$",
        ),
        (
            "quantile_many",
            RunningStats(),
            r"^quantile_many takes an iterable of numbers, but got RunningStats\(\)",
        ),
    ],
)
def test_bulk_reads_name_their_single_call(
    call: str, argument: object, pattern: str
) -> None:
    stats = RunningStats([1, 2, 3], window=5)
    with pytest.raises(TypeError, match=pattern):
        getattr(stats, call)(argument)


def test_quantile_many_refuses_a_fraction_outside_0_to_1() -> None:
    with pytest.raises(ValueError, match=r"^quantile_many takes q from 0 to 1"):
        RunningStats([1, 2], window=2).quantile_many([0.5, 1.5])


def test_a_mean_that_rounding_pushes_outside_the_values_is_put_back() -> None:
    # 0.1 + 0.1 + 0.1 is 0.30000000000000004, a third of which is above 0.1.
    for stats in (
        RunningStats([0.1, 0.1, 0.1]),
        RunningStats([0.1, 0.1, 0.1], window=3),
        RunningStats([0.1, 0.1, 0.1], halflife=0.01),
    ):
        assert stats.mean == 0.1
        assert pickle.loads(pickle.dumps(stats)) == stats
        assert eval(repr(stats)) == stats


def test_a_tiny_half_life_pickles_after_every_push() -> None:
    stats = RunningStats(halflife=0.01)
    for i in range(50):
        stats.push(i * 37 % 11 / 7)
        assert pickle.loads(pickle.dumps(stats)) == stats


def test_a_window_recovers_once_values_too_large_to_square_leave() -> None:
    stats = RunningStats([1e160, -1e160], window=100)
    quiet = [float(i % 3) for i in range(150)]
    for value in quiet:
        stats.push(value)
    assert close(stats.mean, statistics.fmean(quiet[50:]))
    assert close(stats.variance, statistics.variance(quiet[50:]))


def test_a_huge_int_is_refused_as_a_float_would_be() -> None:
    stats = RunningStats([1, 2])
    with pytest.raises(
        OverflowError,
        match=r"push takes a number that fits in a float, at most about 1\.8e308, "
        r"but got 1000.*\.\.\. \(int\); scale it down first",
    ):
        stats.push(10**400)
    with pytest.raises(
        OverflowError,
        match=r"push_many takes numbers that fit in a float, .* but element 1 is "
        r"1000.*; nothing was pushed",
    ):
        stats.push_many([3, 10**400])
    assert stats.count == 2


def test_push_many_given_one_number_shows_the_single_call() -> None:
    with pytest.raises(
        TypeError,
        match=r"push_many takes an iterable of numbers, but got 5 \(int\); "
        r"to add one number, call push\(5\)",
    ):
        RunningStats().push_many(5)  # type: ignore[arg-type]


def test_push_many_given_text_says_to_convert_it() -> None:
    with pytest.raises(TypeError, match=r"got one str, '1 2 3' \(str\); convert"):
        RunningStats().push_many("1 2 3")  # type: ignore[arg-type]


def test_push_many_given_a_summary_points_to_merge() -> None:
    with pytest.raises(TypeError, match=r"keeps no values to push; .*total\.merge"):
        RunningStats().push_many(RunningStats([1]))  # type: ignore[arg-type]


def test_the_constructor_names_itself_when_it_refuses_values() -> None:
    with pytest.raises(TypeError, match=r"^RunningStats takes an iterable of numbers"):
        RunningStats(200)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"^RunningStats cannot take float\('nan'\)"):
        RunningStats([1.0, nan])


def test_merge_takes_only_a_summary() -> None:
    with pytest.raises(
        TypeError,
        match=r"merge takes another RunningStats, but got \[1, 2\] \(list\); "
        r"to add values, use push_many",
    ):
        RunningStats().merge([1, 2])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("state", "error", "pattern"),
    [
        ([("count", 0)], TypeError, r"from_state takes a dict, but got \["),
        ({"count": 1, "mean": 1.0, "average": 1.0}, ValueError, r"the key 'average'"),
        ({"mean": 1.0}, ValueError, r"needs the key 'count'"),
        ({"count": -1}, ValueError, r"'count' to be 0 or more, but got -1"),
        (
            {"count": 2**70},
            ValueError,
            r"'count' to be at most 18446744073709551615, but got "
            r"1180591620717411303424",
        ),
        (
            {"halflife": 10**400, "count": 0},
            ValueError,
            r"halflife to be positive and finite, but got 1000",
        ),
        ({"count": True}, TypeError, r"'count' to be an int, but got True \(bool\)"),
        ({"count": 2.0}, TypeError, r"'count' to be an int, but got 2\.0 \(float\)"),
        ({"count": 2, "mean": 1.0}, ValueError, r"needs the key 'm2' when count is"),
        (
            {"count": 1, "mean": "1", "m2": 0, "m3": 0, "m4": 0, "min": 1, "max": 1},
            TypeError,
            r"'mean' to be a float, but got '1' \(str\)",
        ),
        (
            {"count": 2, "mean": 1, "m2": -1, "m3": 0, "m4": 0, "min": 1, "max": 1},
            ValueError,
            r"cannot rebuild a summary, because m2 cannot be negative",
        ),
        (
            {"count": 2, "mean": 1, "m2": 0, "m3": 0, "m4": 0, "min": 2, "max": 1},
            ValueError,
            r"because min cannot be above max",
        ),
        (
            {"count": 2, "mean": nan, "m2": 0, "m3": 0, "m4": 0, "min": 1, "max": 1},
            ValueError,
            r"because mean must be finite, but is NaN",
        ),
        (
            {"count": 2, "mean": 1, "m2": 1, "m3": 0, "m4": -2, "min": 0, "max": 2},
            ValueError,
            r"because m4 cannot be negative, but is -2\.0",
        ),
        (
            {"count": 2, "mean": 5, "m2": 1, "m3": 0, "m4": 1, "min": 0, "max": 2},
            ValueError,
            r"because mean must lie between min and max, but is 5\.0, outside 0\.0 "
            r"to 2\.0",
        ),
        (
            {
                "count": 2,
                "mean": 10**400,
                "m2": 0,
                "m3": 0,
                "m4": 0,
                "min": 1,
                "max": 1,
            },
            OverflowError,
            r"from_state needs 'mean' to fit in a float, at most about 1\.8e308, but "
            r"got 1000.*\(int\)",
        ),
    ],
)
def test_from_state_refuses_what_state_never_gives(
    state: object, error: type[Exception], pattern: str
) -> None:
    with pytest.raises(error, match=pattern) as caught:
        RunningStats.from_state(state)  # type: ignore[arg-type]
    assert str(caught.value).endswith("; pass a dict that state() returned")


# Windows.


def test_a_window_summarises_only_its_last_values() -> None:
    stats = RunningStats([100.0, -50.0, 1.0, 2.0, 6.0], window=3)
    assert stats.window == 3
    assert RunningStats().window is None
    assert stats.count == 3
    assert stats.values() == array.array("d", [1.0, 2.0, 6.0])
    assert close(stats.mean, 3.0)
    assert close(stats.sum, 9.0)
    assert close(stats.variance, statistics.variance([1.0, 2.0, 6.0]))
    assert (stats.min, stats.max) == (1.0, 6.0)
    assert (stats.all_time_min, stats.all_time_max) == (-50.0, 100.0)
    fresh = RunningStats([1.0, 2.0, 6.0])
    assert close(stats.skewness, fresh.skewness)
    assert close(stats.kurtosis, fresh.kurtosis)


def test_values_are_a_copy_that_later_pushes_leave_alone() -> None:
    stats = RunningStats([1, 2], window=2)
    values = stats.values()
    stats.push(3)
    assert values == array.array("d", [1.0, 2.0])
    assert stats.values() == array.array("d", [2.0, 3.0])
    assert memoryview(values).format == "d"
    assert RunningStats(window=2).values() == array.array("d")


def test_quantiles_interpolate_as_numpy_does() -> None:
    stats = RunningStats([4, 1, 3, 2], window=10)
    # numpy.quantile([4, 1, 3, 2], q) for each q.
    expected = {0: 1.0, 0.25: 1.75, 0.5: 2.5, 0.9: 3.7, 1: 4.0}
    for q, value in expected.items():
        assert close(stats.quantile(q), value), q
    assert stats.quantile_many(list(expected)) == [
        pytest.approx(value) for value in expected.values()
    ]
    assert stats.quantile_many(array.array("d", [0.5])) == [2.5]
    assert math.isnan(RunningStats(window=3).quantile(0.5))


def test_slope_is_the_least_squares_trend_per_value() -> None:
    battery = RunningStats([90.0, 81.4, 81.1, 80.9, 80.2], window=4)
    fitted = statistics.linear_regression(range(4), [81.4, 81.1, 80.9, 80.2])
    assert close(battery.slope, fitted.slope)
    assert battery.slope < 0
    assert RunningStats([5, 5, 5], window=3).slope == 0.0
    assert math.isnan(RunningStats([5], window=3).slope)


def test_a_window_that_falls_quiet_after_a_burst_reads_exactly() -> None:
    stats = RunningStats([999_998.375, 0.0, 0.0, 0.125], window=3)
    assert close(stats.variance, statistics.variance([0.0, 0.0, 0.125]), 1e-15)
    stats = RunningStats([1e12, -3e11, 7e12, 0.1, 0.1, 0.1], window=3)
    assert stats.variance == 0.0
    assert stats.zscore(0.1) == 0.0


def test_a_window_is_a_source_of_values() -> None:
    recent = RunningStats([9, 1, 2, 3], window=3)
    assert RunningStats(recent) == recent
    narrower = RunningStats(recent, window=2)
    assert narrower.values() == array.array("d", [2.0, 3.0])
    assert narrower.all_time_max == 3.0
    total = RunningStats()
    total.push_many(recent)
    assert total == RunningStats([1, 2, 3])


def test_reads_a_whole_stream_cannot_give_name_a_window() -> None:
    stats = RunningStats([1, 2, 3])
    pattern = (
        r"needs stored values, which a summary made with RunningStats\(\) does not "
        r"keep, .*; make it with RunningStats\(window=n\) to keep the last n values, "
        r"or RunningStats\(duration=s\) to keep those of the last s seconds$"
    )
    with pytest.raises(TypeError, match=r"^slope " + pattern):
        _ = stats.slope
    with pytest.raises(TypeError, match=r"^quantile " + pattern):
        stats.quantile(0.5)
    with pytest.raises(TypeError, match=r"^quantile_many " + pattern):
        stats.quantile_many([0.5])
    with pytest.raises(TypeError, match=r"^quantile_many " + pattern):
        stats.quantile_many([])
    with pytest.raises(TypeError, match=r"^values " + pattern):
        stats.values()


@pytest.mark.parametrize(
    ("q", "error", "pattern"),
    [
        (
            95,
            ValueError,
            r"quantile takes q from 0 to 1, but got 95; for the 95th "
            r"percentile, pass 0\.95",
        ),
        (-0.5, ValueError, r"quantile takes q from 0 to 1, but got -0\.5$"),
        (nan, ValueError, r"quantile takes q from 0 to 1, but got NaN$"),
        ("0.5", TypeError, r"quantile takes a number, but got '0\.5' \(str\)"),
    ],
)
def test_quantile_refuses_a_fraction_outside_0_to_1(
    q: object, error: type[Exception], pattern: str
) -> None:
    with pytest.raises(error, match=pattern):
        RunningStats([1, 2], window=2).quantile(q)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("window", "error", "pattern"),
    [
        (0, ValueError, r"needs window to be 1 or more, but got 0"),
        (-3, ValueError, r"needs window to be 1 or more, but got -3"),
        (2.5, TypeError, r"needs window to be an int, but got 2\.5 \(float\)"),
        (True, TypeError, r"needs window to be an int, but got True \(bool\)"),
        ("3", TypeError, r"needs window to be an int, but got '3' \(str\)"),
    ],
)
def test_a_window_must_be_a_positive_int(
    window: object, error: type[Exception], pattern: str
) -> None:
    with pytest.raises(error, match=r"^RunningStats " + pattern + r"; pass the"):
        RunningStats(window=window)  # type: ignore[arg-type]


def test_windows_do_not_merge() -> None:
    window = RunningStats([1], window=3)
    whole_only = (
        r"merge combines whole-stream summaries only, made with RunningStats\(\), "
    )
    with pytest.raises(
        TypeError,
        match=whole_only + r"but was called on one made with RunningStats\(window=3\);",
    ):
        window.merge(RunningStats([1]))
    total = RunningStats([2])
    with pytest.raises(
        TypeError, match=whole_only + r"but got one made with RunningStats\(window=3\);"
    ):
        total.merge(window)
    assert total == RunningStats([2])


def test_a_whole_stream_is_not_a_source_of_values() -> None:
    with pytest.raises(
        TypeError, match=r"made with RunningStats\(\), which keeps no values to push"
    ):
        RunningStats(RunningStats([1]), window=2)


def test_a_window_state_lists_its_values_and_round_trips() -> None:
    stats = RunningStats([9, 1, 2, 4], window=3)
    state = stats.state()
    assert state == {
        "window": 3,
        "values": [1.0, 2.0, 4.0],
        "all_time_min": 1.0,
        "all_time_max": 9.0,
    }
    assert RunningStats.from_state(json.loads(json.dumps(state))) == stats
    assert RunningStats(window=3).state() == {"window": 3, "values": []}
    assert RunningStats.from_state({"window": 3, "values": []}) == RunningStats(
        window=3
    )


@pytest.mark.parametrize(
    ("state", "error", "pattern"),
    [
        ({"window": 2, "count": 1}, ValueError, r"the key 'count', but a window's"),
        ({"window": 0, "values": []}, ValueError, r"window to be 1 or more"),
        (
            {"window": 10**30, "values": []},
            ValueError,
            r"window to be at most \d+, but got 1000000000000000000000000000000; "
            r"pass a dict",
        ),
        (
            {"window": None, "values": []},
            TypeError,
            r"'window' to be an int of 1 or more, but got None",
        ),
        (
            {"window": 2, "values": [1, nan], "all_time_min": 1, "all_time_max": 2},
            ValueError,
            r"because every value must be finite, but value 1 is NaN",
        ),
        (
            {"window": 2, "values": [1, 10**400], "all_time_min": 1, "all_time_max": 2},
            OverflowError,
            r"from_state needs element 1 of 'values' to fit in a float",
        ),
        (
            {"window": 2, "values": [1], "all_time_min": -inf, "all_time_max": 2},
            ValueError,
            r"because all_time_min must be finite, but is -inf",
        ),
        ({"window": 2}, ValueError, r"needs the key 'values' in a window's"),
        ({"window": 2, "values": (1, 2)}, TypeError, r"'values' to be a list"),
        ({"window": 2, "values": [1, "2"]}, TypeError, r"element 1 is '2' \(str\)"),
        ({"window": 2, "values": [1]}, ValueError, r"the key 'all_time_min' when"),
        (
            {"window": 1, "values": [1, 2], "all_time_min": 1, "all_time_max": 2},
            ValueError,
            r"because a window of 1 cannot hold 2 values",
        ),
        (
            {"window": 2, "values": [1, 5], "all_time_min": 1, "all_time_max": 2},
            ValueError,
            r"every value must lie between all_time_min and all_time_max, but the "
            r"values run from 1\.0 to 5\.0, outside 1\.0 to 2\.0",
        ),
    ],
)
def test_from_state_refuses_a_window_state_that_state_never_gives(
    state: object, error: type[Exception], pattern: str
) -> None:
    with pytest.raises(error, match=pattern):
        RunningStats.from_state(state)  # type: ignore[arg-type]


def test_a_window_prints_as_code_that_rebuilds_it() -> None:
    assert repr(RunningStats(window=3)) == "RunningStats(window=3)"
    stats = RunningStats([9, 1, 2.5], window=2)
    assert repr(stats) == (
        "RunningStats.from_state({'window': 2, 'values': [1.0, 2.5], "
        "'all_time_min': 1.0, 'all_time_max': 9.0})"
    )
    assert eval(repr(stats)) == stats
    assert eval(repr(RunningStats(window=3))) == RunningStats(window=3)


def test_a_copy_of_a_window_is_exact_and_independent() -> None:
    stats = RunningStats(window=5)
    for i in range(23):
        stats.push(i * 0.1)
    for duplicate in (copy.copy(stats), copy.deepcopy(stats), RunningStats(stats)):
        assert duplicate.window == 5
        assert duplicate.mean.hex() == stats.mean.hex()
        assert duplicate.variance.hex() == stats.variance.hex()
        duplicate.push(100)
        assert stats.max < 100
    restored = pickle.loads(pickle.dumps(stats))
    assert restored == stats
    assert close(restored.variance, stats.variance)


# Half-lives.

# pandas.Series(EWM_VALUES).ewm(halflife=2).mean() and .var() at each step.
EWM_VALUES = [1.0, 5.0, 2.0, 8.0, 3.0]
EWM_MEANS = [
    1.0,
    3.3431457505076203,
    2.734590803390136,
    4.790861000676826,
    4.15369361251023,
]
EWM_VARIANCES = [
    nan,
    8.000000000000002,
    4.01138425474529,
    11.43541023429267,
    7.943575940711148,
]


def ewm_model(values: list[float], halflife: float) -> tuple[float, float]:
    """pandas' ewm(halflife=...) mean and var, from the weights."""
    n = len(values)
    weights = [2 ** (-(n - 1 - i) / halflife) for i in range(n)]
    total = math.fsum(weights)
    mean = math.fsum(w * v for w, v in zip(weights, values, strict=True)) / total
    if n < 2:
        return mean, nan
    biased = math.fsum(
        w * (v - mean) ** 2 for w, v in zip(weights, values, strict=True)
    )
    squares = math.fsum(w * w for w in weights)
    return mean, biased / total * total**2 / (total**2 - squares)


def test_the_load_example_weights_recent_samples_more() -> None:
    load = RunningStats(halflife=10)
    cpu_samples = [20.0] * 50 + [80.0] * 10
    load.push_many(cpu_samples)
    assert load.halflife == 10.0
    assert load.count == 60
    assert 20.0 < statistics.fmean(cpu_samples) < load.mean < 80.0
    assert close(load.mean, ewm_model(cpu_samples, 10)[0])


def test_a_half_life_matches_pandas_at_every_step() -> None:
    stats = RunningStats(halflife=2)
    for value, mean, variance in zip(EWM_VALUES, EWM_MEANS, EWM_VARIANCES, strict=True):
        stats.push(value)
        assert close(stats.mean, mean, 1e-14)
        if math.isnan(variance):
            assert math.isnan(stats.variance)
        else:
            assert close(stats.variance, variance, 1e-13)
    assert (stats.min, stats.max) == (1.0, 8.0)
    assert (stats.all_time_min, stats.all_time_max) == (1.0, 8.0)


def test_a_half_life_sum_is_weighted_and_its_count_is_every_value() -> None:
    stats = RunningStats([1.0, 0.0], halflife=1)
    assert stats.count == 2
    assert close(stats.sum, 0.5)
    assert close(stats.mean, 0.5 / 1.5)
    assert RunningStats([50.0], halflife=10).mean == 50.0


@pytest.mark.parametrize("read", ["skewness", "kurtosis"])
def test_a_half_life_has_no_shape(read: str) -> None:
    stats = RunningStats([1, 2, 4], halflife=5)
    with pytest.raises(
        TypeError,
        match=rf"^{read} is not kept by a summary made with "
        r"RunningStats\(halflife=5\.0\), .*; use RunningStats\(\) for the whole "
        r"stream, or RunningStats\(window=n\)",
    ):
        getattr(stats, read)


def test_a_half_life_keeps_no_values_and_does_not_merge() -> None:
    stats = RunningStats([1, 2, 4], halflife=5)
    stored = r"needs stored values, which a summary made with RunningStats\(halflife=5"
    with pytest.raises(TypeError, match=r"^slope " + stored):
        _ = stats.slope
    with pytest.raises(TypeError, match=r"^quantile " + stored):
        stats.quantile(0.5)
    with pytest.raises(TypeError, match=r"^values " + stored):
        stats.values()
    with pytest.raises(TypeError, match=r"got one made with RunningStats\(halflife="):
        RunningStats().merge(stats)
    with pytest.raises(TypeError, match=r"made with RunningStats\(halflife=5\.0\), "):
        RunningStats().push_many(stats)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("halflife", "error", "pattern"),
    [
        (0, ValueError, r"needs halflife to be positive and finite, but got 0"),
        (-2.5, ValueError, r"needs halflife to be positive and finite, but got -2\.5"),
        (inf, ValueError, r"needs halflife to be positive and finite, but got inf"),
        (nan, ValueError, r"needs halflife to be positive and finite, but got nan"),
        (
            10**400,
            ValueError,
            r"needs halflife to be positive and finite, but got 10{400}",
        ),
        ("10", TypeError, r"needs halflife to be a number, but got '10' \(str\)"),
        (True, TypeError, r"needs halflife to be a number, but got True \(bool\)"),
    ],
)
def test_a_half_life_must_be_positive_and_finite(
    halflife: object, error: type[Exception], pattern: str
) -> None:
    with pytest.raises(error, match=r"^RunningStats " + pattern + r"; pass the"):
        RunningStats(halflife=halflife)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("modes", "given"),
    [
        ({"window": 10, "halflife": 10}, "window and halflife"),
        ({"window": 10, "duration": 10}, "window and duration"),
        ({"duration": 10, "halflife": 10}, "duration and halflife"),
        (
            {"halflife": 10, "duration": 10, "window": 10},
            "window and duration and halflife",
        ),
    ],
)
def test_a_summary_has_one_mode(modes: dict[str, int], given: str) -> None:
    with pytest.raises(
        ValueError,
        match=r"^RunningStats takes one of window, duration and halflife, but got "
        + given
        + r", and a summary has one mode; keep the last n values with window=n, the "
        r"last s seconds with duration=s, or weight recent values more with "
        r"halflife=n$",
    ):
        RunningStats(**modes)  # type: ignore[arg-type]


def test_a_half_life_state_round_trips_exactly() -> None:
    stats = RunningStats([0.3, 1.7, 0.2, 9.0], halflife=2.5)
    state = stats.state()
    assert list(state) == [
        "halflife",
        "count",
        "weight",
        "weight_sq",
        "mean",
        "m2",
        "min",
        "max",
    ]
    rebuilt = RunningStats.from_state(json.loads(json.dumps(state)))
    assert rebuilt == stats
    rebuilt.push(4.0)
    stats.push(4.0)
    assert rebuilt.variance.hex() == stats.variance.hex()
    assert RunningStats(halflife=3).state() == {"halflife": 3.0, "count": 0}
    assert RunningStats(halflife=3) != RunningStats(halflife=4)


@pytest.mark.parametrize(
    ("state", "error", "pattern"),
    [
        (
            {"halflife": 2, "count": 1, "values": []},
            ValueError,
            r"a half-life summary's",
        ),
        (
            {"halflife": 0, "count": 0},
            ValueError,
            r"halflife to be positive and finite",
        ),
        ({"halflife": "2", "count": 0}, TypeError, r"halflife to be a number"),
        ({"halflife": 2, "count": 2}, ValueError, r"needs the key 'weight' when"),
        (
            {
                "halflife": 2,
                "count": 2,
                "weight": 0.5,
                "weight_sq": 0.5,
                "mean": 1,
                "m2": 0,
                "min": 1,
                "max": 1,
            },
            ValueError,
            r"weight and weight_sq must be at least 1, with weight_sq no more than "
            r"weight, but weight is 0\.5 and weight_sq is 0\.5",
        ),
    ],
)
def test_from_state_refuses_a_half_life_state_that_state_never_gives(
    state: object, error: type[Exception], pattern: str
) -> None:
    with pytest.raises(error, match=pattern):
        RunningStats.from_state(state)  # type: ignore[arg-type]


def test_a_half_life_prints_as_code_that_rebuilds_it() -> None:
    assert repr(RunningStats(halflife=10)) == "RunningStats(halflife=10.0)"
    assert repr(RunningStats(halflife=0.1)) == "RunningStats(halflife=0.1)"
    stats = RunningStats([1, 2], halflife=2)
    assert repr(stats).startswith(
        "RunningStats.from_state({'halflife': 2.0, 'count': 2"
    )
    for summary in (stats, RunningStats(halflife=2.5)):
        assert eval(repr(summary)) == summary
    assert copy.copy(stats) == stats
    assert pickle.loads(pickle.dumps(stats)) == stats


@settings(derandomize=True, max_examples=200, deadline=None)
@given(
    st.sampled_from([0.5, 1.0, 3.0, 20.0]),
    st.lists(st.lists(finite, min_size=1, max_size=10), max_size=10),
)
def test_a_half_life_matches_its_weighted_definition(
    halflife: float, batches: list[list[float]]
) -> None:
    stats = RunningStats(halflife=halflife)
    model: list[float] = []
    for batch in batches:
        stats.push_many(batch)
        model.extend(batch)
    assert stats.count == len(model)
    if not model:
        return
    mean, variance = ewm_model(model, halflife)
    scale = max(abs(v) for v in model)
    assert math.isclose(stats.mean, mean, abs_tol=1e-9 * scale)
    if len(model) >= 2 and min(model) != max(model):
        spread = (max(model) - min(model)) ** 2
        assert math.isclose(stats.variance, variance, abs_tol=1e-9 * max(spread, 1))


# Time windows.


class Clock:
    """A clock that a test moves by hand, in place of ``time.monotonic``."""

    def __init__(self) -> None:
        self.now = 1_000.0
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        return self.now


class TickingClock:
    """A clock that runs on a millisecond each time any thread reads it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ticks = 0

    def __call__(self) -> float:
        with self._lock:
            self._ticks += 1
            return self._ticks / 1_000


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    return clock


def same(a: object, b: object) -> bool:
    """Whether two reads agree, counting nan as itself."""
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or close(a, b)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def test_the_battery_example_reads_the_last_minute(clock: Clock) -> None:
    battery = RunningStats(duration=60.0)
    for seconds, level in [(0, 81.4), (30, 81.1), (60, 80.8), (90, 80.5)]:
        clock.now = 1_000.0 + seconds
        battery.push(level)
    assert battery.count == 2
    assert battery.values() == array.array("d", [80.8, 80.5])
    assert close(battery.mean, 80.65)
    assert close(battery.slope, -0.01)
    assert battery.all_time_max == 81.4
    clock.now += 45.0
    assert battery.values() == array.array("d", [80.5])
    clock.now += 15.0
    assert battery.count == 0
    assert math.isnan(battery.mean)
    assert battery.all_time_min == 80.5


def test_the_replay_example_ends_at_the_newest_record(clock: Clock) -> None:
    records = [(float(at), 20.0 + (at * 7) % 13) for at in range(0, 600, 5)]
    replay = RunningStats(duration=60.0)
    for at, latency in records:
        replay.push(latency, time=at)
    kept = [latency for at, latency in records if 595.0 - at < 60.0]
    assert len(kept) == 12
    assert replay.values().tolist() == kept
    assert close(
        replay.quantile(0.95), statistics.quantiles(kept, n=20, method="inclusive")[18]
    )
    assert clock.reads == 0


def test_a_window_timed_by_the_clock_is_read_as_of_each_call(clock: Clock) -> None:
    recent = RunningStats(duration=10)
    recent.push(1.0)
    clock.now = 1_004.0
    recent.push(3.0)
    assert (recent.count, recent.mean, recent.sum) == (2, 2.0, 4.0)
    clock.now = 1_009.5
    assert recent.count == 2
    # The first value is now 10 seconds old, and a value that old has left.
    clock.now = 1_010.0
    assert recent.count == 1
    assert (recent.min, recent.max, recent.all_time_min) == (3.0, 3.0, 1.0)
    assert recent.values() == array.array("d", [3.0])
    clock.now = 1_014.0
    assert recent.count == 0
    assert recent.sum == 0.0
    assert math.isnan(recent.mean)
    assert recent.state() == {
        "duration": 10.0,
        "times": [],
        "values": [],
        "all_time_min": 1.0,
        "all_time_max": 3.0,
        "timed_by": "clock",
    }


READS: dict[str, Callable[[RunningStats], object]] = {
    "count": lambda s: s.count,
    "sum": lambda s: s.sum,
    "mean": lambda s: s.mean,
    "variance": lambda s: s.variance,
    "stdev": lambda s: s.stdev,
    "min": lambda s: s.min,
    "max": lambda s: s.max,
    "coefficient_of_variation": lambda s: s.coefficient_of_variation,
    "skewness": lambda s: s.skewness,
    "kurtosis": lambda s: s.kurtosis,
    "slope": lambda s: s.slope,
    "quantile": lambda s: s.quantile(0.25),
    "quantile_many": lambda s: s.quantile_many([0.25, 0.5]),
    "values": lambda s: s.values().tolist(),
    "zscore": lambda s: s.zscore(9.0),
    "zscore_many": lambda s: s.zscore_many([9.0, 6.0]),
    "state": lambda s: s.state()["values"],
    "repr": lambda s: "'values': [6.0, 8.0]," in repr(s),
    "copy": lambda s: copy.copy(s).count,
    "pickle": lambda s: pickle.loads(pickle.dumps(s)).count,
    "another": lambda s: RunningStats(s, window=5).values().tolist(),
}


@pytest.mark.parametrize("read", READS)
def test_every_read_of_a_clock_window_lets_old_values_go_first(
    clock: Clock, read: str
) -> None:
    recent = RunningStats([1.0, 2.0, 4.0], duration=10)
    late = RunningStats(duration=10)
    clock.now = 1_005.0
    recent.push_many([6.0, 8.0])
    late.push_many([6.0, 8.0])
    clock.now = 1_012.0
    assert same(READS[read](recent), READS[read](late))
    assert READS["count"](recent) == 2


def test_a_window_timed_by_the_caller_ends_at_the_newest_time(clock: Clock) -> None:
    replay = RunningStats(duration=10)
    replay.push(1.0, time=100.0)
    replay.push(2.0, time=105)
    replay.push(3.0, time=Fraction(219, 2))
    assert replay.values() == array.array("d", [1.0, 2.0, 3.0])
    # The first value is now 10 seconds old.
    replay.push(4.0, 110.0)
    assert replay.values() == array.array("d", [2.0, 3.0, 4.0])
    clock.now += 1e6
    assert replay.count == 3
    replay.push(5.0, time=500.0)
    assert replay.values() == array.array("d", [5.0])
    assert (replay.all_time_min, replay.all_time_max) == (1.0, 5.0)
    assert clock.reads == 0


def test_times_may_be_equal_but_not_go_backwards() -> None:
    stats = RunningStats(duration=10)
    stats.push(1.0, time=5.0)
    stats.push(2.0, time=5.0)
    with pytest.raises(
        ValueError,
        match=r"^push takes a time no earlier than the newest value's, 5\.0, but got "
        r"time=4\.5; push values in time order, sorting them first if they can "
        r"arrive late$",
    ):
        stats.push(3.0, time=4.5)
    assert stats.values() == array.array("d", [1.0, 2.0])
    assert stats.state()["times"] == [5.0, 5.0]


def test_the_first_push_decides_how_a_time_window_is_timed(clock: Clock) -> None:
    again = r", or clear\(\) the summary to start again$"
    by_clock = RunningStats(duration=10)
    by_clock.push(1.0)
    with pytest.raises(
        ValueError,
        match=r"^push got time=5\.0, but this summary's values are timed by the "
        r"clock, since the first came without a time; give every push a time or none"
        + again,
    ):
        by_clock.push(2.0, time=5.0)
    with pytest.raises(
        ValueError,
        match=r"^push_many got times, but this summary's values are timed by the "
        r"clock, since the first came without a time; give every push a time or none"
        + again,
    ):
        by_clock.push_many([2.0], times=[5.0])
    assert by_clock.values() == array.array("d", [1.0])

    by_caller = RunningStats(duration=10)
    by_caller.push(1.0, time=5.0)
    for push, call in [
        (lambda: by_caller.push(2.0), "push"),
        (lambda: by_caller.push(2.0, time=None), "push"),
        (lambda: by_caller.push_many([2.0]), "push_many"),
    ]:
        with pytest.raises(
            ValueError,
            match=f"^{call} needs a time for each value here, because the clock does "
            r"not time this summary: its values were pushed with times of their own, "
            r"or it is a snapshot\(\), whose times are readings of time\.monotonic\(\)"
            r"; give every push a time on the same scale" + again,
        ):
            push()
    assert by_caller.values() == array.array("d", [1.0])


class Nosy:
    """A time that reads the summary whenever it is converted or printed."""

    def __init__(self, stats: RunningStats) -> None:
        self.stats = stats

    def __float__(self) -> float:
        return float(self.stats.count)

    def __repr__(self) -> str:
        return f"Nosy({self.stats.count})"


def test_a_time_or_a_clock_may_use_the_summary_it_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Any of these would never return if it ran while the summary was locked.
    by_caller = RunningStats(duration=10)
    by_caller.push(1.0, time=Nosy(by_caller))  # type: ignore[arg-type]
    by_caller.push_many([2.0], times=[Nosy(by_caller)])  # type: ignore[list-item]
    assert by_caller.state()["times"] == [0.0, 1.0]

    by_clock = RunningStats(duration=10)
    monkeypatch.setattr(time, "monotonic", lambda: len(repr(copy.copy(by_caller))))
    by_clock.push(1.0)
    with pytest.raises(ValueError, match=r"^push got time=Nosy\(1\), but this"):
        by_clock.push(2.0, time=Nosy(by_clock))  # type: ignore[arg-type]

    def clock() -> float:
        by_clock.clear()
        return 5.0

    # The clock empties the summary here, so the push that asked is its first.
    monkeypatch.setattr(time, "monotonic", clock)
    by_clock.push(3.0)
    assert by_clock.count == 0
    assert by_clock.state() == {"duration": 10.0}


def test_clear_lets_the_next_push_decide_again(clock: Clock) -> None:
    stats = RunningStats(duration=10)
    stats.push(1.0)
    clock.now += 60.0
    assert stats.count == 0
    # Emptied by the clock, it is still timed by it.
    with pytest.raises(ValueError, match="timed by the clock"):
        stats.push(2.0, time=5.0)
    stats.clear()
    assert stats.state() == {"duration": 10.0}
    assert math.isnan(stats.all_time_min)
    stats.push(2.0, time=5.0)
    assert stats.state()["timed_by"] == "caller"
    stats.clear()
    stats.push(3.0)
    assert stats.state()["timed_by"] == "clock"
    assert stats.duration == 10.0


def test_a_refused_push_decides_nothing(clock: Clock) -> None:
    stats = RunningStats(duration=10)
    with pytest.raises(ValueError, match=r"^push cannot take float\('nan'\)"):
        stats.push(nan)
    with pytest.raises(ValueError, match=r"^push cannot take time=float\('inf'\)"):
        stats.push(1.0, time=inf)
    with pytest.raises(ValueError, match=r"^push_many cannot take float\('nan'\) at"):
        stats.push_many([1.0, nan], times=[1.0, 2.0])
    stats.push_many([])
    stats.push_many([], times=[])
    assert stats.state() == {"duration": 10.0}
    stats.push(1.0, time=3.0)
    assert stats.state()["timed_by"] == "caller"


def test_push_many_gives_a_batch_one_reading_of_the_clock(clock: Clock) -> None:
    stats = RunningStats(duration=10)
    stats.push_many([1.0, 2.0, 3.0])
    assert clock.reads == 1
    assert stats.state()["times"] == [1_000.0, 1_000.0, 1_000.0]
    clock.now = 1_009.0
    stats.push_many(array.array("d", [4.0]))
    assert stats.count == 4
    clock.now = 1_010.0
    assert stats.values() == array.array("d", [4.0])


def test_push_many_takes_a_time_for_each_value() -> None:
    stats = RunningStats(duration=10)
    stats.push_many([1.0, 2.0, 3.0], times=[0.0, 4.0, 8.0])
    stats.push_many(array.array("d", [4.0, 5.0]), array.array("d", [12.0, 12.0]))
    stats.push_many((6.0,), times=range(13, 14))
    assert stats.values() == array.array("d", [2.0, 3.0, 4.0, 5.0, 6.0])
    assert stats.state()["times"] == [4.0, 8.0, 12.0, 12.0, 13.0]
    one_by_one = RunningStats(duration=10)
    for value, at in zip(range(1, 7), [0.0, 4.0, 8.0, 12.0, 12.0, 13.0], strict=True):
        one_by_one.push(value, time=at)
    assert one_by_one == stats
    assert close(one_by_one.variance, stats.variance)


def test_a_large_block_with_times_is_summarised_in_one_call() -> None:
    values = array.array("d", (i % 97 for i in range(50_000)))
    times = array.array("d", (i * 0.01 for i in range(50_000)))
    stats = RunningStats(duration=100)
    stats.push_many(values, times)
    kept = values[-10_000:]
    assert stats.count == 10_000
    assert stats.values() == kept
    assert close(stats.mean, statistics.fmean(kept))
    assert close(stats.variance, statistics.variance(kept), 1e-12)
    assert stats.all_time_max == 96.0


TIME_FIX = (
    r"; for a datetime pass its timestamp\(\), for a timedelta its "
    r"total_seconds\(\), and for NumPy's dates subtract a start and divide by "
    r"np\.timedelta64\(1, 's'\)$"
)


@pytest.mark.parametrize(
    ("values", "times", "error", "pattern"),
    [
        (
            [1, 2],
            [8],
            ValueError,
            r"^push_many takes one time for each value, but values holds 2 and times "
            r"holds 1; nothing was pushed$",
        ),
        (
            [1, 2],
            [8, 7.5],
            ValueError,
            r"^push_many takes times that never go backwards, but the time at index "
            r"1 is 7\.5, earlier than the time before it, 8\.0; nothing was pushed; "
            r"sort the values by time first$",
        ),
        (
            [1, 2],
            [6.5, 9],
            ValueError,
            r"but the time at index 0 is 6\.5, earlier than the newest value's, 7\.0; "
            r"nothing was pushed",
        ),
        (
            [1, 2],
            [8, nan],
            ValueError,
            r"^push_many cannot take the time float\('nan'\) at index 1, because a "
            r"time window lets values go by their times; nothing was pushed; give "
            r"the seconds at which the value was read$",
        ),
        (
            [1, inf],
            [8, 9],
            ValueError,
            r"^push_many cannot take float\('inf'\) at index 1.*; nothing was pushed",
        ),
        (
            [1, 2],
            9,
            TypeError,
            r"^push_many takes times as an iterable of numbers, but got 9 \(int\); to "
            r"add one value at that time, call push\(value, time=9\)$",
        ),
        (
            [1, 2],
            "89",
            TypeError,
            r"^push_many takes times as an iterable of numbers, but got one str, "
            r"'89' \(str\); convert the text to numbers first$",
        ),
        (
            [1, 2],
            [8, "9"],
            TypeError,
            r"^push_many takes times as numbers of seconds, but time 1 is '9' \(str\); "
            r"nothing was pushed" + TIME_FIX,
        ),
        (
            [1, 2],
            [8, datetime(2026, 12, 26, tzinfo=UTC)],
            TypeError,
            r"^push_many takes times as numbers of seconds, but time 1 is "
            r"datetime\.datetime\(.*\) \(datetime\); nothing was pushed" + TIME_FIX,
        ),
        (
            [1, 2],
            [8, 10**400],
            OverflowError,
            r"^push_many takes times as numbers of seconds that fit in a float, at "
            r"most about 1\.8e308, but time 1 is 1000.*\(int\); nothing was pushed$",
        ),
    ],
)
def test_push_many_refuses_times_it_cannot_use_and_pushes_nothing(
    values: list[float], times: object, error: type[Exception], pattern: str
) -> None:
    stats = RunningStats(duration=10)
    stats.push(0.0, time=7.0)
    before = stats.state()
    with pytest.raises(error, match=pattern):
        stats.push_many(values, times=times)  # type: ignore[arg-type]
    assert stats.state() == before


@pytest.mark.parametrize(
    ("at", "error", "pattern"),
    [
        (
            "now",
            TypeError,
            r"^push takes time as a number of seconds, as time\.monotonic\(\) gives, "
            r"but got 'now' \(str\)" + TIME_FIX,
        ),
        (
            timedelta(seconds=3),
            TypeError,
            r"but got datetime\.timedelta\(seconds=3\) \(timedelta\); for a datetime",
        ),
        (
            nan,
            ValueError,
            r"^push cannot take time=float\('nan'\), because a time window lets "
            r"values go by their times; give the seconds at which the value was read$",
        ),
        (-inf, ValueError, r"^push cannot take time=float\('-inf'\), because"),
        (
            10**400,
            OverflowError,
            r"^push takes a time that fits in a float, at most about 1\.8e308, but "
            r"got 1000.*\(int\); count the seconds from a later start$",
        ),
    ],
)
def test_push_refuses_a_time_it_cannot_use(
    at: object, error: type[Exception], pattern: str
) -> None:
    stats = RunningStats(duration=10)
    stats.push(0.0, time=7.0)
    before = stats.state()
    with pytest.raises(error, match=pattern):
        stats.push(1.0, time=at)  # type: ignore[arg-type]
    assert stats.state() == before


def test_a_numpy_date_is_refused_by_its_type() -> None:
    # As the next test, where NumPy is not installed.
    date = type("datetime64", (), {"__module__": "numpy", "__float__": lambda _: 1e18})
    stats = RunningStats(duration=60)
    with pytest.raises(TypeError, match=r"^push takes time as a number of seconds"):
        stats.push(1.0, time=date())
    with pytest.raises(TypeError, match=r"^push_many takes times as numbers of sec"):
        stats.push_many([1.0], times=[date()])
    assert stats.state() == {"duration": 60.0}


def test_numpy_times_in_nanoseconds_are_refused() -> None:
    # float() takes these, as so many nanoseconds, and refuses other units.
    np = pytest.importorskip("numpy")
    start = np.datetime64("2026-12-26T00:00:00", "ns")
    dates = start + np.arange(3) * np.timedelta64(1, "s")
    stats = RunningStats(duration=60)
    for at in (dates[1], dates[1] - start, dates[1].astype("datetime64[s]")):
        with pytest.raises(TypeError, match=r"^push takes time as a number of sec"):
            stats.push(1.0, time=at)
    for times in (dates, dates - start, list(dates), dates.astype("datetime64[ms]")):
        with pytest.raises(
            TypeError,
            match=r"^push_many takes times as numbers of seconds, but time 0 is "
            r".*; nothing was pushed" + TIME_FIX,
        ):
            stats.push_many([1.0, 2.0, 3.0], times=times)
    assert stats.state() == {"duration": 60.0}
    # As the message says to.
    stats.push_many([1.0, 2.0, 3.0], (dates - start) / np.timedelta64(1, "s"))
    stats.push(4.0, np.float64(3.0))
    stats.push(5.0, np.int64(4))
    assert stats.state()["times"] == [0.0, 1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize(
    ("stats", "made"),
    [
        (RunningStats([1, 2]), r"RunningStats\(\)"),
        (RunningStats([1, 2], window=3), r"RunningStats\(window=3\)"),
        (RunningStats([1, 2], halflife=2), r"RunningStats\(halflife=2\.0\)"),
    ],
)
def test_only_a_time_window_takes_times(stats: RunningStats, made: str) -> None:
    fix = (
        r" out, or make the summary with RunningStats\(duration=s\) to keep the last "
        r"s seconds$"
    )
    before = stats.state()
    with pytest.raises(
        TypeError,
        match=r"^push takes time only in a time window, but this summary was made "
        + f"with {made}; leave it"
        + fix,
    ):
        stats.push(3, time=5.0)
    with pytest.raises(
        TypeError,
        match=r"^push_many takes times only in a time window, but this summary was "
        + f"made with {made}; leave them"
        + fix,
    ):
        stats.push_many([3, 4], times=[5.0, 6.0])
    assert stats.state() == before
    stats.push(3, time=None)
    stats.push_many([4], times=None)
    assert stats.max == 4.0


def test_a_time_window_starts_with_values_timed_by_the_clock(clock: Clock) -> None:
    stats = RunningStats([1, 2, 3], duration=10)
    assert stats.state() == {
        "duration": 10.0,
        "times": [1_000.0, 1_000.0, 1_000.0],
        "values": [1.0, 2.0, 3.0],
        "all_time_min": 1.0,
        "all_time_max": 3.0,
        "timed_by": "clock",
    }
    assert stats.duration == 10.0
    assert isinstance(stats.duration, float)
    assert stats.window is None
    assert stats.halflife is None
    for other in (RunningStats(), RunningStats(window=3), RunningStats(halflife=3)):
        assert other.duration is None
    assert RunningStats(duration=0.25).duration == 0.25
    assert RunningStats(duration=None, window=None, halflife=None) == RunningStats()


@pytest.mark.parametrize(
    ("duration", "error", "pattern"),
    [
        (0, ValueError, r"needs duration to be positive and finite, but got 0"),
        (-1.5, ValueError, r"needs duration to be positive and finite, but got -1\.5"),
        (nan, ValueError, r"needs duration to be positive and finite, but got nan"),
        (inf, ValueError, r"needs duration to be positive and finite, but got inf"),
        (
            10**400,
            ValueError,
            r"needs duration to be positive and finite, but got 1000",
        ),
        (
            "60",
            TypeError,
            r"needs duration to be a number of seconds, but got '60' \(str\)",
        ),
        (
            True,
            TypeError,
            r"needs duration to be a number of seconds, but got True \(bool\)",
        ),
        (
            timedelta(minutes=1),
            TypeError,
            r"needs duration to be a number of seconds, but got "
            r"datetime\.timedelta\(seconds=60\) \(timedelta\)",
        ),
    ],
)
def test_a_duration_must_be_positive_and_finite(
    duration: object, error: type[Exception], pattern: str
) -> None:
    with pytest.raises(error, match=r"^RunningStats " + pattern) as caught:
        RunningStats(duration=duration)  # type: ignore[arg-type]
    assert str(caught.value).endswith(
        "; pass the seconds a value stays, such as duration=60.0, and for a "
        "timedelta its total_seconds()"
    )


def test_a_time_window_is_a_source_of_values(clock: Clock) -> None:
    replay = RunningStats(duration=10)
    replay.push_many([1.0, 2.0, 3.0], times=[0, 5, 12])
    assert RunningStats(replay) == replay
    assert RunningStats(replay, window=1).values() == array.array("d", [3.0])
    retimed = RunningStats(replay, duration=5)
    assert retimed.state()["times"] == [1_000.0, 1_000.0]
    assert retimed.state()["timed_by"] == "clock"
    total = RunningStats()
    total.push_many(replay)
    assert total == RunningStats([2.0, 3.0])


def test_slope_in_a_time_window_is_the_change_per_second() -> None:
    stats = RunningStats(duration=100)
    stats.push_many([3.0, 4.0, 7.0], times=[10.0, 10.5, 12.0])
    assert close(stats.slope, 2.0)
    assert math.isnan(RunningStats(duration=100).slope)
    together = RunningStats(duration=100)
    together.push_many([1.0, 5.0], times=[2.0, 2.0])
    assert math.isnan(together.slope)
    together.push(5.0, time=4.0)
    assert close(together.slope, 1.0)


def test_a_time_window_reads_as_a_window_of_the_same_values() -> None:
    timed = RunningStats(duration=100)
    timed.push_many(SKEWED, times=range(len(SKEWED)))
    counted = RunningStats(SKEWED, window=len(SKEWED))
    for name, read in READS.items():
        if name not in {"state", "repr"}:
            assert same(read(timed), read(counted)), name
    assert close(timed.skewness, SKEWED_SKEWNESS)
    assert close(timed.kurtosis, SKEWED_KURTOSIS)
    with pytest.raises(ValueError, match=r"^quantile takes q from 0 to 1, but got 95"):
        timed.quantile(95)


def test_time_windows_do_not_merge() -> None:
    window = RunningStats(duration=10)
    window.push(1.0, time=0.0)
    whole_only = (
        r"merge combines whole-stream summaries only, made with RunningStats\(\), "
    )
    with pytest.raises(
        TypeError,
        match=whole_only
        + r"but was called on one made with RunningStats\(duration=10\.0\);",
    ):
        window.merge(RunningStats([1]))
    total = RunningStats([2])
    with pytest.raises(
        TypeError,
        match=whole_only + r"but got one made with RunningStats\(duration=10\.0\);",
    ):
        total.merge(window)
    assert total == RunningStats([2])


def test_a_time_window_state_holds_its_times_and_round_trips() -> None:
    replay = RunningStats(duration=10)
    replay.push_many([9, 1, 2, 4], times=[0, 20, 21, 25])
    state = replay.state()
    assert state == {
        "duration": 10.0,
        "times": [20.0, 21.0, 25.0],
        "values": [1.0, 2.0, 4.0],
        "all_time_min": 1.0,
        "all_time_max": 9.0,
        "timed_by": "caller",
    }
    assert list(state) == [
        "duration",
        "times",
        "values",
        "all_time_min",
        "all_time_max",
        "timed_by",
    ]
    rebuilt = RunningStats.from_state(json.loads(json.dumps(state)))
    assert rebuilt == replay
    rebuilt.push(5, time=30)
    assert rebuilt.values() == array.array("d", [2.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="needs a time for each value"):
        rebuilt.push(5)
    assert RunningStats(duration=10).state() == {"duration": 10.0}
    assert RunningStats.from_state({"duration": 10}) == RunningStats(duration=10)


def test_a_rebuilt_clock_window_goes_on_by_the_clock(clock: Clock) -> None:
    recent = RunningStats([1.0], duration=10)
    clock.now = 1_004.0
    rebuilt = RunningStats.from_state(recent.state())
    assert rebuilt == recent
    rebuilt.push(2.0)
    assert rebuilt.state()["times"] == [1_000.0, 1_004.0]
    clock.now = 1_010.0
    assert rebuilt.values() == array.array("d", [2.0])
    with pytest.raises(ValueError, match="timed by the clock"):
        rebuilt.push(3.0, time=1_011.0)


def test_a_clock_window_equals_its_copy_while_the_clock_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A value that leaves between two readings of the clock would be in one
    # side of a comparison and not in the other.
    monkeypatch.setattr(time, "monotonic", TickingClock())
    stats = RunningStats(duration=0.05)
    for _ in range(200):
        stats.push(1.0)
        twin = copy.copy(stats)
        assert twin == stats
        assert stats == twin
        assert stats == RunningStats.from_state(stats.state())
    assert stats != RunningStats(window=3)
    assert RunningStats(window=3) != stats


def test_time_windows_are_equal_when_timed_alike(clock: Clock) -> None:
    by_clock = RunningStats([1.0], duration=10)
    by_caller = RunningStats(duration=10)
    by_caller.push(1.0, time=1_000.0)
    assert by_clock.state()["times"] == by_caller.state()["times"]
    assert by_clock != by_caller
    assert by_clock == RunningStats([1.0], duration=10)
    later = RunningStats(duration=10)
    later.push(1.0, time=1_001.0)
    assert by_caller != later
    assert RunningStats(duration=10) != RunningStats(duration=11)
    assert RunningStats(duration=10) != RunningStats(window=10)
    assert RunningStats(duration=10) != RunningStats(halflife=10)


PUSHED = {
    "duration": 10.0,
    "times": [1.0, 2.0],
    "values": [5.0, 6.0],
    "all_time_min": 5.0,
    "all_time_max": 6.0,
    "timed_by": "caller",
}
PUSHED_TO = r" in the state of a time window that has been pushed to"


def without(key: str) -> dict[str, object]:
    return {k: v for k, v in PUSHED.items() if k != key}


@pytest.mark.parametrize(
    ("state", "error", "pattern"),
    [
        (
            {"duration": 10.0, "window": 3},
            ValueError,
            r"from_state got the key 'duration', but a window's state has the keys "
            r"window, values, all_time_min, all_time_max",
        ),
        (
            {"duration": 10.0, "count": 1},
            ValueError,
            r"from_state got the key 'count', but a time window's state has the keys "
            r"duration, times, values, all_time_min, all_time_max, timed_by",
        ),
        (
            {"duration": 0},
            ValueError,
            r"from_state needs duration to be positive and finite, but got 0",
        ),
        (
            {"duration": "10"},
            TypeError,
            r"from_state needs duration to be a number of seconds, but got '10' "
            r"\(str\)",
        ),
        (
            without("times"),
            ValueError,
            r"from_state needs the key 'times' in a time window's state",
        ),
        (
            without("values"),
            ValueError,
            r"from_state needs the key 'values' in a time window's state",
        ),
        (
            without("all_time_min"),
            ValueError,
            r"from_state needs the key 'all_time_min'" + PUSHED_TO,
        ),
        (
            without("all_time_max"),
            ValueError,
            r"from_state needs the key 'all_time_max'" + PUSHED_TO,
        ),
        (
            without("timed_by"),
            ValueError,
            r"from_state needs the key 'timed_by'" + PUSHED_TO,
        ),
        (
            PUSHED | {"timed_by": "sundial"},
            ValueError,
            r"from_state needs 'timed_by' to be 'clock' or 'caller', but got "
            r"'sundial' \(str\)",
        ),
        (
            PUSHED | {"timed_by": 2},
            ValueError,
            r"from_state needs 'timed_by' to be 'clock' or 'caller', but got 2 \(int\)",
        ),
        (
            PUSHED | {"times": (1.0, 2.0)},
            TypeError,
            r"from_state needs 'times' to be a list of floats, but got \(1\.0, 2\.0\) "
            r"\(tuple\)",
        ),
        (
            PUSHED | {"times": [1.0, "2"]},
            TypeError,
            r"from_state needs 'times' to hold floats, but element 1 is '2' \(str\)",
        ),
        (
            PUSHED | {"values": [5.0, True]},
            TypeError,
            r"from_state needs 'values' to hold floats, but element 1 is True "
            r"\(bool\)",
        ),
        (
            PUSHED | {"times": [1.0, 10**400]},
            OverflowError,
            r"from_state needs element 1 of 'times' to fit in a float, at most about "
            r"1\.8e308, but got 1000.*\(int\)",
        ),
        (
            PUSHED | {"all_time_max": "6"},
            TypeError,
            r"from_state needs 'all_time_max' to be a float, but got '6' \(str\)",
        ),
        (
            PUSHED | {"times": [1.0]},
            ValueError,
            r"because times and values must be equally long, but times holds 1 and "
            r"values holds 2",
        ),
        (
            PUSHED | {"times": [1.0, inf]},
            ValueError,
            r"because every time must be finite, but time 1 is inf",
        ),
        (
            PUSHED | {"values": [5.0, nan]},
            ValueError,
            r"because every value must be finite, but value 1 is NaN",
        ),
        (
            PUSHED | {"times": [2.0, 1.0]},
            ValueError,
            r"because times cannot go backwards, but time 1 is 1\.0, after 2\.0",
        ),
        (
            PUSHED | {"times": [1.0, 11.0]},
            ValueError,
            r"because every time must be less than duration before the newest, but "
            r"the oldest is 1\.0, the newest is 11\.0 and duration is 10\.0",
        ),
        (
            PUSHED | {"all_time_min": 5.5},
            ValueError,
            r"because every value must lie between all_time_min and all_time_max, "
            r"but the values run from 5\.0 to 6\.0, outside 5\.5 to 6\.0",
        ),
        (
            PUSHED | {"times": [], "values": [], "all_time_min": 7.0},
            ValueError,
            r"because all_time_min cannot be above all_time_max, but they are 7\.0 "
            r"and 6\.0",
        ),
        (
            PUSHED | {"all_time_max": inf},
            ValueError,
            r"because all_time_max must be finite, but is inf",
        ),
    ],
)
def test_from_state_refuses_a_time_window_state_that_state_never_gives(
    state: object, error: type[Exception], pattern: str
) -> None:
    with pytest.raises(error, match=pattern) as caught:
        RunningStats.from_state(state)  # type: ignore[arg-type]
    assert str(caught.value).endswith("; pass a dict that state() returned")


def test_a_time_window_prints_as_code_that_rebuilds_it(clock: Clock) -> None:
    assert repr(RunningStats(duration=60)) == "RunningStats(duration=60.0)"
    assert repr(RunningStats(duration=0.5)) == "RunningStats(duration=0.5)"
    replay = RunningStats(duration=10)
    replay.push_many([9, 1, 2.5], times=[0, 20, 21])
    assert repr(replay) == (
        "RunningStats.from_state({'duration': 10.0, 'times': [20.0, 21.0], "
        "'values': [1.0, 2.5], 'all_time_min': 1.0, 'all_time_max': 9.0, "
        "'timed_by': 'caller'})"
    )
    recent = RunningStats([1.0], duration=10)
    assert "'timed_by': 'clock'" in repr(recent)
    cleared = RunningStats([1.0], duration=10)
    cleared.clear()
    assert repr(cleared) == "RunningStats(duration=10.0)"
    for summary in (replay, recent, cleared, RunningStats(duration=1e-3)):
        assert eval(repr(summary)) == summary


def test_a_copy_of_a_time_window_is_exact_and_independent() -> None:
    stats = RunningStats(duration=2.5)
    for i in range(23):
        stats.push(i * 0.1, time=i * 0.5)
    assert stats.count == 5
    for duplicate in (copy.copy(stats), copy.deepcopy(stats), RunningStats(stats)):
        assert duplicate == stats
        assert duplicate.duration == 2.5
        assert duplicate.mean.hex() == stats.mean.hex()
        assert duplicate.variance.hex() == stats.variance.hex()
        duplicate.push(100, time=11.5)
        assert stats.max < 100
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(stats, protocol))
        assert restored == stats
        assert close(restored.variance, stats.variance)
        restored.push(100, time=11.5)
        assert restored.count == 5


def test_a_subclass_keeps_its_time_window(clock: Clock) -> None:
    assert repr(Latency(duration=10)) == "Latency(duration=10.0)"
    stats = Latency([1, 2], duration=10)
    assert repr(stats).startswith("Latency.from_state({'duration': 10.0, ")
    for made in (
        Latency.from_state(stats.state()),
        pickle.loads(pickle.dumps(stats)),
        copy.copy(stats),
        copy.deepcopy(stats),
    ):
        assert type(made) is Latency
        assert made == stats


def test_the_clock_is_looked_up_at_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    stats = RunningStats(duration=10)
    monkeypatch.setattr(time, "monotonic", lambda: 50.0)
    stats.push(1.0)
    monkeypatch.setattr(time, "monotonic", lambda: 55)
    stats.push(2.0)
    assert stats.state()["times"] == [50.0, 55.0]
    monkeypatch.setattr(time, "monotonic", lambda: 60.0)
    assert stats.values() == array.array("d", [2.0])


def test_a_clock_that_gives_no_time_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    stats = RunningStats(duration=10)
    needs = (
        r"^a time window timed by the clock needs time\.monotonic\(\) to return "
        r"seconds as a finite float, but it returned "
    )
    monkeypatch.setattr(time, "monotonic", lambda: "soon")
    with pytest.raises(TypeError, match=needs + r"'soon' \(str\); a clock put in"):
        stats.push(1.0)
    monkeypatch.setattr(time, "monotonic", lambda: nan)
    with pytest.raises(TypeError, match=needs + r"nan \(float\)"):
        stats.push_many([1.0])

    def stopped() -> float:
        raise RuntimeError("the clock has stopped")

    monkeypatch.setattr(time, "monotonic", stopped)
    with pytest.raises(RuntimeError, match="the clock has stopped"):
        stats.push(1.0)
    assert stats.state() == {"duration": 10.0}
    monkeypatch.setattr(time, "monotonic", lambda: 50.0)
    stats.push(1.0)
    monkeypatch.setattr(time, "monotonic", stopped)
    with pytest.raises(RuntimeError, match="the clock has stopped"):
        _ = stats.count
    monkeypatch.setattr(time, "monotonic", lambda: 51.0)
    assert stats.count == 1


def test_a_clock_read_out_of_order_takes_the_newest_time(clock: Clock) -> None:
    # Two threads can read the clock in one order and push in the other.
    stats = RunningStats(duration=10)
    stats.push(1.0)
    clock.now = 998.0
    stats.push(2.0)
    stats.push_many([3.0])
    assert stats.state()["times"] == [1_000.0, 1_000.0, 1_000.0]
    assert stats.count == 3
    clock.now = 1_010.0
    assert stats.count == 0


def test_only_a_window_timed_by_the_clock_reads_it(clock: Clock) -> None:
    replay = RunningStats(duration=10)
    replay.push(1, time=1)
    replay.push_many([2], times=[2])
    never_pushed = RunningStats(duration=10)
    for stats in (
        RunningStats([1, 2]),
        RunningStats([1, 2], window=2),
        RunningStats([1, 2], halflife=2),
        replay,
        never_pushed,
    ):
        if stats.duration is None:
            stats.push(3)
            stats.push_many([4])
        assert stats.count >= 0
        assert stats.state()
        assert repr(stats)
        assert copy.copy(stats) == stats
        assert pickle.loads(pickle.dumps(stats)) == stats
    assert clock.reads == 0
    never_pushed.push(1)
    assert clock.reads == 1


def a_fitted_slope(times: list[float], values: list[float]) -> float:
    """The least-squares trend, exactly, then rounded once."""
    xs = [Fraction(at) for at in times]
    ys = [Fraction(value) for value in values]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    spread = sum((x - mean_x) ** 2 for x in xs)
    if spread == 0:
        return nan
    return float(
        sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / spread
    )


@contextmanager
def a_clock_at(start: float) -> Iterator[Clock]:
    clock = Clock()
    clock.now = start
    with mock.patch.object(time, "monotonic", clock):
        yield clock


gaps = st.sampled_from([0.0, 0.0, 0.25, 0.5, 1.0, 3.0])


@settings(derandomize=True, max_examples=300, deadline=None)
@given(
    st.sampled_from([0.5, 1.0, 3.0, 20.0]),
    st.sampled_from([0.0, 1.7e9]),
    st.booleans(),
    st.lists(
        st.tuples(st.lists(st.tuples(gaps, finite), max_size=8), gaps),
        max_size=20,
    ),
)
def test_a_time_window_matches_a_list_and_the_statistics_module(
    duration: float,
    start: float,
    by_clock: bool,
    steps: list[tuple[list[tuple[float, float]], float]],
) -> None:
    stats = RunningStats(duration=duration)
    model: list[tuple[float, float]] = []
    extremes: list[float] = []
    with a_clock_at(start) as clock:
        now = start
        for batch, pause in steps:
            values = [value for _, value in batch]
            if by_clock:
                # A batch shares one reading, and the clock runs on between
                # a push and the reads after it.
                clock.now = now = now + sum(gap for gap, _ in batch)
                model.extend((now, value) for value in values)
                if len(values) == 1:
                    stats.push(values[0])
                else:
                    stats.push_many(values)
                clock.now = now = now + pause
            else:
                times = []
                for gap, _ in batch:
                    now += gap
                    times.append(now)
                model.extend(zip(times, values, strict=True))
                if len(values) == 1:
                    stats.push(values[0], time=times[0])
                else:
                    stats.push_many(values, times=times)
            extremes.extend(values)
            model = [(at, value) for at, value in model if now - at < duration]
            kept = [value for _, value in model]
            assert stats.values().tolist() == kept
            assert stats.count == len(kept)
            state = stats.state()
            assert state.get("times", []) == [at for at, _ in model]
            assert RunningStats.from_state(state) == stats
            if not extremes:
                assert state == {"duration": duration}
                continue
            assert state["timed_by"] == ("clock" if by_clock else "caller")
            assert (stats.all_time_min, stats.all_time_max) == (
                min(extremes),
                max(extremes),
            )
            if not kept:
                assert math.isnan(stats.mean)
                continue
            scale = max(abs(value) for value in kept)
            assert math.isclose(
                stats.mean, statistics.fmean(kept), abs_tol=1e-9 * scale
            )
            assert (stats.min, stats.max) == (min(kept), max(kept))
            if len(kept) >= 2:
                spread = (max(kept) - min(kept)) ** 2
                variance = statistics.variance(kept)
                assert math.isclose(
                    stats.variance, variance, abs_tol=1e-9 * max(spread, 1)
                )
                median = statistics.quantiles(kept, n=2, method="inclusive")[0]
                assert math.isclose(stats.quantile(0.5), median, abs_tol=1e-9 * scale)
            fitted = a_fitted_slope([at for at, _ in model], kept)
            if math.isnan(fitted):
                assert math.isnan(stats.slope)
            else:
                # Times that differ are at least a quarter of a second apart.
                assert math.isclose(stats.slope, fitted, abs_tol=4e-9 * max(scale, 1))
        if by_clock and extremes:
            clock.now += duration
            assert stats.count == 0


# Protocols.


def test_the_state_is_plain_numbers_that_json_round_trips() -> None:
    stats = RunningStats(SKEWED)
    state = stats.state()
    assert list(state) == ["count", "mean", "m2", "m3", "m4", "min", "max"]
    assert RunningStats.from_state(json.loads(json.dumps(state))) == stats
    assert RunningStats().state() == {"count": 0}
    assert RunningStats.from_state({"count": 0}) == RunningStats()


def test_a_rebuilt_summary_reads_exactly_and_grows_alike() -> None:
    stats = RunningStats([0.1, 0.7, 0.2])
    rebuilt = RunningStats.from_state(stats.state())
    assert (rebuilt.mean, rebuilt.variance) == (stats.mean, stats.variance)
    assert rebuilt.kurtosis == stats.kurtosis
    # The original keeps its mean relative to its first value, the rebuilt
    # one relative to the mean it was given, so later pushes round alike
    # but not identically.
    for summary in (stats, rebuilt):
        summary.push(0.4)
    assert math.isclose(rebuilt.variance, stats.variance, rel_tol=1e-15)
    assert math.isclose(rebuilt.kurtosis, stats.kurtosis, rel_tol=1e-14)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_it_pickles_under_every_protocol(protocol: int) -> None:
    stats = RunningStats(SKEWED)
    assert pickle.loads(pickle.dumps(stats, protocol)) == stats
    assert pickle.loads(pickle.dumps(RunningStats(), protocol)) == RunningStats()


def test_a_pickle_names_the_public_class_not_the_compiled_one() -> None:
    data = pickle.dumps(RunningStats([1]), protocol=2)
    assert b"aloy.structures" in data
    assert b"_core" not in data
    assert RunningStats.__module__ == "aloy.structures"


def test_a_copy_is_independent() -> None:
    stats = RunningStats([1, 2, 3])
    for duplicate in (copy.copy(stats), copy.deepcopy(stats), RunningStats(stats)):
        assert duplicate == stats
        assert type(duplicate) is RunningStats
        duplicate.push(100)
        assert duplicate != stats
        assert stats.count == 3


def test_equality_compares_the_state() -> None:
    assert RunningStats([1, 2]) == RunningStats([1.0, 2.0])
    assert RunningStats([1, 2]) != RunningStats([1, 3])
    assert RunningStats() == RunningStats()
    assert RunningStats([1]) != [1.0]
    stats = RunningStats([4])
    assert stats == stats


def test_it_cannot_be_hashed() -> None:
    with pytest.raises(TypeError, match="unhashable"):
        hash(RunningStats())


def test_the_repr_rebuilds_the_summary() -> None:
    assert repr(RunningStats()) == "RunningStats()"
    stats = RunningStats([1.0, 2.0, 3.0])
    assert repr(stats) == (
        "RunningStats.from_state({'count': 3, 'mean': 2.0, 'm2': 2.0, 'm3': 0.0, "
        "'m4': 2.0, 'min': 1.0, 'max': 3.0})"
    )
    for summary in (stats, RunningStats(SKEWED), RunningStats()):
        assert eval(repr(summary)) == summary


class Latency(RunningStats):
    __slots__ = ()


def test_a_subclass_prints_rebuilds_and_pickles_as_itself() -> None:
    stats = Latency([1, 2])
    assert repr(stats).startswith("Latency.from_state(")
    assert type(Latency.from_state(stats.state())) is Latency
    assert type(pickle.loads(pickle.dumps(stats))) is Latency
    assert type(copy.copy(stats)) is Latency
    assert repr(Latency()) == "Latency()"


# A model.


@settings(derandomize=True, max_examples=300, deadline=None)
@given(
    st.lists(
        st.one_of(
            finite.map(lambda v: ("push", [v])),
            st.lists(finite, max_size=20).map(lambda vs: ("push_many", vs)),
            st.lists(finite, max_size=10).map(lambda vs: ("merge", vs)),
        ),
        max_size=20,
    )
)
def test_matches_the_statistics_module(steps: list[tuple[str, list[float]]]) -> None:
    stats = RunningStats()
    model: list[float] = []
    for kind, values in steps:
        if kind == "push":
            stats.push(values[0])
        elif kind == "push_many":
            stats.push_many(values)
        else:
            stats.merge(RunningStats(values))
        model.extend(values)
    assert stats.count == len(model)
    if not model:
        assert math.isnan(stats.mean)
        return
    scale = max(abs(v) for v in model)
    assert math.isclose(stats.mean, statistics.fmean(model), abs_tol=1e-9 * scale)
    assert (stats.min, stats.max) == (min(model), max(model))
    if len(model) >= 2:
        variance = statistics.variance(model)
        spread = (max(model) - min(model)) ** 2
        assert math.isclose(stats.variance, variance, abs_tol=1e-9 * max(spread, 1))
    assert RunningStats.from_state(stats.state()) == stats


@settings(derandomize=True, max_examples=300, deadline=None)
@given(
    st.integers(min_value=1, max_value=12),
    st.lists(
        st.one_of(
            finite.map(lambda v: [v]),
            st.lists(finite, max_size=20),
        ),
        max_size=20,
    ),
)
def test_a_window_matches_a_deque_and_the_statistics_module(
    size: int, batches: list[list[float]]
) -> None:
    stats = RunningStats(window=size)
    model: deque[float] = deque(maxlen=size)
    for batch in batches:
        if len(batch) == 1:
            stats.push(batch[0])
        else:
            stats.push_many(batch)
        model.extend(batch)
    assert list(stats.values()) == list(model)
    assert stats.count == len(model)
    if not model:
        return
    scale = max(abs(v) for v in model)
    assert math.isclose(stats.mean, statistics.fmean(model), abs_tol=1e-9 * scale)
    assert (stats.min, stats.max) == (min(model), max(model))
    if len(model) >= 2:
        spread = (max(model) - min(model)) ** 2
        variance = statistics.variance(model)
        assert math.isclose(stats.variance, variance, abs_tol=1e-9 * max(spread, 1))
        median = statistics.quantiles(model, n=2, method="inclusive")[0]
        assert math.isclose(stats.quantile(0.5), median, abs_tol=1e-9 * scale)
    assert RunningStats.from_state(stats.state()) == stats


# Snapshots.

SCALARS = [
    "count",
    "sum",
    "mean",
    "variance",
    "stdev",
    "min",
    "max",
    "all_time_min",
    "all_time_max",
    "coefficient_of_variation",
]


def figures(stats: RunningStats) -> dict[str, object]:
    """Every read that the summary's mode gives, to the last bit."""
    found = {name: getattr(stats, name) for name in SCALARS}
    found["zscores"] = stats.zscore_many([0.0, 2.5])
    if stats.halflife is None:
        found["shape"] = [stats.skewness, stats.kurtosis]
    if stats.window is not None or stats.duration is not None:
        found["slope"] = stats.slope
        found["quantiles"] = stats.quantile_many([0.1, 0.5, 0.95])
        found["values"] = stats.values().tolist()
    # The repr of a float tells every one from every other, and nan from none.
    return {name: repr(value) for name, value in found.items()}


@pytest.mark.parametrize(
    "mode",
    [{}, {"window": 5}, {"duration": 2.5}, {"halflife": 3}],
    ids=["whole", "window", "duration", "halflife"],
)
def test_a_snapshot_reads_as_the_original_did(
    mode: dict[str, float], clock: Clock
) -> None:
    stats = RunningStats(**mode)
    assert figures(stats.snapshot()) == figures(stats)
    for i in range(23):
        clock.now += 0.5
        # Running sums differ in their last bits from sums worked out afresh.
        stats.push(i * 0.1)
        taken = stats.snapshot()
        was = figures(stats)
        assert figures(taken) == was
        assert type(taken) is RunningStats
        assert (taken.window, taken.duration, taken.halflife) == (
            stats.window,
            stats.duration,
            stats.halflife,
        )
        stats.push(1e6)
        assert figures(taken) == was
        assert figures(stats) != was


def test_the_clock_does_not_move_a_snapshot(clock: Clock) -> None:
    stats = RunningStats(duration=10)
    for value in (4.0, 6.0, 11.0):
        stats.push(value)
        clock.now += 4.0
    # At 12 seconds, the first value is too old.
    taken = stats.snapshot()
    reads = clock.reads
    clock.now += 100.0
    assert (taken.count, taken.mean, taken.max, taken.slope) == (2, 8.5, 11.0, 1.25)
    assert taken.values() == array.array("d", [6.0, 11.0])
    assert taken.all_time_min == 4.0
    assert clock.reads == reads
    assert stats.count == 0


def test_a_snapshot_agrees_with_itself_while_the_clock_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "monotonic", TickingClock())
    stats = RunningStats(duration=0.0025)
    for _ in range(50):
        stats.push(1.0)
        taken = stats.snapshot()
        # The value is still there for the first of these reads, and gone
        # by the second.
        assert stats.count == 1
        assert math.isnan(stats.mean)
        assert (taken.count, taken.mean) == (1, 1.0)


def test_a_snapshot_of_a_clock_window_takes_pushes_with_times(clock: Clock) -> None:
    stats = RunningStats([1.0], duration=10)
    taken = stats.snapshot()
    assert taken != stats
    with pytest.raises(
        ValueError,
        match=r"^push needs a time for each value here, because .* it is a "
        r"snapshot\(\), whose times are readings of time\.monotonic\(\); give every "
        r"push a time on the same scale, or clear\(\) the summary",
    ):
        taken.push(2.0)
    taken.push(2.0, time=1_004.0)
    assert taken.values() == array.array("d", [1.0, 2.0])
    assert stats.values() == array.array("d", [1.0])
    stats.push(3.0)
    assert stats.values() == array.array("d", [1.0, 3.0])


def test_a_snapshot_of_an_empty_time_window_is_empty(clock: Clock) -> None:
    stats = RunningStats(duration=10)
    unused = stats.snapshot()
    assert unused == stats
    stats.push(1.0)
    clock.now += 10.0
    emptied = stats.snapshot()
    stats.push(2.0)
    for taken in (unused, emptied):
        assert taken.count == 0
        assert math.isnan(taken.mean)
    assert emptied.all_time_max == 1.0


def test_a_snapshot_equals_a_summary_the_clock_does_not_time() -> None:
    by_caller = RunningStats(duration=10)
    by_caller.push(1.0, time=5.0)
    for stats in (
        RunningStats([1, 2]),
        RunningStats([1, 2], window=2),
        RunningStats([1, 2], halflife=2),
        by_caller,
        by_caller.snapshot(),
    ):
        assert stats.snapshot() == stats


def test_a_snapshot_keeps_its_class_and_can_be_stored(clock: Clock) -> None:
    taken = Latency([1, 2], duration=10).snapshot()
    assert type(taken) is Latency
    clock.now += 100.0
    for made in (
        Latency.from_state(json.loads(json.dumps(taken.state()))),
        pickle.loads(pickle.dumps(taken)),
        copy.copy(taken),
        eval(repr(taken)),
    ):
        assert made == taken
        assert made.count == 2


# Threads: on free-threaded builds these run truly in parallel.


def run_threads(count: int, work) -> None:
    start = threading.Barrier(count)

    def run(index: int) -> None:
        start.wait()
        work(index)

    workers = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()


def test_threads_sharing_a_summary_lose_no_value() -> None:
    stats = RunningStats()
    threads, each = 8, 5_000

    def work(index: int) -> None:
        for n in range(each):
            stats.push(1.0)
            # Each bulk push adds two values, so a read that saw half of
            # one would find an odd count.
            stats.push_many([0.0, 2.0])
            if n % 50 == 0:
                assert stats.mean == 1.0

    run_threads(threads, work)
    assert stats.count == threads * each * 3
    assert stats.mean == 1.0
    assert close(stats.variance, 2 * threads * each / (stats.count - 1))


def test_reads_never_see_half_a_bulk_push() -> None:
    stats = RunningStats()
    done = threading.Event()
    seen_odd = []

    def push() -> None:
        for _ in range(20_000):
            stats.push_many([0.0, 2.0])
        done.set()

    def read() -> None:
        while not done.is_set():
            if stats.count % 2:
                seen_odd.append(stats.count)

    writer = threading.Thread(target=push)
    readers = [threading.Thread(target=read) for _ in range(3)]
    for thread in [writer, *readers]:
        thread.start()
    for thread in [writer, *readers]:
        thread.join()
    assert seen_odd == []
    assert stats.count == 40_000


def test_threads_pushing_large_batches_and_merging_lose_nothing() -> None:
    # Batches this large do their Rust work with the interpreter released.
    stats = RunningStats()
    threads, batch = 4, 20_000
    block = array.array("d", (float(i % 10) for i in range(batch)))

    def work(index: int) -> None:
        stats.push_many(block)
        stats.merge(RunningStats([float(index)]))
        stats.merge(stats.__class__(block))

    run_threads(threads, work)
    assert stats.count == threads * (2 * batch + 1)
    assert stats.min == 0.0
    assert stats.max == 9.0


def test_threads_sharing_a_window_keep_it_whole() -> None:
    stats = RunningStats(window=100)
    threads, each = 6, 3_000

    def work(index: int) -> None:
        for n in range(each):
            stats.push_many([float(index), float(index)])
            if n % 25 == 0:
                # Values arrive in equal pairs and the window is even, so a
                # read that saw half a bulk push would find a broken pair.
                values = stats.values().tolist()
                assert values[0::2] == values[1::2]
                assert 0.0 <= stats.quantile(0.5) <= threads - 1

    run_threads(threads, work)
    assert stats.count == 100
    assert stats.all_time_max == threads - 1


def test_threads_sharing_a_time_window_keep_it_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "monotonic", TickingClock())
    stats = RunningStats(duration=0.05)
    threads, each = 6, 3_000

    def work(index: int) -> None:
        for n in range(each):
            stats.push_many([float(index), float(index)])
            if n % 25 == 0:
                # A pair shares one reading of the clock, so it arrives and
                # leaves as one: a read that saw half a bulk push, or half
                # a pair let go, would find a broken pair.
                values = stats.values().tolist()
                assert values[0::2] == values[1::2]
                # Threads read the clock in one order and push in another,
                # and the times must still never go backwards.
                state = stats.state()
                assert state["times"] == sorted(state["times"])
                assert RunningStats.from_state(state).duration == 0.05

    run_threads(threads, work)
    assert stats.count > 0
    assert (stats.all_time_min, stats.all_time_max) == (0.0, threads - 1)
    for _ in range(60):
        _ = stats.count
    assert stats.count == 0


@pytest.mark.parametrize(
    "mode",
    [{}, {"window": 100}, {"duration": 0.05}, {"halflife": 20}],
    ids=["whole", "window", "duration", "halflife"],
)
def test_a_snapshot_agrees_with_itself_while_threads_push(
    mode: dict[str, float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(time, "monotonic", TickingClock())
    stats = RunningStats(**mode)
    threads, each = 4, 2_000

    def work(index: int) -> None:
        for n in range(each):
            stats.push(float(index))
            if n % 5 == 0:
                taken = stats.snapshot()
                assert same(taken.stdev, math.sqrt(taken.variance))
                if "halflife" in mode:
                    continue
                if taken.count == 0:  # the clock ran on after the push
                    assert math.isnan(taken.mean)
                    continue
                assert close(taken.mean * taken.count, taken.sum)
                if mode:
                    values = taken.values().tolist()
                    assert len(values) == taken.count
                    assert (taken.min, taken.max) == (min(values), max(values))

    run_threads(threads, work)


def test_threads_timing_a_window_both_ways_break_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A call learns whether it will want the clock before it takes the lock,
    # and another thread's clear or first push can change that in between.
    monkeypatch.setattr(time, "monotonic", TickingClock())
    stats = RunningStats(duration=0.05)
    threads, each = 6, 3_000
    refusals = ("timed by the clock", "needs a time", "no earlier than the newest")

    def work(index: int) -> None:
        for n in range(each):
            try:
                if index % 2:
                    stats.push_many([1.0, 1.0])
                else:
                    stats.push(1.0, time=n / 1_000)
            except ValueError as refused:
                assert any(refusal in str(refused) for refusal in refusals)
            if n % 20 == index:
                stats.clear()
            mean = stats.mean
            assert mean == 1.0 or math.isnan(mean)

    run_threads(threads, work)
    state = stats.state()
    assert state.get("timed_by") in {None, "clock", "caller"}
    assert RunningStats.from_state(state).duration == 0.05
