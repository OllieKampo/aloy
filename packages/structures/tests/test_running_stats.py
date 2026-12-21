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
from collections import deque
from decimal import Decimal
from fractions import Fraction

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
        r"keep, .*; make it with RunningStats\(window=n\)"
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


def test_a_summary_has_one_mode() -> None:
    with pytest.raises(
        ValueError, match=r"^RunningStats takes one of window and halflife, not both"
    ):
        RunningStats(window=10, halflife=10)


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
