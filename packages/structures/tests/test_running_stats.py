"""RunningStats through the binding: behaviour, errors, protocols, threads."""

import array
import copy
import json
import math
import pickle
import re
import statistics
import threading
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
        bytes([1, 2, 4]),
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


def test_a_huge_int_is_refused_as_a_float_would_be() -> None:
    with pytest.raises(OverflowError):
        RunningStats().push(10**400)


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
            r"because mean must be finite",
        ),
    ],
)
def test_from_state_refuses_what_state_never_gives(
    state: object, error: type[Exception], pattern: str
) -> None:
    with pytest.raises(error, match=pattern) as caught:
        RunningStats.from_state(state)  # type: ignore[arg-type]
    assert str(caught.value).endswith("; pass a dict that state() returned")


# Protocols.


def test_the_state_is_plain_numbers_that_json_round_trips() -> None:
    stats = RunningStats(SKEWED)
    state = stats.state()
    assert list(state) == ["count", "mean", "m2", "m3", "m4", "min", "max"]
    assert RunningStats.from_state(json.loads(json.dumps(state))) == stats
    assert RunningStats().state() == {"count": 0}
    assert RunningStats.from_state({"count": 0}) == RunningStats()


def test_a_rebuilt_summary_reads_and_grows_exactly_as_the_original() -> None:
    stats = RunningStats([0.1, 0.7, 0.2])
    rebuilt = RunningStats.from_state(stats.state())
    for summary in (stats, rebuilt):
        summary.push(0.4)
    assert rebuilt.variance == stats.variance
    assert rebuilt.kurtosis == stats.kurtosis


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


finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False)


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
