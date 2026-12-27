"""RunningStats against its rivals, on monitoring, batch and smoothing workloads.

    just bench structures

Each workload is built once from a fixed seed and run on every
implementation, which must give the same answer before it is timed, written
the way that library's own documentation would have a user write it, with
the work inlined rather than behind helper functions. The readings are
measurements near 100 with a spread of 10, and one in a hundred has a spike
of 60 added. Each has a time, on average 5 ms after the one before it, at
random intervals.

- monitor: one reading at a time, each flagged if it lies more than three
  standard deviations above the mean, once 200 readings are in. Over the
  last 200 readings, over those of the last second, which are about 200, or
  over every reading so far.
- batches: readings arrive in batches of 100, and the mean and standard
  deviation are read after each batch, once 200 readings are in. Over the
  same three.
- smoothing: one reading at a time, each followed by the mean weighted by a
  half-life of 10 readings, compared once the start no longer shows.

The gate is twice the speed of rolling on the windows, by count and by time,
and of runstats on whole streams, both pure Python. runstats publishes no
wheels after CPython 3.9, and its source release lacks a file its Cython
build needs, so it always installs as pure Python. Reported whatever they
show: NumCircBuf, a Cython buffer that keeps running sums for a mean and a
mean square, with the standard deviation worked out from the two; a deque
with running sums, as one would write a time window by hand; runstats'
exponential statistics on smoothing, whose mean starts at zero and forgets
it; and aloy reading batches as array.array blocks rather than lists.
"""

from __future__ import annotations

import functools
import itertools
import math
import random
from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from aloy.structures import RunningStats

SIZES = [1_000, 100_000]
WINDOW = 200
BATCH = 100
# The time window, in seconds, and the average time between readings.
DURATION = 1.0
INTERVAL = DURATION / WINDOW
# The index of the first reading with a full window behind it.
FIRST = WINDOW - 1
HALFLIFE = 10
DECAY = 2 ** (-1 / HALFLIFE)
# Smoothed means are compared from here: by then, the weight left on a
# start at zero is 2 ** -40 of the whole.
SETTLED = 40 * HALFLIFE
SIGMAS = 3

# rolling's fixed windows must be built from a full window less one, which
# its batch replay takes from the first two batches.
assert 2 * BATCH == WINDOW


@dataclass(frozen=True)
class Workload:
    """Readings, the same readings in batches, and what each workload answers."""

    readings: list[float]
    batches: list[list[float]]
    arrays: list[array[float]]
    times: list[float]
    time_batches: list[list[float]]
    time_arrays: list[array[float]]
    flagged_window: list[int]
    flagged_time: list[int]
    flagged_whole: list[int]
    report_window: list[tuple[float, float]]
    report_time: list[tuple[float, float]]
    report_whole: list[tuple[float, float]]
    smoothed: list[float]


def window_summary(values: list[float]) -> tuple[float, float]:
    """The mean and sample standard deviation, from exact sums."""
    mean = math.fsum(values) / len(values)
    squares = math.fsum([(value - mean) ** 2 for value in values])
    return mean, math.sqrt(squares / (len(values) - 1))


class Whole:
    """A whole-stream mean and standard deviation by Welford's method, as the
    model every rival is checked against."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.squares = 0.0

    def push(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.squares += delta * (value - self.mean)

    def summary(self) -> tuple[float, float]:
        return self.mean, math.sqrt(self.squares / (self.count - 1))


@functools.cache
def workload(size: int) -> Workload:
    rng = random.Random(size)
    readings = [
        rng.gauss(100, 10) + (60 if rng.random() < 0.01 else 0) for _ in range(size)
    ]
    batches = [readings[start : start + BATCH] for start in range(0, size, BATCH)]
    times = list(
        itertools.accumulate(rng.expovariate(1 / INTERVAL) for _ in range(size))
    )
    time_batches = [times[start : start + BATCH] for start in range(0, size, BATCH)]

    flagged_window = []
    for index in range(FIRST, size):
        mean, stdev = window_summary(readings[index - FIRST : index + 1])
        if readings[index] > mean + SIGMAS * stdev:
            flagged_window.append(index)

    # The index of the oldest reading in the last second, at each reading.
    oldest = []
    start = 0
    for time in times:
        while time - times[start] >= DURATION:
            start += 1
        oldest.append(start)
    flagged_time = []
    for index in range(FIRST, size):
        mean, stdev = window_summary(readings[oldest[index] : index + 1])
        if readings[index] > mean + SIGMAS * stdev:
            flagged_time.append(index)

    whole = Whole()
    flagged_whole = []
    for index, reading in enumerate(readings):
        whole.push(reading)
        if index >= FIRST:
            mean, stdev = whole.summary()
            if reading > mean + SIGMAS * stdev:
                flagged_whole.append(index)

    ends = range(WINDOW, size + 1, BATCH)
    report_window = [window_summary(readings[end - WINDOW : end]) for end in ends]
    report_time = [window_summary(readings[oldest[end - 1] : end]) for end in ends]
    whole = Whole()
    report_whole = []
    for batch in batches:
        for reading in batch:
            whole.push(reading)
        if whole.count >= WINDOW:
            report_whole.append(whole.summary())

    weighted = weights = 0.0
    smoothed = []
    for reading in readings:
        weighted = DECAY * weighted + reading
        weights = DECAY * weights + 1
        smoothed.append(weighted / weights)

    return Workload(
        readings,
        batches,
        [array("d", batch) for batch in batches],
        times,
        time_batches,
        [array("d", batch) for batch in time_batches],
        flagged_window,
        flagged_time,
        flagged_whole,
        report_window,
        report_time,
        report_whole,
        smoothed[SETTLED:],
    )


def close(answer: list[Any], expected: list[Any]) -> bool:
    """Whether two lists of numbers, or of pairs of numbers, agree to nine
    significant figures; each library sums in its own order."""
    if len(answer) != len(expected):
        return False
    pairs = zip(answer, expected, strict=True)
    if expected and isinstance(expected[0], tuple):
        pairs = zip(
            itertools.chain.from_iterable(answer),
            itertools.chain.from_iterable(expected),
            strict=True,
        )
    return all(math.isclose(got, want, rel_tol=1e-9) for got, want in pairs)


# monitor, window: the readings flagged against the last 200.


def monitor_window_aloy(work: Workload) -> list[int]:
    stats = RunningStats(window=WINDOW)
    flagged = []
    for index, reading in enumerate(work.readings):
        stats.push(reading)
        if index >= FIRST and reading > stats.mean + SIGMAS * stats.stdev:
            flagged.append(index)
    return flagged


def monitor_window_rolling(work: Workload) -> list[int]:
    import rolling

    readings = work.readings
    means = rolling.Mean(readings, WINDOW)
    stdevs = rolling.Std(readings, WINDOW)
    return [
        index
        for index, (reading, mean, stdev) in enumerate(
            zip(readings[FIRST:], means, stdevs, strict=True), FIRST
        )
        if reading > mean + SIGMAS * stdev
    ]


def monitor_window_numcircbuf(work: Workload) -> list[int]:
    from numcircbuf import RunningMeanBuffer, RunningMeanSqBuffer

    means = RunningMeanBuffer(WINDOW, "calculation")
    squares = RunningMeanSqBuffer(WINDOW, "calculation")
    flagged = []
    for index, reading in enumerate(work.readings):
        means.append(reading)
        squares.append(reading)
        if index >= FIRST:
            mean = means.mean()
            spread = (squares.mean_square() - mean * mean) * WINDOW / (WINDOW - 1)
            if reading > mean + SIGMAS * math.sqrt(spread):
                flagged.append(index)
    return flagged


# monitor, time: the readings flagged against the last second's.


def monitor_time_aloy(work: Workload) -> list[int]:
    stats = RunningStats(duration=DURATION)
    flagged = []
    for index, (time, reading) in enumerate(
        zip(work.times, work.readings, strict=True)
    ):
        stats.push(reading, time)
        if index >= FIRST and reading > stats.mean + SIGMAS * stats.stdev:
            flagged.append(index)
    return flagged


def monitor_time_rolling(work: Workload) -> list[int]:
    import rolling

    readings = work.readings
    means = rolling.Mean(
        zip(work.times, readings, strict=True), DURATION, window_type="indexed"
    )
    stdevs = rolling.Std(
        zip(work.times, readings, strict=True), DURATION, window_type="indexed"
    )
    return [
        index
        for index, (reading, mean, stdev) in enumerate(
            zip(readings, means, stdevs, strict=True)
        )
        if index >= FIRST and reading > mean + SIGMAS * stdev
    ]


def monitor_time_by_hand(work: Workload) -> list[int]:
    held: deque[tuple[float, float]] = deque()
    total = squares = 0.0
    flagged = []
    for index, (time, reading) in enumerate(
        zip(work.times, work.readings, strict=True)
    ):
        held.append((time, reading))
        total += reading
        squares += reading * reading
        while time - held[0][0] >= DURATION:
            _, old = held.popleft()
            total -= old
            squares -= old * old
        if index >= FIRST:
            count = len(held)
            mean = total / count
            stdev = math.sqrt((squares - total * mean) / (count - 1))
            if reading > mean + SIGMAS * stdev:
                flagged.append(index)
    return flagged


# monitor, whole: the readings flagged against every reading so far.


def monitor_whole_aloy(work: Workload) -> list[int]:
    stats = RunningStats()
    flagged = []
    for index, reading in enumerate(work.readings):
        stats.push(reading)
        if index >= FIRST and reading > stats.mean + SIGMAS * stats.stdev:
            flagged.append(index)
    return flagged


def monitor_whole_runstats(work: Workload) -> list[int]:
    from runstats.core import Statistics

    stats = Statistics()
    flagged = []
    for index, reading in enumerate(work.readings):
        stats.push(reading)
        if index >= FIRST and reading > stats.mean() + SIGMAS * stats.stddev():
            flagged.append(index)
    return flagged


# batches, window: the mean and standard deviation of the last 200, per batch.


def batches_window_aloy(work: Workload) -> list[tuple[float, float]]:
    stats = RunningStats(window=WINDOW)
    report = []
    for batch in work.batches:
        stats.push_many(batch)
        if stats.count == WINDOW:
            report.append((stats.mean, stats.stdev))
    return report


def batches_window_aloy_arrays(work: Workload) -> list[tuple[float, float]]:
    stats = RunningStats(window=WINDOW)
    report = []
    for batch in work.arrays:
        stats.push_many(batch)
        if stats.count == WINDOW:
            report.append((stats.mean, stats.stdev))
    return report


def batches_window_rolling(work: Workload) -> list[tuple[float, float]]:
    import rolling

    batches = work.batches
    first = batches[0] + batches[1]
    means = rolling.Mean(first, WINDOW)
    stdevs = rolling.Std(first, WINDOW)
    deque(means, maxlen=0)
    deque(stdevs, maxlen=0)
    report = [(means.current_value, stdevs.current_value)]
    for batch in batches[2:]:
        means.extend(batch)
        stdevs.extend(batch)
        deque(means, maxlen=0)
        deque(stdevs, maxlen=0)
        report.append((means.current_value, stdevs.current_value))
    return report


def batches_window_numcircbuf(work: Workload) -> list[tuple[float, float]]:
    from numcircbuf import RunningMeanBuffer, RunningMeanSqBuffer

    means = RunningMeanBuffer(WINDOW, "calculation")
    squares = RunningMeanSqBuffer(WINDOW, "calculation")
    report = []
    for batch in work.batches:
        means.extend(batch)
        squares.extend(batch)
        if len(means) == WINDOW:
            mean = means.mean()
            spread = (squares.mean_square() - mean * mean) * WINDOW / (WINDOW - 1)
            report.append((mean, math.sqrt(spread)))
    return report


# batches, time: the mean and standard deviation of the last second's
# readings, per batch.


def batches_time_aloy(work: Workload) -> list[tuple[float, float]]:
    stats = RunningStats(duration=DURATION)
    report = []
    for index, (batch, times) in enumerate(
        zip(work.batches, work.time_batches, strict=True)
    ):
        stats.push_many(batch, times)
        if index >= 1:
            report.append((stats.mean, stats.stdev))
    return report


def batches_time_aloy_arrays(work: Workload) -> list[tuple[float, float]]:
    stats = RunningStats(duration=DURATION)
    report = []
    for index, (batch, times) in enumerate(
        zip(work.arrays, work.time_arrays, strict=True)
    ):
        stats.push_many(batch, times)
        if index >= 1:
            report.append((stats.mean, stats.stdev))
    return report


def batches_time_rolling(work: Workload) -> list[tuple[float, float]]:
    import rolling

    means = rolling.Mean([], DURATION, window_type="indexed")
    stdevs = rolling.Std([], DURATION, window_type="indexed")
    report = []
    for index, (batch, times) in enumerate(
        zip(work.batches, work.time_batches, strict=True)
    ):
        means.extend(zip(times, batch, strict=True))
        stdevs.extend(zip(times, batch, strict=True))
        deque(means, maxlen=0)
        deque(stdevs, maxlen=0)
        if index >= 1:
            report.append((means.current_value, stdevs.current_value))
    return report


def batches_time_by_hand(work: Workload) -> list[tuple[float, float]]:
    held: deque[tuple[float, float]] = deque()
    total = squares = 0.0
    report = []
    for index, (batch, times) in enumerate(
        zip(work.batches, work.time_batches, strict=True)
    ):
        held.extend(zip(times, batch, strict=True))
        total += sum(batch)
        squares += sum([reading * reading for reading in batch])
        while times[-1] - held[0][0] >= DURATION:
            _, old = held.popleft()
            total -= old
            squares -= old * old
        if index >= 1:
            count = len(held)
            mean = total / count
            stdev = math.sqrt((squares - total * mean) / (count - 1))
            report.append((mean, stdev))
    return report


# batches, whole: the mean and standard deviation of every reading so far,
# per batch.


def batches_whole_aloy(work: Workload) -> list[tuple[float, float]]:
    stats = RunningStats()
    report = []
    for batch in work.batches:
        stats.push_many(batch)
        if stats.count >= WINDOW:
            report.append((stats.mean, stats.stdev))
    return report


def batches_whole_aloy_arrays(work: Workload) -> list[tuple[float, float]]:
    stats = RunningStats()
    report = []
    for batch in work.arrays:
        stats.push_many(batch)
        if stats.count >= WINDOW:
            report.append((stats.mean, stats.stdev))
    return report


def batches_whole_runstats(work: Workload) -> list[tuple[float, float]]:
    from runstats.core import Statistics

    stats = Statistics()
    report = []
    for batch in work.batches:
        for reading in batch:
            stats.push(reading)
        if len(stats) >= WINDOW:
            report.append((stats.mean(), stats.stddev()))
    return report


# smoothing, half-life: the weighted mean after each reading.


def smoothing_aloy(work: Workload) -> list[float]:
    stats = RunningStats(halflife=HALFLIFE)
    smoothed = []
    for reading in work.readings:
        stats.push(reading)
        smoothed.append(stats.mean)
    return smoothed[SETTLED:]


def smoothing_runstats(work: Workload) -> list[float]:
    from runstats.core import ExponentialStatistics

    stats = ExponentialStatistics(decay=DECAY)
    smoothed = []
    for reading in work.readings:
        stats.push(reading)
        smoothed.append(stats.mean())
    return smoothed[SETTLED:]


REPLAYS: dict[str, dict[str, Callable[[Workload], Any]]] = {
    "monitor, window": {
        "aloy": monitor_window_aloy,
        "rolling": monitor_window_rolling,
        "numcircbuf": monitor_window_numcircbuf,
    },
    "monitor, time": {
        "aloy": monitor_time_aloy,
        "rolling": monitor_time_rolling,
        "by hand": monitor_time_by_hand,
    },
    "monitor, whole": {
        "aloy": monitor_whole_aloy,
        "runstats": monitor_whole_runstats,
    },
    "batches, window": {
        "aloy": batches_window_aloy,
        "aloy, arrays": batches_window_aloy_arrays,
        "rolling": batches_window_rolling,
        "numcircbuf": batches_window_numcircbuf,
    },
    "batches, time": {
        "aloy": batches_time_aloy,
        "aloy, arrays": batches_time_aloy_arrays,
        "rolling": batches_time_rolling,
        "by hand": batches_time_by_hand,
    },
    "batches, whole": {
        "aloy": batches_whole_aloy,
        "aloy, arrays": batches_whole_aloy_arrays,
        "runstats": batches_whole_runstats,
    },
    "smoothing, half-life": {
        "aloy": smoothing_aloy,
        "runstats": smoothing_runstats,
    },
}
ANSWERS: dict[str, Callable[[Workload], list[Any]]] = {
    "monitor, window": lambda work: work.flagged_window,
    "monitor, time": lambda work: work.flagged_time,
    "monitor, whole": lambda work: work.flagged_whole,
    "batches, window": lambda work: work.report_window,
    "batches, time": lambda work: work.report_time,
    "batches, whole": lambda work: work.report_whole,
    "smoothing, half-life": lambda work: work.smoothed,
}
IMPORTS = {"rolling": "rolling", "numcircbuf": "numcircbuf", "runstats": "runstats"}
CASES = [(name, rival) for name, replays in REPLAYS.items() for rival in replays]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(("name", "rival"), CASES)
def test_replay(benchmark: Any, name: str, rival: str, size: int) -> None:
    if rival in IMPORTS:
        pytest.importorskip(IMPORTS[rival], reason="install the bench group")
    replay = REPLAYS[name][rival]
    work = workload(size)
    answer = replay(work)
    expected = ANSWERS[name](work)
    # Flagged readings must match exactly; means and standard deviations to
    # nine significant figures.
    assert answer == expected if name.startswith("monitor") else close(answer, expected)
    benchmark.group = f"{name}, {size:,} readings"
    rounds = 20 if size < 10_000 else 3
    benchmark.pedantic(replay, args=(work,), rounds=rounds, warmup_rounds=1)
