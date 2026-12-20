"""The public RunningStats: the compiled summary, with its documentation."""

from __future__ import annotations

from aloy.structures import _core


class RunningStats(_core.RunningStats):
    """A stream of numbers summarised as it arrives, without storing it.

    Use it to report the mean and spread of latencies, sensor readings or
    scores as they come in, to spot an outlier against what came before, or
    to combine the summaries of several workers without revisiting their
    data.

    >>> latency = RunningStats()
    >>> latency.push_many([12.0, 15.0, 11.0, 14.0, 13.0])
    >>> latency.count, latency.mean, latency.min, latency.max
    (5, 13.0, 11.0, 15.0)
    >>> latency.variance, round(latency.stdev, 4)
    (2.5, 1.5811)
    >>> latency.zscore(19.0) > 3  # far outside what came before
    True

    Summaries of separate streams merge into one, as if every value had
    been pushed there:

    >>> total = RunningStats()
    >>> for worker in [RunningStats([1, 2, 3]), RunningStats([4, 5])]:
    ...     total.merge(worker)
    >>> total.count, total.mean, total.skewness
    (5, 3.0, 0.0)

    The state is a dict of plain numbers that rebuilds the summary, and the
    ``repr`` uses it:

    >>> RunningStats([1.0, 2.0, 3.0])  # doctest: +NORMALIZE_WHITESPACE
    RunningStats.from_state({'count': 3, 'mean': 2.0, 'm2': 2.0, 'm3': 0.0,
                             'm4': 2.0, 'min': 1.0, 'max': 3.0})
    >>> RunningStats.from_state(latency.state()) == latency
    True

    Reads and their cost: every one is O(1).

    - ``count``, ``sum``, ``mean``: the basic summary. ``sum`` is 0.0 for
      no values.
    - ``variance``, ``stdev``: divide by n - 1, as ``statistics.variance``
      and ``statistics.stdev`` do.
    - ``min``, ``max``, ``all_time_min``, ``all_time_max``: the extremes.
    - ``coefficient_of_variation``: ``stdev / abs(mean)``.
    - ``skewness``, ``kurtosis``: as ``scipy.stats.skew`` and
      ``scipy.stats.kurtosis`` give them by default, so a normal
      distribution has a kurtosis of 0.
    - ``zscore(value)``: how many standard deviations a value lies from the
      mean. When every value so far is the same, it is 0.0 for that value
      and an infinity for any other, so ``abs(z) > 3`` still catches a
      departure from a constant stream.

    Writes:

    - ``push(value)``: add one value. O(1).
    - ``push_many(values)``: add many in one call, which saves a call into
      Rust per value. A NumPy array or an ``array.array`` is read as one
      block, without converting each element. O(1) per value.
    - ``merge(other)``: add another summary's values. O(1).
    - ``clear()``: empty the summary. O(1).

    An empty summary reads as nan, and so does a statistic that needs more
    values than it has, such as the variance of one value: monitoring code
    reads before data arrives, so an exception would be hostile. This
    differs from the ``statistics`` module, which raises. ``zscore_many``
    scores many values in one call.

    A value that is not a finite number raises ``ValueError`` and changes
    nothing: one nan would otherwise poison every later result. A value
    that is not a number raises ``TypeError``. ``push_many`` and the
    constructor change nothing if they fail.

    A summary can be shared between threads, on free-threaded builds too:
    every call is atomic, reads included.

    ``RunningStats(values)`` starts with values pushed, and
    ``RunningStats(other)`` copies another summary, as ``copy.copy`` does.
    ``state()`` gives the summary as a dict that JSON can store, and
    ``RunningStats.from_state(state)`` rebuilds it exactly. A summary
    pickles, compares equal to another with the same state, and cannot be
    hashed because it changes.
    """

    # Pickles name the public path, as collections.abc does for its classes.
    __module__ = "aloy.structures"
    __slots__ = ()
