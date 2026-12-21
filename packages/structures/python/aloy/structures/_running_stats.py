"""The public RunningStats: the compiled summary, with its documentation."""

from __future__ import annotations

from aloy.structures import _core


class RunningStats(_core.RunningStats):
    """A stream of numbers summarised as it arrives, keeping only what it needs.

    Use it to report the mean, spread and percentiles of latencies, sensor
    readings or scores as they come in, to spot an outlier against what came
    before, to follow a trend, or to combine the summaries of several
    workers without revisiting their data.

    The mode is chosen when the summary is made, and the reads are the same
    in each:

    - ``RunningStats()``: every value pushed.
    - ``RunningStats(window=n)``: the last n values.
    - ``RunningStats(halflife=n)``: every value, weighted so that one pushed
      n values ago counts half as much as the newest. The weights are
      normalised as ``pandas.Series.ewm(halflife=n)`` does at its defaults,
      so the mean and variance match pandas' and the first values do not
      lean towards zero.

    >>> latency = RunningStats(window=4)
    >>> latency.push_many([250.0, 12.0, 15.0, 11.0, 14.0])
    >>> latency.count, latency.mean, latency.min, latency.max
    (4, 13.0, 11.0, 15.0)
    >>> latency.all_time_max  # of everything ever pushed
    250.0
    >>> latency.quantile(0.5), latency.values()
    (13.0, array('d', [12.0, 15.0, 11.0, 14.0]))
    >>> latency.zscore(40.0) > 3  # far outside the window
    True

    A half-life follows a level that changes:

    >>> load = RunningStats(halflife=2)
    >>> load.push_many([10.0, 10.0, 10.0, 50.0])
    >>> round(load.mean, 2), load.count, load.max
    (25.62, 4, 50.0)

    Whole-stream summaries merge into one, as if every value had been
    pushed there:

    >>> total = RunningStats()
    >>> for worker in [RunningStats([1, 2, 3]), RunningStats([4, 5])]:
    ...     total.merge(worker)
    >>> total.count, total.mean, total.variance, total.skewness
    (5, 3.0, 2.5, 0.0)

    The state is a dict of plain numbers that rebuilds the summary, and the
    ``repr`` uses it:

    >>> RunningStats([1.0, 2.0, 3.0])  # doctest: +NORMALIZE_WHITESPACE
    RunningStats.from_state({'count': 3, 'mean': 2.0, 'm2': 2.0, 'm3': 0.0,
                             'm4': 2.0, 'min': 1.0, 'max': 3.0})
    >>> RunningStats.from_state(latency.state()) == latency
    True

    Reads, every one O(1) unless it says otherwise. In a window they
    describe the values it holds.

    - ``count``, ``sum``, ``mean``: the basic summary. ``sum`` is 0.0 for
      no values. With a half-life, ``count`` is every value pushed and
      ``sum`` is their weighted sum, the newest counting 1.
    - ``variance``, ``stdev``: divide by n - 1, as ``statistics.variance``
      and ``statistics.stdev`` do.
    - ``min``, ``max``: the extremes. ``all_time_min`` and ``all_time_max``
      are those of everything ever pushed, which ``min`` and ``max`` are
      too without a window.
    - ``coefficient_of_variation``: ``stdev / abs(mean)``.
    - ``skewness``, ``kurtosis``: as ``scipy.stats.skew`` and
      ``scipy.stats.kurtosis`` give them by default, so a normal
      distribution has a kurtosis of 0. Not with a half-life. In a window,
      O(n) when first read after a push.
    - ``zscore(value)``: how many standard deviations ``value`` lies from
      the mean, ``(value - mean) / stdev``. When the values summarised are
      all equal, ``stdev`` is 0 and that division has no answer, so it
      gives 0.0 for a value equal to them and ``inf`` or ``-inf`` for any
      other. A spike test such as ``abs(z) > 3`` therefore flags the first
      change in a steady stream, rather than raising or quietly returning
      nan.
    - ``slope``: in a window, the least-squares trend, as the change per
      value. O(n) when first read after a push.
    - ``quantile(q)``: in a window, the value below which a fraction q of
      its values lie, interpolated as ``numpy.quantile`` does by default.
      O(n log n) when first read after a push.
    - ``values()``: in a window, a copy of its values, oldest first, as an
      ``array.array`` that NumPy wraps without converting each element.
      O(n).

    Writes:

    - ``push(value)``: add one value. O(1).
    - ``push_many(values)``: add many in one call, which saves a call into
      Rust per value. A one-dimensional NumPy array or ``array.array`` of
      32- or 64-bit floats or ints is read as one block, without converting
      each element. O(1) per value.
    - ``merge(other)``: add another whole-stream summary's values. O(1).
      Windows and half-lives let old values go, so they do not merge.
    - ``clear()``: empty the summary, keeping its settings. O(1).

    ``zscore_many`` and ``quantile_many`` answer for many values in one
    call. Results computed from a window's values are kept until the next
    push, so reading several quantiles sorts the window once.

    An empty summary reads as nan, and so does a statistic that needs more
    values than it has, such as the variance of one value: monitoring code
    reads before data arrives, so an exception would be hostile. This
    differs from the ``statistics`` module, which raises.

    A value that is not a finite number raises ``ValueError`` and changes
    nothing: one nan would otherwise poison every later result. A value
    that is not a number raises ``TypeError``. ``push_many`` and the
    constructor change nothing if they fail. A read the mode cannot give,
    such as ``slope`` of a whole stream, raises ``TypeError`` naming a mode
    that can, and so does ``merge`` given a window or a half-life.

    A summary can be shared between threads, on free-threaded builds too:
    every call is atomic, reads included.

    ``RunningStats(values, window=n)`` starts with values pushed, and
    ``RunningStats(other)`` copies another summary, settings included, as
    ``copy.copy`` does. Given settings too, it pushes another window's
    values. ``state()`` gives the summary as a dict that JSON can store, and
    ``RunningStats.from_state(state)`` rebuilds it. The rebuilt summary
    reads the same, but for the last digit of a window's mean and variance,
    which are recomputed from its values, and later pushes can round
    differently in the last digit. A summary pickles, compares equal to
    another with the same state, and cannot be hashed because it changes.
    Values beyond about 1e154 overflow the sums of their squares: the
    variance reads inf, and the summary cannot be rebuilt from its state.
    """

    # Pickles name the public path, as collections.abc does for its classes.
    __module__ = "aloy.structures"
    __slots__ = ()
