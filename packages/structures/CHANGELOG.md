# Changelog: aloy-structures

What a user of this package can now do, must change, or no longer hits.
One line per entry, under Added, Changed, Deprecated, Removed or Fixed.

## Unreleased

## 0.1.2 - 2026-12-27

### Added

- `RunningStats(duration=s)`, a summary of the last s seconds of a stream, however many values that is. `push(value)` times each value by the clock, so a stream that stops empties itself, and `push(value, time=t)` or `push_many(values, times=ts)` gives values times of their own, such as a log's.
- `RunningStats.snapshot()`, a copy that holds still, so that its figures are all of one moment while the clock runs or other threads push.

### Fixed

- `RunningStats(window=n)` gives an accurate `variance`, `stdev` and `zscore` for values far from zero beside their spread. In a window of three values near 1.7e9 that spread by 1, as timestamps can, they could be wrong from the fourth significant figure.

## 0.1.1 - 2026-12-22

### Added

- Wheels for Alpine Linux and other musl systems, on x86_64 and aarch64, so that `pip install` there no longer builds from source.

### Fixed

- Every wheel and the sdist now carry both licence texts.
- The sdist declares Rust 1.88, the oldest version that builds it. 0.1.0 declared 1.85 and did not build there.

## 0.1.0 - 2026-12-22

### Added

- `RunningStats`, a stream of numbers summarised as it arrives, whole, over its last n values or weighted by half-life: count, mean, variance, extremes, percentiles, trend, skewness, kurtosis and z-scores, with whole-stream summaries that merge.
- `Trie`, a dict with str keys that answers questions about prefixes, such as autocomplete and the longest match.
- `IntervalTree`, ranges each with a value, that answers what overlaps a range or covers a point.
- `DisjointSet`, groups that merge, with a fast answer to whether two items share a group.
- `PriorityQueue`, a priority queue whose items can change priority or leave while queued.
