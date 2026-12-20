# Changelog: aloy-structures

What a user of this package can now do, must change, or no longer hits.
One line per entry, under Added, Changed, Deprecated, Removed or Fixed.

## Unreleased

### Added

- `RunningStats`, a stream of numbers summarised as it arrives: count, mean, variance, extremes, skewness, kurtosis and z-scores, with summaries that merge.
- `Trie`, a dict with str keys that answers questions about prefixes, such as autocomplete and the longest match.
- `IntervalTree`, ranges each with a value, that answers what overlaps a range or covers a point.
- `DisjointSet`, groups that merge, with a fast answer to whether two items share a group.
- `PriorityQueue`, a priority queue whose items can change priority or leave while queued.
