# aloy-structures

Data structures the Python standard library lacks, with Rust cores.

> **Status: 0.1, the first release.** A time window for `RunningStats` follows in a later 0.1 release.

## Use it when

- A queued item has to change priority or leave early: `PriorityQueue`.
- You need what overlaps a range, or covers a point: `IntervalTree`.
- You need keys by prefix, or the longest key that starts a string: `Trie`.
- Groups merge and you need to know which items share one: `DisjointSet`.
- You want the mean, spread, percentiles or trend of a stream, over
  everything, the last n values or weighted by half-life: `RunningStats`.

## Not when

- A `dict`, `list`, `deque` or `heapq` does the job: they are faster at it.
- You need a sorted list, dict or set: use `sortedcontainers`.
- You need a cache: use cachebox. A two-way map: use `bidict`.
- You already hold the numbers in an array: use NumPy or pandas.
- Your ranges never overlap and you only look up points: use `bisect`.
- You want only the longest of many short keys: ask a `dict` at each length.

## Install

```sh
pip install aloy-structures
```

Python 3.12 or later, including free-threaded builds. No dependencies.

## Example

```python
from aloy.structures import DisjointSet, IntervalTree, PriorityQueue, RunningStats, Trie

jobs = PriorityQueue({"report": 5, "backup": 9, "email": 2})
jobs.push("backup", 1)  # re-prioritise
jobs.pop_through(2)  # [('backup', 1), ('email', 2)]
network = DisjointSet([("a", "b"), ("b", "c"), ("d", "e")])
network.connected("a", "c")  # True
bookings = IntervalTree([(540, 630, "planning"), (780, 840, "review")])
bookings.gaps(480, 1080)  # [(480, 540), (630, 780), (840, 1080)]
codes = Trie({"+1": "US/Canada", "+44": "UK", "+441481": "Guernsey"})
codes.longest_prefix("+441481720000")  # ('+441481', 'Guernsey')
latency = RunningStats([12, 9, 10, 35], window=3)
latency.mean, latency.max  # (18.0, 35.0): the last three only
```

## Speed

On Python 3.12 ([figures](https://github.com/OllieKampo/aloy/blob/main/packages/structures/benches/README.md)), `PriorityQueue` is 1.8x to
19x faster than the `heapq` idiom, rheaps, pqdict and heapdict; `DisjointSet`
1.6x to 6.9x faster than SciPy's and hand-written code; `IntervalTree` 10x
to 91x faster than intervaltree; `Trie` 3.9x to 17x faster than pygtrie;
`RunningStats` 1.8x to 26x faster than rolling and runstats.

[Why it is designed this way](https://github.com/OllieKampo/aloy/blob/main/docs/structures.md), with examples.
[Every public name](https://github.com/OllieKampo/aloy/blob/main/packages/structures/API.txt), and [every change](https://github.com/OllieKampo/aloy/blob/main/packages/structures/CHANGELOG.md).
