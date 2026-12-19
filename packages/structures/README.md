# aloy-structures

Data structures the Python standard library lacks, with Rust cores.

> **Status: in development.** `PriorityQueue`, `DisjointSet` and
> `IntervalTree` are ready. `Trie` and `RunningStats` are planned for 0.1.

## Use it when

- A queued item has to change priority or leave early: `PriorityQueue`.
- You need what overlaps a range, or covers a point: `IntervalTree`.
- You need every key under a prefix, or the longest key that starts a
  string.
- Groups merge and you need to know which items share one: `DisjointSet`.
- You want the mean, spread, percentiles or trend of a stream, over
  everything, the last n values or the last n seconds.

## Not when

- A `dict`, `list`, `deque` or `heapq` already does the job. They are
  faster for plain containers of Python objects.
- You need a sorted list, dict or set: use `sortedcontainers`.
- You need a cache: use cachebox. A two-way map: use `bidict`.
- You already hold the numbers in an array: use NumPy or pandas.
- Your ranges never overlap and you only look up points: use `bisect`.

## Install

```sh
pip install aloy-structures
```

Python 3.12 or later, including free-threaded builds. No dependencies.

## Example

```python
from aloy.structures import DisjointSet, IntervalTree, PriorityQueue

jobs = PriorityQueue({"report": 5, "backup": 9, "email": 2})
jobs.push("backup", 1)  # re-prioritise
jobs.pop_through(2)  # [('backup', 1), ('email', 2)]

network = DisjointSet([("a", "b"), ("b", "c"), ("d", "e")])
network.connected("a", "c")  # True

bookings = IntervalTree([(540, 630, "planning"), (780, 840, "review")])
bookings.gaps(480, 1080)  # [(480, 540), (630, 780), (840, 1080)]
```

## Speed

Each type races its rivals on Python 3.12 ([figures](benches/README.md)).
`PriorityQueue` is 1.8x to 19x faster than the `heapq` idiom, rheaps,
pqdict and heapdict; `DisjointSet` 1.6x to 6.9x faster than SciPy's and a
hand-written version; `IntervalTree` 10x to 91x faster than intervaltree.

[Why it is designed this way](../../docs/structures.md), with worked
examples for each type. Every public name is listed in [`API.txt`](API.txt).
Changes are in the [changelog](CHANGELOG.md).
