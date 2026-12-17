# aloy-structures

Data structures the Python standard library lacks, with Rust cores.

> **Status: in development.** `PriorityQueue` and `DisjointSet` are ready.
> `IntervalTree`, `Trie` and `RunningStats` are planned for 0.1.

## Use it when

- A queued item's priority has to change, or the item has to be removed:
  `PriorityQueue`.
- You need to know what overlaps a range, or covers a point.
- You need every key under a prefix, or the longest key that starts a
  string.
- You need to know which items have ended up in the same group, as
  groups merge: `DisjointSet`.
- You want the mean, spread, percentiles or trend of a stream, over
  everything, the last n values or the last n seconds.

## Not when

- A `dict`, `list`, `deque` or `heapq` already does the job. They are
  faster for plain containers of Python objects.
- You need a sorted list, dict or set: use `sortedcontainers`.
- You need a cache: use cachebox. A two-way map: use `bidict`.
- You already hold the numbers in an array: use NumPy or pandas.

## Install

```sh
pip install aloy-structures
```

Python 3.12 or later, including free-threaded builds. No dependencies.

## Example

```python
from aloy.structures import DisjointSet, PriorityQueue

jobs = PriorityQueue({"report": 5, "backup": 9, "email": 2})
jobs.push("backup", 1)  # re-prioritise
jobs.remove("report")  # cancel
jobs.pop_through(2)  # [('backup', 1), ('email', 2)]

network = DisjointSet([("a", "b"), ("c", "d")])
network.merge("b", "c")  # True: two groups became one
network.connected("a", "d")  # True
```

## Speed

Each type races its rivals on realistic workloads, on Python 3.12
([figures](benches/README.md)). `PriorityQueue` is 1.8x to 19x faster than
the `heapq` idiom, rheaps, pqdict and heapdict. `DisjointSet` is 1.8x to
6.9x faster than SciPy's and the dict version people write by hand.

[Why it is designed this way](../../docs/structures.md), with worked
examples for each type. Every public name is listed in [`API.txt`](API.txt).
Changes are in the [changelog](CHANGELOG.md).
