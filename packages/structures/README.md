# aloy-structures

Data structures the Python standard library lacks, with Rust cores.

> **Status: in development.** `PriorityQueue` is ready. `DisjointSet`,
> `IntervalTree`, `Trie` and `RunningStats` are planned for 0.1.

## Use it when

- A queued item's priority has to change, or the item has to be removed:
  `PriorityQueue`.
- You need to know what overlaps a range, or covers a point.
- You need every key under a prefix, or the longest key that starts a
  string.
- You need to know which items have ended up in the same group.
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
from aloy.structures import PriorityQueue

jobs = PriorityQueue({"report": 5, "backup": 9, "email": 2})
jobs.push("backup", 1)  # re-prioritise
jobs.remove("report")  # cancel
jobs.pop_through(2)  # [('backup', 1), ('email', 2)]
```

## Speed

Every queue replays the same recorded calls: a Dijkstra search, and a job
queue that adds, re-prioritises, cancels and takes due jobs. A rival's time
is shown as a multiple of aloy's. Python 3.12, fastest of several runs;
the code is in [benches](https://github.com/OllieKampo/aloy/tree/main/packages/structures/benches).

| Workload | aloy | `heapq` idiom | rheaps | pqdict | heapdict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Search, 1,000 items | 0.47 ms | 1.8x | 2.2x | 9.2x | 11x |
| Search, 100,000 items | 95 ms | 4.2x | 2.3x | 11x | 15x |
| Jobs, 1,000 items | 1.4 ms | 2.3x | 2.2x | 9.5x | 18x |
| Jobs, 100,000 items | 318 ms | 7.4x | 2.4x | 9.9x | 19x |
