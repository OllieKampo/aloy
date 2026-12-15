# aloy-structures

Data structures the Python standard library lacks, with Rust cores.

> **Status: skeleton.** No public API yet. `PriorityQueue`, `DisjointSet`,
> `IntervalTree`, `Trie` and `RunningStats` are planned for 0.1.

## Use it when

- A queued item's priority has to change, or the item has to be removed.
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
import aloy.structures

print(aloy.structures.__version__)
```

[Why it is designed this way](../../docs/structures.md), with worked
examples for each type. Every public name is listed in [`API.txt`](API.txt).
Changes are in the [changelog](CHANGELOG.md).
