# Benchmarks: aloy-structures

`just bench structures` races each type against its rivals. Every library
runs the same workload, written as its own documentation would have a user
write it, and must give the same answer before it is timed. A rival's time
is a multiple of aloy's, so a figure above 1 means aloy is faster.

## PriorityQueue

Every library replays the same recorded calls
([`test_priority_queue.py`](test_priority_queue.py)): Dijkstra's search on
a random graph, and a job queue whose jobs are re-prioritised and cancelled.
On Python 3.12.

| Workload | aloy | `heapq` idiom | rheaps | pqdict | heapdict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Search, 1,000 items | 0.47 ms | 1.8x | 2.2x | 9.2x | 11x |
| Search, 100,000 items | 95 ms | 4.2x | 2.3x | 11x | 15x |
| Jobs, 1,000 items | 1.4 ms | 2.3x | 2.2x | 9.5x | 18x |
| Jobs, 100,000 items | 318 ms | 7.4x | 2.4x | 9.9x | 19x |

## DisjointSet

Kruskal's algorithm on a random graph, devices joined by random links and
then asked which can reach which, and records linked into people by a
shared email or phone ([`test_disjoint_set.py`](test_disjoint_set.py)).
Every library makes one call at a time. The hand-written version is the
thirty lines of dicts, union by size and path halving that people write
when they need one. Medians of interleaved runs on Python 3.12.13, Windows
10 and an AMD Ryzen 5 3500X.

| Workload | aloy | Hand-written | SciPy | fastdisjointset | aloy's bulk calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kruskal, 1,000 items | 0.71 ms | 3.0x | 5.0x | 3.3x | 0.87x |
| Kruskal, 100,000 items | 96 ms | 3.0x | 6.9x | 3.3x | 0.96x |
| Network, 1,000 items | 0.71 ms | 2.4x | 4.3x | 3.9x | 0.49x |
| Network, 100,000 items | 98 ms | 2.4x | 5.6x | 3.5x | 0.65x |
| Records, 1,000 items | 0.47 ms | 2.1x | 3.1x | 2.9x | 0.79x |
| Records, 100,000 items | 118 ms | 1.8x | 2.9x | 2.1x | 1.2x |

The last column is the same work with `add_many`, `merge_many` and
`connected_many` where the workload allows them; Kruskal needs each merge's
answer, so only its loading is in one call. Records at 100,000 items is
under twice the hand-written version's speed because half its time goes on
the caller's own dict of emails and phones, which costs both the same.
aloy's own calls in that workload are 2.5x faster.
