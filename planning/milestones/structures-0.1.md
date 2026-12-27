# Milestone: aloy-structures 0.1

**Status:** Released 2026-12-22

The first package to be released: data structures the standard library
lacks. It also takes the whole workflow through a real release for the
first time, bundle included. [`docs/structures.md`](../../docs/structures.md)
has each type's calls, rules and rivals.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | `PriorityQueue` with updatable priorities | It passes the four admission tests and runs at least 2x faster than pqdict and heapdict. The comparisons with the `heapq` idiom and rheaps are reported | Done |
| G2 | `DisjointSet` | As G1, at least 2x faster on single calls than SciPy's and than a hand-written version. The comparison with fastdisjointset is reported | Done |
| G3 | `IntervalTree`: what overlaps this range | As G1, at least 2x faster than intervaltree | Done |
| G4 | `Trie`: a dictionary that answers prefix questions | As G1, at least 2x faster than pygtrie. The comparisons with datrie and the `bisect` idiom are reported | Done |
| G5 | `RunningStats`: a stream summarised whole, by count, by time or by half-life | As G1, at least 2x faster than rolling on windows and than runstats' pure-Python version on whole streams. Skewness and kurtosis slow `push` by under 5% | Done |
| G6 | An agent can use the package unaided | The `first-use-tester` agent passes every task in `tests/agent_tasks.md` on its first attempt | Done |
| G7 | Released | A release workflow builds every wheel kind on Linux, macOS and Windows, and `aloy-structures` 0.1.0 and the `aloy` bundle 0.3.0 are on PyPI | Done |

An item that fails its benchmark ships as plain Python or is dropped, with
the reason recorded here. `DisjointSet` is the first to be cut and `Trie`
the second. The time window is the first `RunningStats` mode to be cut.

G2 misses one gate and ships in Rust, as agreed on 2026-12-17. Linking
100,000 records is 1.6x to 1.8x faster than the hand-written version,
varying between runs. A third of aloy's time in it goes on the caller's
own dict, which costs both the same, and aloy's own calls in it are 1.9x
to 2.0x faster. Every other workload clears 2x against both rivals.

0.1.0 shipped with G5 met for three modes and without the time window, as
agreed on 2026-12-22. The first-use tester passed every task without it, and
adding it later breaks no Python caller. 0.1.2 brings the time window, which
meets G5 too. The [RunningStats roadmap](../roadmaps/running-stats.md) has
its phases.

## Not in this milestone

- Sorted containers, which `sortedcontainers` already does well.
- Caches, which cachebox covers with a Rust core.
- A two-way map: it holds arbitrary Python objects, so Rust would not
  beat `bidict`.
- `frozendict`, which Python 3.15 has built in.
- A deque or ring buffer: `RunningStats.values()` gives the stored window.
- Read-only views of lists, sets and dicts.

## Outcome

`aloy-structures` 0.1.0 and the `aloy` bundle 0.3.0 went to PyPI on
2026-12-22, built and published by the release workflow: three wheel kinds
each for Linux x86_64 and aarch64, macOS arm64 and x86_64, and Windows
x64. The package holds `PriorityQueue`, `DisjointSet`, `IntervalTree`,
`Trie` and `RunningStats`, the last without its time window. Every type
cleared its benchmark gate but `DisjointSet` on one workload, as noted
above. The first-use tester passed 7 of 7 tasks on its first attempt, and
what misled it was corrected before the release.

The pure-Rust core went to crates.io on 2026-12-21 as
`aloy-structures-core` 0.1.0, re-exported by the `aloy` crate 0.1.0.
