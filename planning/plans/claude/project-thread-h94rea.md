# Plan: `claude/project-thread-h94rea`

**Status:** Agreed 1 January 2027

**Goal:** [Concurrency 0.1](../../milestones/concurrency-0.1.md), G5

## Objective

Threads and tasks share a dictionary and change a value in one step, or make a missing one once. `ConcurrentMap` is plain Python over a dict.

## Scope

- **In:** a dict's calls, `update_value(key, fn, *, default=...)` and `get_or_insert(key, make)`.
- **Out:** async twins, timeouts, a Rust core; throughput as threads are added (G6).

## Acceptance criteria

1. Eight threads lose no `update_value`, and `make` runs once for a missing key. If it raises, the next thread that asks tries again.
2. A slow function holds up changes to its key alone. Other keys and all reads go on. If it raises, nothing changes.
3. A function that changes its own map, at any key, gets a `RuntimeError`.
4. Loops, `items()`, `values()` and `==` work on a snapshot, so other threads never break them. `copy()` returns a plain dict.
5. `update`, `|=` and `clear` go key by key, and the docs say so.
6. An `async def` function raises `TypeError`, since the map would store a coroutine.
7. Copying or pickling the map raises `TypeError`, as for the other shared types.
8. Admission: counts, sessions and caches need this in services, data tools and games. No dominant package does it, and cereggii's dictionary is compared. No Rust, no new dependency.
9. The docs say when a dict with a `Lock` is better: in a trial it was four times as fast for `n + 1`, and a quarter as fast when four threads each took 1 ms on a key of their own.

## Commit points

- [x] `feat(concurrency): add ConcurrentMap`
- [ ] `docs(concurrency): benchmark and explain ConcurrentMap`

## Next step

Race the map on GitHub's machines and write the figures into the benchmarks' README.
