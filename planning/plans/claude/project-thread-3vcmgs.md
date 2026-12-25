# Plan: `claude/project-thread-3vcmgs`

**Status:** Agreed 2026-12-25

**Goal:** [RunningStats roadmap](../../roadmaps/running-stats.md), phase 2

## Objective

Adds `RunningStats(duration=s)`, which summarises the values of the last s
seconds, however many, with every read the count window has. It is the
last mode [`docs/structures.md`](../../../docs/structures.md#runningstats)
designs, and ships as aloy-structures 0.1.2.

## Scope

- **In:** the time window in the core and in Python; `push(value, time=)`
  and `push_many(values, times=)`; the `duration` setting; state, pickle,
  copy and `repr`; the race against rolling's indexed windows; a first-use
  task; the design's open points, settled in `docs/structures.md`.
- **Out:** the 0.1.2 release itself; `duration` combined with `window`,
  which is refused; merging time windows; time-weighted statistics.

## Acceptance criteria

1. Every read of a count window works over the last s seconds, with
   `slope` per second, property-tested against a simple model in Rust and
   Python.
2. Timed by the clock, every call sees the window as of now. Timed by
   `time=`, it ends at the newest time. Mixing the two, or a time that goes
   backwards, raises `ValueError`.
3. A time window pickles, copies, compares, and rebuilds from `state()`
   and from its `repr`.
4. The tests pass on free-threaded 3.14t.
5. It is at least 2x faster than rolling's indexed windows on the monitor
   and batch workloads. A hand-written `deque` is reported.
6. `push` and `push_many` in the other modes are no slower, by Criterion
   and the existing race.
7. `just check` passes.

## Commit points

- [x] `docs(structures): settle the time window of RunningStats`
- [ ] `feat(structures): add a time window to the RunningStats core`
- [ ] `feat(structures): add RunningStats(duration=s)`
- [ ] `test(structures): race the time window against rolling`
- [ ] `test(structures): add a first-use task for the time window`

## Next step

Add the time window to `core/src/running_stats.rs`, with its model test.
