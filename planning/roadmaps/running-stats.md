# Roadmap: RunningStats

**Status:** Done

**Goal:** [aloy-structures 0.1](../milestones/structures-0.1.md), G5

`RunningStats` summarises a stream whole, by count, by half-life or by
time, as [`docs/structures.md`](../../docs/structures.md#runningstats)
designs it. It takes two branches so that the time window, the first mode
the milestone cuts, can be dropped without holding up the other three. A
third adds `snapshot()`, which the first-use test of the time window showed
to be missing.

0.1.0 shipped without the time window on 2026-12-22, and 0.1.2 brings it
together with `snapshot()`. In Rust the time window adds variants to the
public enums `Mode`, `State` and `BadState`, which breaks callers that match
them exhaustively, so the same release takes `aloy-structures-core`, and the
`aloy` crate that re-exports it, to 0.2.0.

## Scope

- **In:** all four modes, their benchmarks against rolling and runstats,
  the skewness and kurtosis budget, and a first-use task.
- **Out:** the release, which is G7.

## Phases

<!-- One branch each. Status: Planned, In progress, Done or Dropped. -->

| Phase | Done when | Branch | PR | Status |
| --- | --- | --- | --- | --- |
| 1. Whole stream, count window and half-life | Merged, with G5 met for these three modes | `claude/project-thread-3vcmgs` | #11 | Done |
| 2. Time window | `RunningStats(duration=s)` is merged, meets G5 and is released as a patch of 0.1, or is cut with the reason in the milestone | `claude/project-thread-3vcmgs` | #27 | Done |
| 3. Snapshot | `snapshot()` gives every mode's figures as of one moment, and is released with the time window | `claude/project-thread-3vcmgs` | #30 | Done |
