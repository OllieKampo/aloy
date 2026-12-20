# Roadmap: RunningStats

**Status:** In progress

**Goal:** [aloy-structures 0.1](../milestones/structures-0.1.md), G5

`RunningStats` summarises a stream whole, by count, by half-life or by
time, as [`docs/structures.md`](../../docs/structures.md#runningstats)
designs it. It takes two branches so that the time window, the first mode
the milestone cuts, can be dropped without holding up the other three.

## Scope

- **In:** all four modes, their benchmarks against rolling and runstats,
  the skewness and kurtosis budget, and a first-use task.
- **Out:** the release, which is G7.

## Phases

<!-- One branch each. Status: Planned, In progress, Done or Dropped. -->

| Phase | Done when | Branch | PR | Status |
| --- | --- | --- | --- | --- |
| 1. Whole stream, count window and half-life | Merged, with G5 met for these three modes | `claude/project-thread-3vcmgs` | | In progress |
| 2. Time window | `RunningStats(duration=s)` is merged and meets G5, or is cut with the reason in the milestone | | | Planned |
