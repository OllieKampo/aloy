# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2027-01-01

**Goal:** [ages and derived values](../../roadmaps/polling-derived-values.md), phase 3

## Objective

Add `snapshot`, which reads several sources together, and `Collector`, which
keeps a window of past values. They complete G5.

## Scope

- **In:** `snapshot`, `snapshot_async`, `Snapshot`, `Collector`.
- **Out:** groups; storage recipes.

Proposed, the first two against the design:

1. A collector keeps one reading for each value, not one for each failed
   fetch. Else an outage of 1,000 polls fills the window with copies of the
   last value.
2. The source fills it, not a callback. By callback, it was behind just after
   a push in 1,500 of 1,500 tries (458 on 3.14t), and empty with no poller.
3. Its `max_age` is the value's age, as in `get`, and holds at each look. It
   needs `max_len`, `max_age` or both, or memory has no limit.
4. `skew` is the oldest age less the newest. All ages are of one moment, and
   parts of one message never mix.
5. `snapshot` waits only when given `max_age`, so `timeout` alone raises
   `TypeError`, and `snapshot_async` requires `max_age`.

## Acceptance criteria

1. With `max_age`, it takes as long as the slowest fetch, on threads, asyncio
   and a `ManualClock`, and fetches nothing recent enough.
2. An empty reading makes `oldest_age` and `skew` raise, naming its source.
3. A Hypothesis model agrees on a window under either limit and both.
4. `drain` loses and repeats nothing while another thread pushes.
5. An open collector keeps its source awake.
6. mypy and pyright infer `snap[pose]`.
7. A poll that nobody collects costs at most 2% more.
8. `just check` passes.

## Commit points

- [x] `feat(polling): read several sources together`
- [ ] `feat(polling): collect a window of past values`

## Next step

Build `Collector` in `_collector.py`.
