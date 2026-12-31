# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2026-12-31

**Goal:** [limits and health](../../roadmaps/polling-limits-health.md), phase 2

## Objective

Let a service report how its sources are doing: `source.health()` and
`poller.health()` for probes, `Poller(on_fetch=)` for metrics, and a log line
when a source starts to fail or recovers.

## Scope

- **In:** `SourceHealth`, `Health` and `FetchEvent`, as designed.
- **Out:** metrics recipes, groups and `max_keys`.

Agreed where the design was silent:

- A blocking fetch that timed out and still runs holds up later polls. Each
  poll missed counts in `consecutive_failures`, or a dead upstream shows
  one failure for ever.
- `on_fetch` hears of a timeout once, as it happens, and not of fetches cut
  short because the poller stops or removes the source.
- A source keeps its counts when its poller restarts. If it had succeeded, it
  is `ok` at once, not `starting`.
- In `poller.health()`, a second source of the same name is `"name (2)"`.
- Failing logs one `WARNING` with the error, no traceback, and recovering
  one `INFO`.

## Acceptance criteria

1. The four ways cover each state and its `since`.
2. `on_fetch` gets one event for each finished fetch, in order. One that
   raises stops nothing.
3. Reading health neither wakes a source nor keeps it awake.
4. `ready` agrees with `wait_until_ready(0)`, and `json.dumps` takes
   `as_dict()`.
5. A source that fails 100 times logs once.
6. `health()` takes at most 5 µs, and 500 µs for 100 sources. A poll with no
   hook costs at most 5% more.
7. `just check` passes.

## Commit points

- [ ] `feat(polling): report the health of a source and of a poller`
- [ ] `feat(polling): tell a hook of every fetch that finishes`
- [ ] `feat(polling): log when a source starts to fail and recovers`

## Next step

First commit point.
