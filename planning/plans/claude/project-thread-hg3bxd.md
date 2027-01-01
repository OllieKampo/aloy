# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2027-01-01

**Goal:** [groups of sources](../../roadmaps/polling-groups.md), phase 2

## Objective

Let a group open its connection when polling starts and close it when that
stops. A device that is down harms only its own readings.

## Scope

- **In:** `open` and `close` on a `SourceGroup`, and their time limits.
- **Out:** `max_concurrent` (phase 3); opening again after a fetch fails.

Agreed, where the design was silent or wrong:

1. An `async def` runs on the event loop, and a `def` on a thread, as fetches
   do. The design had both on the loop.
2. A failed `open` raises nothing. The group's sources read as failed with
   its error, and it is tried again after 1, 2, 4, up to 30 s, or once a call
   asks for a fetch.
3. `with` does not wait for `open`. `wait_until_ready` does.
4. `close` runs once for each `open` that worked, before the block ends, and
   never beside a fetch. If a blocking one outlasts the limit, `close`
   follows it, with a warning.
5. `SourceGroup(open_timeout=10.0, close_timeout=5.0)` sets the limits.

## Acceptance criteria

1. On threads and asyncio, with `def` and `async def`: no fetch begins before
   `open` has worked, and none runs beside `close`.
2. One group that cannot open delays no other source.
3. Its readings, `health()` and one log line give the error, and it recovers.
4. `add`, `remove` and a restart open and close too.
5. `ManualClock` drives the retries.
6. A group without them costs at most 5% more per poll.
7. A first-use task covers both.
8. `just check` passes.

## Commit points

- [ ] `feat(polling): open a group before its first fetch`
- [ ] `feat(polling): close a group after its last fetch`

## Next step

Write a connection's states, and their tests.
