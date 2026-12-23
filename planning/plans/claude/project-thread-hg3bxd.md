# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2026-12-23

**Goal:** [aloy-polling 0.1](../../milestones/polling-0.1.md), G2

## Objective

Add the first public names. A running `Poller` calls each `Source` on its
schedule and stores a `Reading`, on threads or asyncio, with `def` and
`async def` fetches mixed. `ManualClock` tests all of it without waiting.

## Scope

- **In:** `Source` with `interval`, `timeout`, `fresh_for`, `name` and
  `latest()`; `Reading`; `EmptyReadingError`; `Poller(clock=)`;
  `ManualClock` with `advance`, `sleep` and their async twins.
- **Out:** `get`, `push`, subscriptions and restarting (G3), health (G4),
  jitter and retries (G8).

Threads are added as fetches need them, up to one per blocking source
and one more.

## Acceptance criteria

1. One suite runs four ways: a threaded or asyncio program, with blocking
   or async fetches. It never waits in real time, and passes on 3.12 to
   3.15t.
2. A reading is fixed, pickles, copies and compares as the design says, and
   raises `EmptyReadingError` while empty.
3. A fetch that raises or times out leaves the last value and carries the
   error. A late result is ignored.
4. A blocking fetch that hangs holds one thread, and no other source waits.
5. Leaving the block does not wait for a blocking fetch.
6. `advance` runs a day of polls in order.
7. A second poller, a plain function that returns an awaitable, and
   `advance` inside a running loop each raise an error that says what to do.
8. `just check` passes, type checks included, and every public name has a
   runnable example.

## Commit points

- [ ] `feat(polling): add Reading and EmptyReadingError`
- [ ] `feat(polling): poll sources on threads, by a real or manual clock`
- [ ] `feat(polling): poll sources on an event loop`
- [ ] `feat(polling): mix blocking and async fetches`

## Next step

Write `Reading`, from "What a reading holds" in `docs/polling.md`.
