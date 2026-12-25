# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2026-12-25

**Goal:** [every read call](../../roadmaps/polling-reads.md), phase 1

## Objective

Let a caller wait for a value: `get`, `refresh`, `wait_for` and
`wait_until_ready`, each with an async twin. Callers share the poller's
fetch, so many cost the upstream one request.

## Scope

- **In:** the eight calls, on threads and asyncio, by a real or manual clock.
- **Out:** pushed values and subscriptions (phase 2), the idle timeout
  (phase 3), cooldown (G4).

Agreed, where the design was silent:

- `get()` with no `max_age` accepts a fresh reading.
- `wait_for` accepts the stored value only while it is fresh.
- On a manual clock, `get` and `refresh` fetch at once. Their `timeout` runs
  on that clock.

## Acceptance criteria

1. The suite's four ways cover every call.
2. 1,000 callers share one fetch. One that times out or is cancelled does
   not end it.
3. `refresh` returns a fetch that started after the call.
4. A fetch on demand restarts the count to the next poll.
5. Stopping the poller releases every waiter, and with no poller `get` and
   `refresh` return at once.
6. `get` and `refresh` return at once where a hung fetch holds the source's
   thread.
7. A blocking call in a running loop, and a fetch that waits for its own
   source, each raise an error that says what to do.
8. A `get` that needs no fetch costs at most twice a `latest()`.
9. `just check` passes, and every call has a runnable example.

## Commit points

- [x] `feat(polling): get and refresh a source on demand`
- [ ] `feat(polling): wait for a value, or for every source`

## Next step

Write `wait_for`, whose predicate runs where the caller waits, with its test.
