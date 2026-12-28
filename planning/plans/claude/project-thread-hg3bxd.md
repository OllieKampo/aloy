# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2026-12-28

**Goal:** [limits and health](../../roadmaps/polling-limits-health.md), phase 1

## Objective

Let a source protect its upstream and its readers:
`Source(cooldown=, expires_after=)`. However many callers ask, fetches stay
apart, and a value that is too old is served to nobody.

## Scope

- **In:** both settings, for every read call, subscription and stream.
- **Out:** health and `on_fetch` (phase 2), retries and jitter (G8).

Agreed, where the design was silent:

- A `cooldown` longer than the `interval` raises `ValueError`, since the
  polls could not keep their rate.
- The cooldown stays with the source. One whose poller restarts, or that
  moves to another, still waits for it, so its first poll can be late.
- `expires_after` can be shorter than `fresh_for`. The value then goes from
  fresh to empty and is never stale.
- A pushed value that is already too old is ignored.

## Acceptance criteria

1. The four ways cover each setting.
2. A flood of `refresh()` calls starts one fetch for each cooldown. A call
   whose `timeout` ends first returns at once.
3. No two fetches start within the cooldown, whatever asks: a poll, a call, a
   wake-up, a restart or `add`.
4. An expired source reads as empty in every call, with its latest error, and
   is not ready. Its message says why.
5. Subscriptions and streams hear of an expiry when it happens.
6. `latest()` costs at most 5% more. A `refresh()` that returns at once takes
   at most 50 µs.
7. `just check` passes.

## Commit points

- [x] `feat(polling): keep a source's fetches apart with a cooldown`
- [ ] `feat(polling): drop a value once it is too old to serve`

## Next step

Write the expiry, in `Source._read` and what follows a value as it ages.
