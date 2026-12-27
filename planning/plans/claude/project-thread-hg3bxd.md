# Plan: `claude/project-thread-hg3bxd`

**Status:** Draft

**Goal:** [every read call](../../roadmaps/polling-reads.md), phase 2

## Objective

Let a source take values that arrive unasked, and let code hear of each new
reading: `push`, sources with no fetch, `subscribe` and `updates`.

## Scope

- **In:** those four, on threads and asyncio.
- **Out:** demand and the idle timeout (phase 3), expiry (G4), `pushed` on a
  group (G6).

Proposed, where the design is silent:

- `subscribe` hears every reading, and `updates` skips to the newest. A
  callback 1,000 readings behind loses the oldest, and the log says so.
- Leaving the block first runs the callbacks for what has arrived.
- A source with no fetch needs no poller, except to run callbacks.
- A fetch that began before a push is dropped, its error too. So is a push
  whose `at` is older than what is held.

## Acceptance criteria

1. The suite's four ways cover each call.
2. Newer never loses to older, by a Hypothesis model of pushes and fetches.
3. A push can end `wait_for` and `get`, but no `refresh`.
4. Subscribers get the stored reading first, and hear when it turns stale.
5. Callbacks run one at a time, in order. One that raises is logged and
   skipped.
6. A closed or dropped subscription hears no more. Stopping the poller ends
   every `updates`.
7. `changed=True` reports only a new value, error or status.
8. On a manual clock, `advance` also waits for callbacks.
9. A push that nobody hears costs at most twice a `latest()`.
10. `just check` passes, and each call has a runnable example.

## Commit points

- [ ] `feat(polling): push values into a source`
- [ ] `feat(polling): stream a source's readings with updates`
- [ ] `feat(polling): call back with each reading`

## Next step

Write `push` for a source with a fetch, with its test.
