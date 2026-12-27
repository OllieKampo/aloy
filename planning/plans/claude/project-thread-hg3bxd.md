# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2026-12-27

**Goal:** [every read call](../../roadmaps/polling-reads.md), phase 3

## Objective

Let a poller change while it runs and start again, and poll only what is
wanted: `poller.add`, `poller.remove` and `Source(idle_timeout=)`. This
completes G3.

## Scope

- **In:** those, on threads and asyncio.
- **Out:** health's `idle` state (G4), groups (G6), keyed sources (G7).

Proposed, where the design is silent:

- A woken source fetches at once only if a poll fell due while it slept, so
  none is polled faster than its interval.
- A call that waits keeps its source awake. A fetch that reads its own source
  does not, nor does a push.
- A blocking fetch left running by a restart or `remove` still counts as in
  flight: the source is fetched again when it ends.
- `remove` does not wait. It releases waiting calls as stopping does, and
  callbacks still hear what had arrived. Adding a source twice does nothing.
  Removing an unknown one raises `KeyError`.

## Acceptance criteria

1. The four ways cover each change.
2. A source nobody reads stops, and any read wakes it.
3. An open subscription, stream or waiting call keeps it awake.
4. A poller starts again, on threads or another loop, readings kept.
5. One fetch in flight holds across restarts, `remove` and `add`.
6. `add` and `remove` work from any thread, task, callback or fetch.
7. `latest()` costs at most 5% more, and 50% with an idle timeout.
8. `just check` passes.

## Commit points

- [x] `fix(polling): keep one fetch in flight across restarts`
- [x] `feat(polling): add and remove a running poller's sources`
- [x] `feat(polling): stop polling what nobody reads`

## Next step

Finish the branch: run every check, and write its description.
