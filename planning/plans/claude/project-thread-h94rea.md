# Plan: `claude/project-thread-h94rea`

**Status:** Agreed 2026-12-28

**Goal:** [aloy-concurrency 0.1](../../milestones/concurrency-0.1.md), G3

## Objective

Give every call that waits an async twin on the same object, so threads
and tasks share channels, ticks and tokens.

## Scope

- **In:** `send_async`, `receive_async`, `receive_many_async`, `async for`,
  `select_async`, `wait_async`, and an error for blocking an event loop.
- **Out:** `RWLock` (G4). Event loops other than asyncio and uvloop.

Agreed, where the design is silent:

- A task that never has to wait still lets others run now and then. A busy
  sender froze the loop otherwise.
- On a task, ticks are as late as asyncio's timers: up to 16 ms on Windows.
  Better would take a hidden thread.

## Acceptance criteria

1. One channel joins threads and tasks on two loops, both ways.
2. No value is lost or repeated, and no waiter is forgotten, when waits are
   cancelled or time out, on asyncio and uvloop.
3. A blocking call on a running loop raises `RuntimeError` naming its twin,
   unless it can never wait.
4. Ctrl-C ends a blocked call on each system.
5. A waiting task lives as long as what it waits on, no longer.
6. Beside a channel that is never empty, a 10 ms timer keeps running.
7. Between a thread and a task, each way: at least twice the throughput of
   janus and culsans, unbounded and at 100, and no less at 1. `Channel` still
   meets G1.
8. `just check` and each system's release wheel tests pass.

## Commit points

- [x] `feat(concurrency): add async twins to Channel`
- [x] `feat(concurrency): add select_async, and twins to tick and CancelToken`
- [x] `feat(concurrency): refuse to block an event loop`
- [x] `test(concurrency): race threads against tasks`

## Next step

Race the release wheels on GitHub's machines, for `benches/README.md`.
