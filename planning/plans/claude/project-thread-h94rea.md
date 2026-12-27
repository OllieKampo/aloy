# Plan: `claude/project-thread-h94rea`

**Status:** Agreed 2026-12-27

**Goal:** [aloy-concurrency 0.1](../../milestones/concurrency-0.1.md), G2

## Objective

Add `select`, `tick` and `CancelToken`, so that one thread can wait on work,
a timer and a stop signal at once.

## Scope

- **In:** the design's calls for threads.
- **Out:** async twins (G3). Sending on several channels. Finer timing for
  `timeout`: only ticks get an exact timer.

Agreed, where the design is silent:

- Given only ticks and tokens, `select` keeps waiting, so
  `select(heartbeat, stop)` is a loop that stops at once.
- A receiver that fell behind gets the latest tick, not the first it missed.
- `close()` ends a tick, and `send` on one raises `TypeError`.

## Acceptance criteria

1. A set token comes before any value and wakes every waiter. Its timeout
   needs no thread.
2. Checked against a model, `select` takes from the ready channel it has gone
   longest without choosing.
3. No value is lost or repeated when many threads mix `select`, `receive`,
   short timeouts and Ctrl-C.
4. `select` raises `ChannelClosed` once every channel but the ticks is closed
   and empty.
5. Ticks are due at exact multiples of the interval, and a slow receiver gets
   one. In an idle program, a tick every 20 ms is at most 5 ms late in 99% of
   cases on Linux, macOS and Windows.
6. `select` over three channels has at least twice the throughput of one
   `queue.Queue` of pairs, on Linux with 3.14 and 3.14t. `Channel` keeps
   G1's speeds.
7. `just check` passes, as do the tests on each system's release wheels.

## Commit points

- [x] `feat(concurrency): add CancelToken`
- [x] `feat(concurrency): add tick`
- [ ] `feat(concurrency): add select`
- [ ] `test(concurrency): race select and time ticks`

## Next step

Write `core/src/select.rs` over channels, ticks and tokens, with its model test.
