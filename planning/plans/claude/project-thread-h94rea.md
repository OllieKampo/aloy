# Plan: `claude/project-thread-h94rea`

**Status:** Agreed 2026-12-25

**Goal:** [aloy-concurrency 0.1](../../milestones/concurrency-0.1.md), G1

## Objective

Add `Channel`, which passes values between threads, and `ChannelClosed`.
The Rust core wakes any kind of waiter, so that `select` and asyncio tasks
join later without a rewrite.

## Scope

- **In:** every blocking call of the design's channel table, `timeout`,
  capacity and overflow.
- **Out:** `select`, ticks and tokens (G2). Async twins, and the error on a
  running event loop that names them (G3).

Agreed, where the design is silent:

- `overflow="drop_oldest"` with no capacity raises `ValueError`, since it
  could never drop.
- `send` does not report a dropped value.
- A negative `timeout` raises `ValueError`, as in polling.

## Acceptance criteria

1. Values arrive once and in order, checked against a model, and under
   stress with many threads and short timeouts.
2. A wait ended by its timeout or Ctrl-C has taken or sent nothing.
3. `close` releases every waiter, and receivers get what is left.
4. `receive_many` returns once it has one value.
5. G1's speeds hold on Linux, on 3.14 and 3.14t. macOS, Windows, aiologic
   and `SimpleQueue` are reported.
6. With a value each millisecond, the spin before a sleep takes at most 5%
   of busy threads' work, or it is shortened.
7. A channel in a reference cycle is collected.
8. `just check` passes, and each error's message is tested.

The [design](../../../docs/concurrency.md) answers the admission tests.
Criterion 5 is the third.

## Commit points

- [x] `feat(concurrency): add the channel core`
- [x] `feat(concurrency): add Channel and ChannelClosed`
- [ ] `test(concurrency): race Channel against its rivals`

## Next step

Race it in `benches/test_channel.py`, then measure the spin beside busy threads.
