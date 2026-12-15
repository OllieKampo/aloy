# Milestone: aloy-concurrency 0.1

**Status:** Planned

Channels with `select`, atomics and locks, for threads and asyncio.
[`docs/concurrency.md`](../../docs/concurrency.md) has the calls and the
reasoning. Before work starts, check whether a maintained library that
bridges a queue between threads and asyncio already offers `select`.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | `Channel`, bounded or unbounded, that can be closed | It carries at least twice the throughput of `queue.Queue` between threads, and a full channel holds its sender back | To do |
| G2 | `select`, with `tick` and `after` | A thread receives from whichever channel is ready first, no channel is starved, and a timer is an ordinary channel | To do |
| G3 | Async twins on the same objects | One channel passes values between a thread and an asyncio task in both directions | To do |
| G4 | `AtomicInt`, `AtomicRef`, `RWLock` and `synchronized` | A counter loses no increments under contention, and a waiting writer is not starved by readers | To do |
| G5 | `ConcurrentMap` | `update` and `get_or_insert` are atomic under contention. This is the first piece cut if it misbehaves | To do |
| G6 | Proof on free-threaded Python | Every primitive passes a multi-threaded stress test with the GIL off, throughput rises with thread count, and the comparison with ft_utils and cereggii is reported | To do |
| G7 | An agent can use the package unaided | The `first-use-tester` agent passes every task in `tests/agent_tasks.md` on its first attempt | To do |
| G8 | Released | `aloy-concurrency` 0.1.0 is on PyPI and in the `aloy` bundle | To do |

## Not in this milestone

- Waiting to send on several channels at once.
- Rate limiters and a publish and subscribe hub.
- Loops that run at a fixed rate, which `aloy-polling` provides.

## Outcome

_Not released yet._
