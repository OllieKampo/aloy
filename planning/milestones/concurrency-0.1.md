# Milestone: aloy-concurrency 0.1

**Status:** Released 2027-01-01

Channels with `select`, atomics and locks, for threads and asyncio.
[`docs/concurrency.md`](../../docs/concurrency.md) has the calls, the
guarantees and the reasoning. The channels, `select`, the token, the
atomics and `RWLock` have a Rust core. `ConcurrentMap` is plain Python.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | `Channel`, bounded or unbounded, that can be closed | With no capacity and at a capacity of 100, it carries at least twice the throughput of `queue.Queue` between threads, and no less at a capacity of 1 or when two threads answer each other, with the GIL and without it, and the comparison with aiologic is reported. A full channel holds its sender back, or drops its oldest value if told to, and `receive_many` never waits for a full batch | Done |
| G2 | `select`, with `tick` and `CancelToken` | A thread receives from whichever source is ready first, a set token comes before any value, no channel is starved, and `select` ends once every channel has closed, whatever ticks are left. A slow receiver gets one tick, and ticks keep time on Linux, macOS and Windows | Done |
| G3 | Async twins on the same objects | One channel passes values between a thread and an asyncio task in both directions. No value is lost or repeated when waits are cancelled or time out, on threads and on asyncio. A blocking call on a running event loop raises, and Ctrl-C ends a blocked call on each system | Done |
| G4 | `AtomicInt`, `AtomicRef` and `RWLock` | A counter loses no increments under contention, and a waiting writer is not starved by readers. Uncontended, `AtomicInt` is at least twice as fast as a lock around an int, and an `RWLock` read as one of readerwriterlock | Done |
| G5 | `ConcurrentMap`, in plain Python | `update_value` and `get_or_insert` are atomic under contention, a missing key is made once, and a slow function holds up changes to its own key alone | Done |
| G6 | Proof on free-threaded Python | Every primitive passes a multi-threaded stress test with the GIL off. As threads are added, a channel stays ahead of `queue.Queue` and an atomic stays ahead of a lock, and the comparison with cereggii is reported | Done |
| G7 | An agent can use the package unaided | The `first-use-tester` agent passes every task in `tests/agent_tasks.md` on its first attempt | Done |
| G8 | Released | `aloy-concurrency` 0.1.0 is on PyPI and in the `aloy` bundle | Done |

## Not in this milestone

- Waiting to send on several channels at once.
- Rate limiters and a publish and subscribe hub. Broadcasting to many
  subscribers waits with the hub, and until then is a loop over channels
  that drop their oldest value.
- A `synchronized` decorator, which wrapt has.
- Jobs on a timer with retries and health, which `aloy-polling` provides.

## Outcome

`aloy-concurrency` 0.1.0 and the `aloy` bundle 0.4.0, which adds it, went to
PyPI on 2027-01-01, built and published by the release workflow. It has four wheel
kinds where other packages have three: free-threaded Python 3.15 gets its own,
since the shared one was slower there. The pure-Rust core went to crates.io as
`aloy-concurrency-core` 0.1.0, and the `aloy` crate 0.3.0 re-exports it.

Every goal is met. One aim of the work on G6 was missed by a little, and
accepted: on Intel Macs a shared counter was to take 0.8 of its former time at
most, and in two races of eight it took 0.83 and 0.86. On free-threaded Python,
a `ConcurrentMap` is far slower than a lock if many threads do nothing but
change one key, as its documentation says. Three first-use testers passed every
task on their first attempt. What the first two had to guess was answered before
the release, and nothing that the last one asked had misled it.
