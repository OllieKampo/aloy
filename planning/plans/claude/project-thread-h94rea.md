# Plan: `claude/project-thread-h94rea`

**Status:** Agreed 28 December 2026

**Goal:** [Concurrency 0.1](../../milestones/concurrency-0.1.md), G4

## Objective

Threads and tasks share a counter, an object or a large structure safely. `AtomicInt` and `AtomicRef` replace a lock around one value, and `RWLock` lets many read while nobody writes.

## Scope

- **In:** the calls in [the design](../../../docs/concurrency.md#shared-state), and `AtomicInt.update(fn)`.
- **Out:** `ConcurrentMap`; turning a read lock into a write lock; throughput as threads are added (G6).

## Acceptance criteria

1. Eight threads lose no increment, and no `update` of either atomic.
2. `count += 1`, `count.value += 1` and `count == 1` raise errors that name the right call. A sum past 64 bits raises `OverflowError` and changes nothing.
3. A waiting writer holds back new readers. After a writer, the readers already waiting go before the next, so neither side starves.
4. Asking again for a lock the thread or task holds raises `RuntimeError`.
5. Timeouts, cancels and Ctrl-C leave no lock held and lose no wake-up, on threads and asyncio.
6. Admission: counters, settings and caches need these in services, data tools and games; cereggii's atomics are little used and are compared; uncontended, `AtomicInt.add` and an `AtomicRef` read are at least 2x a lock around the value, and an `RWLock` read 2x readerwriterlock's; no new dependency.
7. The docs say when a plain `Lock` is faster than an `RWLock`.

## Commit points

- [x] `feat(concurrency): add AtomicInt and AtomicRef`
- [x] `feat(concurrency): add RWLock for threads`
- [ ] `feat(concurrency): use an RWLock from asyncio`
- [ ] `docs(concurrency): benchmark and explain shared state`

## Next step

Give `RWLock` its calls for asyncio, `read_async` and `write_async`.
