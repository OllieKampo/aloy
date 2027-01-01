# Plan: `claude/project-thread-h94rea`

**Status:** Agreed 2027-01-01

**Goal:** [aloy-concurrency 0.1](../../milestones/concurrency-0.1.md), G6

## Objective

Show that the package holds and pays without the GIL: no type loses
anything under long stress, and the docs say how each does as threads are
added.

## Scope

- **In:** stress tests, races, a docs section on free-threaded Python, and
  one `unsafe` call that makes counters faster where threads fight over
  them. Such a counter is then freed only at a garbage collection.
- **Out:** other changes to the types, but for faults found.

## Acceptance criteria

1. Every public type has a stress test with eight threads, which CI runs on
   3.14t and 3.15t.
2. Repeated for ten minutes on both, on Linux, Windows and macOS, those
   tests never fail.
3. With 1 to 8 senders and as many receivers, a `Channel` takes less time
   than `queue.Queue`, with no limit and with one of 100.
4. With 1 to 16 threads that keep the object in a local variable,
   `AtomicInt.add` takes less time than a sum under a `Lock`, and so do reads
   of both atomics.
5. From 2 to 16 threads, `self.count.add(1)` takes at most 0.8 of its time
   before. One thread's counter is no slower, and is freed at once.
6. `benches/README.md` reports those races, and counters, references and the
   map against cereggii.
7. The docs say where a lock does better: for a reference that many replace,
   and for short changes to one key of a map.

## Commit points

- [x] `perf(concurrency): make counters that threads share faster`
- [x] `test(concurrency): stress every type with eight threads`
- [x] `test(concurrency): race with up to sixteen threads`
- [x] `docs(concurrency): say how each type does as threads are added`

## Next step

Finish the branch: the description, the review and its findings.
