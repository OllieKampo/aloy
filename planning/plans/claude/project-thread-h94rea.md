# Plan: `claude/project-thread-h94rea`

**Status:** Draft

**Goal:** [aloy-concurrency 0.1](../../milestones/concurrency-0.1.md), G6

## Objective

Show that the package holds and pays without the GIL: no type loses
anything under long stress, and the docs say how each does as threads are
added. So far the races stop at four threads.

## Scope

- **In:** stress tests, races with up to 16 threads, and a docs section on
  free-threaded Python.
- **Out:** changes to the types, unless a test finds a fault. Python can
  count references to shared objects in another way, which made counters 1.6
  times as fast. It needs `unsafe`, and keeps a dropped object until a
  garbage collection.

## Acceptance criteria

1. Every public type has a stress test with eight threads or more, which CI
   runs on 3.14t and 3.15t. `tick` has none yet.
2. Those tests, repeated for ten minutes on both Pythons on Linux, Windows
   and macOS, never fail.
3. With 1 to 8 threads sending and as many receiving, a `Channel` takes less
   time than `queue.Queue`, without a limit and with one of 100.
4. With 1 to 16 threads that keep `count.add` or the lock in a local
   variable, `AtomicInt.add` takes less time than a sum under a `Lock`, and so
   do reads of both atomics.
5. `benches/README.md` reports those races, the same with `self.count.add(1)`,
   and counters, references and the map against cereggii.
6. The docs say where a lock is as good or better: for `self.count.add(1)`
   from many threads, for a reference that many replace, and for short
   changes to one key of a map.

## Commit points

- [ ] `test(concurrency): stress every type with eight threads`
- [ ] `test(concurrency): race with up to sixteen threads`
- [ ] `docs(concurrency): say how each type does as threads are added`

## Next step

Agree the plan with Oliver. Then write the stress test for `tick`.
