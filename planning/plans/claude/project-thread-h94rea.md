# Plan: `claude/project-thread-h94rea`

**Status:** Agreed 1 January 2027

**Goal:** [aloy-concurrency 0.1](../../milestones/concurrency-0.1.md), G7

## Objective

A fresh `first-use-tester` passed all five tasks on its first attempt, from
the wheels of `main`. Yet no task needs `select_async` or a channel that drops
its oldest value, and the tester had to guess six things. This branch tests
what was left out, and answers the guesses.

## Scope

- **In:** a sixth task, the docstrings, two errors.
- **Out:** new calls. Python's own messages for `with lock:` and
  `token.cancelled()`, which the help pages answer.

## Acceptance criteria

1. Task 6 has one asyncio task show only the newest reading of a fast
   thread, obey commands and stop at once. Its check fails for an answer that
   queues every reading or polls.
2. `AtomicRef.update` with an `async def` function raises `TypeError` and
   keeps the value. Today it stores the coroutine.
3. `write()` inside one's own `read()` says to let go, take `write()` and look
   again.
4. Docstrings say that `get_or_insert` never waits for a key with a value, how
   to replace a value whatever it was, that a set token wins even once every
   channel is closed, that `receive_many` makes room at once, and how a
   request gets its answer and a task awaits a thread's end.
5. A fresh tester passes all six tasks on its first attempt, from wheels of
   this branch, and guesses none of this again.
6. `just check` passes.

## Commit points

- [x] `fix(concurrency): say how to put two mistakes right`
- [x] `docs(concurrency): answer what a first user had to guess`
- [x] `test(concurrency): add a first-use task for select_async`

## Next step

Run a fresh `first-use-tester` on wheels of this branch.
