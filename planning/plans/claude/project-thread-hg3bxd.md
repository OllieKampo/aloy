# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2027-01-01

**Goal:** [ages and derived values](../../roadmaps/polling-derived-values.md), phase 2

## Objective

Add `derive(function, *sources, name=None)`: a source computed from the
values of others, which says how old and how sound they are.

## Scope

- **In:** every read call, on derived sources too.
- **Out:** `snapshot`, `Collector`, `@derived`.

Proposed, the first and third against the design:

1. The value is computed by the first read after an input's value changes,
   not on the poller. There, it was missing in over half the reads just after
   `wait_until_ready`, and behind just after every push. Callbacks still run
   on the poller.
2. While any input is empty, so is the reading, and the function is not
   called.
3. If the function raises, the reading is empty and has the exception. A kept
   value would depend on who read last.
4. `get` and `refresh` fetch the inputs together and wait once.
5. `health()` is that of the input doing worst.
6. `push`, and passing one to a `Poller`, raise `TypeError`. So does an async
   function.

## Acceptance criteria

1. A Hypothesis model agrees on value, age, status and error, for derived
   sources of derived ones too.
2. A read is never behind its inputs.
3. Two parts of one message never mix with another's.
4. `get` takes as long as the slowest input, on threads, asyncio and a
   `ManualClock`.
5. Callbacks, `updates` and `wait_for` hear each change in order.
6. Reading one keeps its inputs awake.
7. mypy and pyright infer its type.
8. A plain poll costs at most 2% more.
9. `just check` passes.

## Commit points

- [ ] `feat(polling): compute a source from others`
- [ ] `feat(polling): fetch and follow what a source is computed from`

## Next step

Write `derive`, `latest` and `health`.
