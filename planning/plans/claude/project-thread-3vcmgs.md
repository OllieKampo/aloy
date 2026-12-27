# Plan: `claude/project-thread-3vcmgs`

**Status:** Agreed 2026-12-27

**Goal:** [RunningStats roadmap](../../roadmaps/running-stats.md), phase 3

## Objective

Add `snapshot()`, one call that gives a summary's figures as of one moment.
Reads of a window timed by the clock are each of their own moment, so a
count can be 1 and the mean beside it nan. The first-use tester called this
its one real difficulty. 0.1.2 waits for it.

## Scope

- **In:** the method, its tests and docs, and a stricter check in first-use
  task 8.
- **Out:** the release, a new record type, and the Rust core, whose reads
  already leave the clock to the caller.

## Acceptance criteria

1. `stats.snapshot()` returns a `RunningStats` whose every read equals the
   original's at the moment of the call, to the last bit.
2. Later pushes to the original, and the clock, change nothing in it.
3. It works in every mode. A clock-timed window's snapshot is timed by the
   caller, so it differs from the original under `==`, and a push without
   `time` raises `ValueError` saying what to do.
4. On free-threaded Python, one snapshot's figures agree while another
   thread pushes.
5. A snapshot costs no more than `copy.copy`, within 10%, for windows of 100
   and 10,000 values. The code of every other call is untouched.
6. Task 8's check fails a solution that reads its figures at different
   moments.
7. It meets the rule for methods in `docs/design.md`: expected, and small.

## Commit points

- [ ] `feat(structures): add snapshot to RunningStats`
- [ ] `test(structures): check task 8's figures share one moment`

## Next step

Write the method in the binding, with its tests and docs.
