# Plan: `claude/project-thread-3vcmgs`

**Status:** Agreed 2026-12-20

**Goal:** [structures 0.1](../../milestones/structures-0.1.md) G5, phase 1 of the [RunningStats roadmap](../../roadmaps/running-stats.md)

## Objective

Adds `RunningStats` with three of its four modes: the whole stream, the
last n values and a half-life. The time window follows in its own branch.

## Scope

- **In:** every call the design lists for these modes, benchmarks, a
  first-use task.
- **Out:** `duration=` and `push(time=)`, which arrive with phase 2.

## Acceptance criteria

1. The four admission tests of `docs/design.md` are answered.
2. At least 2x faster than rolling on count windows and than runstats'
   pure-Python version on whole streams, by single and bulk pushes, at two
   sizes. NumCircBuf is reported.
3. The cost that skewness and kurtosis add to `push` is measured through
   the binding. Under 5%, they are always carried. Otherwise they go behind
   a setting that is off by default.
4. The core is property-tested against a model that recomputes from every
   value, and the binding against `statistics` with Hypothesis.
5. It pickles, copies, compares and prints a `repr` that rebuilds it.
6. Thread stress tests pass on free-threaded builds.
7. Every error message is asserted, including a read that names a mode
   that supports it.
8. `just check` passes and CI is green.

## Commit points

- [x] `docs: plan runningstats whole stream, count window and half-life`
- [x] `feat(structures): add RunningStats for whole streams`, with the
      moment cost measured: none, so always carried
- [x] `feat(structures): add the count window to RunningStats`
- [x] `feat(structures): add the half-life to RunningStats`
- [ ] `test(structures): race RunningStats against rolling and runstats`
- [ ] `test(structures): add a first-use task for RunningStats`

## Next step

Write `benches/test_running_stats.py`: race rolling on count windows and
runstats' pure-Python version on whole streams, with NumCircBuf reported.
