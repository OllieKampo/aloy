# Plan: `feat/interval-tree`

**Status:** Agreed 2026-12-18

**Goal:** aloy-structures 0.1, G3

## Objective

Add `IntervalTree`, as [designed](../../../docs/structures.md#intervaltree),
on a balanced tree whose nodes record the largest end below.

## Scope

- **In:** the type through every layer; intervaltree in the `bench`
  group; these details, in `docs/structures.md`: ints and floats
  mix and compare exactly, as priorities do; ties order by end, then
  insertion; equal trees list the same entries in order;
  `remove` takes the earliest match, or raises `ValueError`;
  `at_many`, `overlaps_many` and `remove_many` join the bulk forms.
- **Out:** datetime coordinates, closed ranges, merging or splitting
  entries.

## Acceptance criteria

1. Admission: calendars, rate bands and text annotations use it; the
   standard library has none and intervaltree is pure Python; criterion 2
   justifies Rust; no dependency.
2. At 1,000 and 100,000 entries, booking, band-lookup and annotation
   single-call workloads run at least 2x faster than intervaltree.
   The bulk forms are reported.
3. Every call behaves as designed and matches a pure-Python model under
   hypothesis and proptest.
4. It pickles, copies, compares, and its `repr` rebuilds it.
5. On 3.14t and 3.15t, threads sharing one lose no entry and `add_if_free`
   never admits a clash. A value whose `__eq__` uses the tree raises, not
   deadlocks.
6. Each error's message is tested.

## Commit points

- [x] `docs(structures): settle the interval tree details`
- [x] `refactor(structures): share number conversion between bindings`
- [x] `feat(structures): add the interval tree core`
- [x] `feat(structures): bind the interval tree privately`
- [x] `perf(structures): allocate interval tree stacks once`
- [x] `test(structures): benchmark the interval tree against its rivals`
- [x] `feat(structures): add IntervalTree`
- [x] `test(structures): add a first-use task for the interval tree`

If the benchmark misses criterion 2, stop and tell the developer.

## Next step

Finish the branch with the `finish-branch` skill.
