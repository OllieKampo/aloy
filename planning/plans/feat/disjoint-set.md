# Plan: `feat/disjoint-set`

**Status:** Agreed 2026-12-17

**Goal:** aloy-structures 0.1, G2

## Objective

Add `DisjointSet`, groups that merge with a fast answer to whether two
items share one, as [designed](../../../docs/structures.md#disjointset).
Its binding shares the priority queue's interning and locking.

## Scope

- **In:** the type through every layer, with the constructor, `repr` and
  bulk forms settled on 2026-12-17. SciPy and fastdisjointset join the
  `bench` group.
- **Out:** splitting groups, removing items, the other three types.

## Acceptance criteria

1. Admission: spanning trees, reachability and record linkage use it;
   the standard library has none, and SciPy's is unsafe on free-threaded
   builds; criterion 2 justifies Rust; it has no dependency.
2. At 1,000 and 100,000 items, Kruskal, connectivity and record-linkage
   workloads of single calls run at least 2x faster than SciPy's and a
   hand-written version. fastdisjointset and the bulk forms are reported.
3. Every call behaves as designed and matches a pure-Python model under
   hypothesis and proptest.
4. It pickles, copies, compares, and its `repr` rebuilds it.
5. Threads sharing one lose no merge on 3.14t and 3.15t. An item whose
   `__eq__` uses the same set gets an error, not a deadlock.
6. Each error's message is tested.

## Commit points

- [x] `docs(structures): settle the disjoint set details`
- [x] `refactor(structures): share interning and locking between bindings`
- [x] `feat(structures): add the disjoint set core`
- [x] `feat(structures): bind the disjoint set privately`
- [x] `perf(structures): find ints by value, without calling __eq__`
- [ ] `test(structures): benchmark the disjoint set against its rivals`
- [ ] `feat(structures): add DisjointSet`
- [ ] `test(structures): add a first-use task for the disjoint set`

If the benchmark misses criterion 2, stop and tell the developer.

## Next step

Race the binding against SciPy, fastdisjointset and a hand-written version.
