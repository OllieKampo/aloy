# Plan: `feat/disjoint-set`

**Status:** Agreed 2026-12-17

**Goal:** aloy-structures 0.1, G2

## Objective

Add `DisjointSet`, groups that merge with a fast answer to whether two
items share one, as [designed](../../../docs/structures.md#disjointset).
Its binding interns and locks as the priority queue's does, so that code
moves first to where both bindings share it.

## Scope

- **In:** the type through every layer. Settled 2026-12-17, for
  `docs/structures.md`: the constructor takes groups or another set, and
  the `repr` lists groups; `add_many` and `connected_many` join
  `merge_many`. SciPy and fastdisjointset join the `bench` group.
- **Out:** splitting groups, removing items, and the other three types.

## Acceptance criteria

1. Admission: spanning trees, network reachability and record linkage use
   it; the standard library has none, and SciPy's is unsafe on
   free-threaded builds; criterion 2 justifies Rust; it has no dependency.
2. At 1,000 and 100,000 items, Kruskal, connectivity-query and
   record-linkage workloads of single calls run at least 2x faster than
   SciPy's `DisjointSet` and than a hand-written dict version.
   fastdisjointset and the bulk forms are reported.
3. Every call behaves as designed and matches a pure-Python model under
   hypothesis and proptest.
4. It pickles, copies, compares, and its `repr` rebuilds it.
5. Threads sharing one lose no merge on 3.14t and 3.15t. An item whose
   `__eq__` uses the same set gets an error, not a deadlock.
6. Each error's message is tested.

## Commit points

- [ ] `docs(structures): settle the disjoint set details`
- [ ] `refactor(structures): share interning and locking between bindings`
- [ ] `feat(structures): add the disjoint set core`
- [ ] `feat(structures): bind the disjoint set privately`
- [ ] `test(structures): benchmark the disjoint set against its rivals`
- [ ] `feat(structures): add DisjointSet`
- [ ] `test(structures): add a first-use task for the disjoint set`

If the benchmark misses criterion 2, stop and tell the developer.

## Next step

Write the settled details into `docs/structures.md`: the first commit
point.
