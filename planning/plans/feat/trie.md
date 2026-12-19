# Plan: `feat/trie`

**Status:** Agreed 2026-12-19

**Goal:** [aloy-structures 0.1](../../milestones/structures-0.1.md), G4

## Objective

Adds `Trie`, a dict with string keys that answers prefix questions, as
designed in [`docs/structures.md`](../../../docs/structures.md#trie). It is
the second type to cut, so the binding is timed against pygtrie before its
tests are written, and work stops if it is under 2x.

## Scope

- **In:** every layer, tests, benchmarks and records. Settled details go
  into `docs/structures.md`.
- **Out:** what the design defers (separator keys, results by weight,
  fuzzy matching), bytes keys and case folding.

## Acceptance criteria

1. Admission. Broad use: autocomplete, phone codes and routes matched by
   longest prefix, text split into words. Not solved: the standard library
   has no trie, pygtrie is pure Python, marisa-trie cannot change once
   built, and datrie needs a compiler and a stated alphabet. Fits: no
   runtime dependency.
2. Speed: single calls at least 2x faster than pygtrie in the
   autocomplete, routing and word-splitting workloads, at 1,000 and
   100,000 keys. Reported: datrie where it builds, the `bisect` and
   `dict` idiom, and the bulk calls.
3. Seeded property tests pass against a `BTreeMap` in the core and a
   `dict` in Python. Keys include `""`, non-ASCII text, lone surrogates
   and keys that prefix one another.
4. Pickling, copying, `==` and a rebuilding `repr` are tested.
5. Thread stress tests pass on free-threaded 3.14 and 3.15.
6. Each error message is asserted; a bulk call's names the refused index.
7. `just check` and `just wheels` pass.

## Commit points

- [ ] `feat(structures): add a radix trie to the core crate`
- [ ] `feat(structures): add Trie`
- [ ] `test(structures): race Trie against pygtrie, datrie and the bisect idiom`
- [ ] `test(structures): add a first-use task for prefix lookups`

## Next step

Write the core radix tree, its proptest model and Criterion benchmark.
