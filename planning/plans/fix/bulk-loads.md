# Plan: `fix/bulk-loads`

**Status:** Agreed 2026-12-17

**Goal:** none: follow-ups from the review of #6, in aloy-structures 0.1

## Objective

The review of #6 found three gaps in what the bulk calls say and accept.
Some messages give a fix that does not fit one pair, or leave out a valid
form. A type checker refuses an int queue as a source for a float queue,
which works at runtime and which the docstring's advice on annotations
implies.

## Scope

- **In:**
  - the message for one pair passed to `PriorityQueue`, `push_many`,
    `merge_many` or `connected_many`;
  - `merge_many`'s message for something not iterable;
  - a read-only protocol in `_core.pyi` for a queue used as a source.
- **Out:**
  - runtime behaviour other than messages;
  - changelog entries, since both classes are unreleased;
  - `DisjointSet`'s item type, which is invariant in the same way.

## Acceptance criteria

1. `PriorityQueue(("email", 2))` and `push_many(("email", 2))` raise
   `TypeError` saying to wrap the pair in a list, as `[('email', 2)]`.
2. `merge_many(("a", "b"))` says to call `merge('a', 'b')`, and
   `connected_many(("a", "b"))` says to call `connected('a', 'b')`.
3. `merge_many(5)` lists another `DisjointSet` as valid, and
   `connected_many(5)` does not.
4. In `tests/typed`, these pass:
   - `floats.push_many(ints)`;
   - `g: PriorityQueue[str, float] = PriorityQueue(ints)`.
5. In `tests/typed`, these are still refused:
   - `ints.push_many(floats)`;
   - a tuple queue pushed into a number queue.
6. Tests assert 1 to 3, and `just check` passes.

## Commit points

- [x] `fix(structures): say how to pass one pair to a bulk call`
- [x] `fix(structures): say that merge_many takes another disjoint set`
- [ ] `fix(structures): accept an int queue as a source of float pairs`

## Next step

Write the third commit point: the protocol in `_core.pyi` for a queue used
as a source, with its typed tests.
