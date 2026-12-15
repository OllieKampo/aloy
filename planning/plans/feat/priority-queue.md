# Plan: `feat/priority-queue`

**Status:** Draft

**Goal:** aloy-structures 0.1, G1

## Objective

Add `PriorityQueue`, a queue whose items can change priority or leave while
queued, as [designed](../../../docs/structures.md#priorityqueue). It is the
first type built, so it also sets up the rival benchmarks and the first-use
tasks that later types reuse.

## Scope

- **In:** the type through every layer, `just bench structures`, and
  `tests/agent_tasks.md`.
- **Out:** the other four types, blocking waits, priorities that are not
  numbers, and the release workflow.

## Acceptance criteria

1. Admission: searches, job queues and simulations use it; `heapq` cannot
   re-prioritise; criterion 2 justifies Rust; it has no dependency.
2. At 1,000 and 100,000 items, replayed search and job-queue workloads run
   at least 2x faster than pqdict and heapdict. The `heapq` idiom and
   rheaps are reported.
3. Every call in the design behaves as written, and matches a pure-Python
   model under hypothesis.
4. It pickles, copies, compares, and its `repr` rebuilds it.
5. Threads sharing a queue lose and duplicate nothing on 3.14t and 3.15t.
   An item whose `__eq__` uses the same queue gets an error, not a deadlock.
6. Each error's message is tested.

## Commit points

- [ ] `feat(structures): add the priority queue core`
- [ ] `feat(structures): bind the priority queue privately`
- [ ] `test(structures): benchmark the priority queue against its rivals`
- [ ] `feat(structures): add PriorityQueue`
- [ ] `test(structures): add the first-use tasks`

If the third misses criterion 2, stop and tell the developer.

## Next step

No code yet. The developer agrees this plan and settles what the design
leaves open: re-push ties, number types, mixed priorities, iteration order,
constructor, equality, errors, bulk calls, `items()` and `clear()`. They
update the design doc, then the core starts.
