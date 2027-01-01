# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2027-01-01

**Goal:** [groups of sources](../../roadmaps/polling-groups.md), phase 1

## Objective

Let a class declare the sources of one device or service as methods, and each
instance have its own. One poller then runs a fleet.

## Scope

- **In:** `SourceGroup`, `polled`, `derived`, `pushed`; groups in `Poller`,
  `add` and `remove`; `with robot:`.
- **Out:** `open`, `close`, `max_concurrent` (phases 2 and 3).

Agreed, where the design was silent:

1. A poller runs a whole group. `Poller(robot.battery)` raises `TypeError`,
   since the group's connection and limit would not apply.
2. A subclass can replace a source, as with `battery = pushed()` in a test's
   fake. What is derived from it follows.
3. `robot.battery = 80.0` raises, and says to push.
4. A group with no `name` has that of its class.
5. A polled method with parameters raises `TypeError` until G7 adds keys.

## Acceptance criteria

1. Two instances have separate sources, and one poller runs both, on threads
   and asyncio.
2. `add` and `remove` take a group whole, or change nothing.
3. mypy and pyright infer `robot.battery` as `Source[float]`, and refuse a
   derived method whose parameters do not match.
4. A bad setting raises where the class is written.
5. Each mistake above has an error that says what to do.
6. Reading `robot.battery` adds at most 10% to `latest()`.
7. A first-use task covers a group.
8. `just check` passes.

## Commit points

- [x] `feat(polling): declare sources on a class`, which a poller runs too: a
  group's own `with` needs that, so this was two commits and is one

## Next step

Finish the branch: other Pythons, the review, and the pull request.
