# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2027-01-01

**Goal:** [ages and derived values](../../roadmaps/polling-derived-values.md), phase 1

## Objective

Let a value keep the age it arrives with, so that data from another
service never looks newer than it is. A fetch returns `Fetched(value, age=)`,
and a stream uses `push(value, age=)`.

## Scope

- **In:** both, as designed.
- **Out:** `derive`, `snapshot`, `Collector`.

Proposed, where the design is silent:

- A fetched value older than the one held does not replace it, and the fetch
  still counts as a success. In a simulation of three replicas behind a load
  balancer, up to 12% of polls went back in time without this, and under 1%
  with it.
- One already past `expires_after` is not kept, as with a push. That fetch
  succeeds too.
- `wait_for` passes over a fetched value that came stale, as it does a push.
- `age` is required. A fetch that returns `Fetched` does so each time, with
  `age=0.0` for a new value, or type checkers cannot tell the value's type.
- `push(Fetched(...))` raises `TypeError` and names `age=`.

## Acceptance criteria

1. In a chain of three sources, on threads and asyncio, the last says how old
   the first one's value is.
2. The time a reply took adds to its age.
3. A Hypothesis model of fetches and pushes with ages agrees on value, age,
   status and error.
4. A negative or infinite age fails the fetch, and makes `push` raise.
5. mypy and pyright see `Source[T]` for a fetch of `Fetched[T]`.
6. A poll of a plain value costs at most 2% more.
7. `just check` passes.

## Commit points

- [x] `feat(polling): keep the age that a fetched value comes with`
- [ ] `feat(polling): push a value with its age`

## Next step

Commit `push(age=)`.
