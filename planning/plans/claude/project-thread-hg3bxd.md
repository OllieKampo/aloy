# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2026-12-23

**Goal:** [aloy-polling 0.1](../../milestones/polling-0.1.md), G1

## Objective

Write polling's scheduler in Rust. It starts asyncio polls in half the
time after they are due, and passes the repository's 2x test there. This
replaces the branch's pure-Python outcome.

## Scope

- **In:** a private Rust scheduler, its race against the Python one, and
  polling's crates again. The tools for pure-Python packages go: nothing
  would use them.
- **Out:** `Source`, `Reading`, `Poller` and every policy, such as
  retries, idling and cooldown. They stay in Python, from G2 on.

## Acceptance criteria

1. The race runs on Linux, macOS and Windows. By the median of five
   rounds, Rust's 99th percentile is at most half of Python's for one
   asyncio source on Linux, and nowhere over 10% later. If it is later
   anywhere, work stops and Oliver decides.
2. A property test holds the schedule to a simple model: fixed rate,
   skipped overlaps, a restarted count, sources added and removed.
3. A manual clock can step the schedule, so tests never wait.
4. No thread holds the interpreter while it waits. A stress test passes
   on 3.14t and 3.15t.
5. `just check` and `just wheels` pass, with three wheel kinds.

## Commit points

- [x] `build(polling): bring back the crates and the rust contender`
- [x] `test(polling): race the schedulers on macos and windows`
- [ ] `feat(polling): add the schedule to the rust core`
- [ ] `feat(polling): run the schedule on threads`
- [ ] `feat(polling): run the schedule on an event loop`
- [ ] `docs(polling): record the rust scheduler`

## Next step

The first race broke criterion 1, so Oliver asked for its slow cases to
be fixed. Read the second `Race` run, then ask him. Remove `race.yml` and
`probe.yml` before the pull request.
