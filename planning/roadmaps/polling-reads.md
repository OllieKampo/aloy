# Roadmap: every read call of polling

**Status:** In progress

**Goal:** [aloy-polling 0.1](../milestones/polling-0.1.md), G3

A source can so far be read only with `latest()`, and only its poller can
give it a value. G3 adds the calls that wait, the values that arrive unasked,
and a poller that changes while it runs. Each has a mechanism of its own that
the next builds on, so each is a branch.

## Scope

- **In:** every read call but `snapshot`, pushed values, the idle timeout,
  restarting a poller, and adding and removing its sources.
- **Out:** cooldown, expiry and health (G4), and `snapshot` (G5).

## Phases

| Phase | Done when | Branch | PR | Status |
| --- | --- | --- | --- | --- |
| 1. Reads that wait: `get`, `refresh`, `wait_for`, `wait_until_ready` and their async twins | Any number of callers share one fetch, none can cancel it, and stopping the poller releases them all | `claude/project-thread-hg3bxd` | #26 | Done |
| 2. Values that arrive: `push`, push-only sources, `subscribe` and `updates` | Newer never loses to older, a subscriber hears of a value that turns stale, and callbacks run in order | `claude/project-thread-hg3bxd` | #29 | Done |
| 3. A poller that changes: `idle_timeout`, restarting, `add` and `remove` | A source nobody reads stops polling until it is read, a closed subscription is no longer demand, and a poller starts again and takes new sources while it runs | `claude/project-thread-hg3bxd` | | In progress |
