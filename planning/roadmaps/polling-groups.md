# Roadmap: groups of sources in polling

**Status:** In progress

**Goal:** [aloy-polling 0.1](../milestones/polling-0.1.md), G6

A class declares the sources of one kind of device or service, and each
instance has its own. What the class looks like, when its connection opens
and closes, and how many of its fetches run at once can each go wrong in
their own way, and the last changes how a fetch starts. So each gets a branch.

## Scope

- **In:** `SourceGroup`, `polled`, `derived`, `pushed`, a group's `open` and
  `close`, and `max_concurrent`.
- **Out:** polled methods that take arguments (G7), and `jitter` and
  `retry_after` (G8).

## Phases

| Phase | Done when | Branch | PR | Status |
| --- | --- | --- | --- | --- |
| 1. Declared sources: `SourceGroup`, `polled`, `derived` and `pushed` | Two instances of one class have separate sources, one poller runs both, and a type checker knows the type of each source | `claude/project-thread-hg3bxd` | #45 | Done |
| 2. The connection: `open` and `close` | They run once each time polling of the group starts and stops, on threads and on the event loop, and a failure of either has a stated outcome | `claude/project-thread-hg3bxd` | | In progress |
| 3. A limit on traffic: `max_concurrent` | No more fetches of a group run at once than it allows, blocking and async together, and one that hangs keeps its place | | | Planned |
