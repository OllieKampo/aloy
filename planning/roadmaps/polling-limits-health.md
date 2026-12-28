# Roadmap: limits, health and metrics of polling

**Status:** In progress

**Goal:** [aloy-polling 0.1](../milestones/polling-0.1.md), G4

A service must be able to spare its upstream, refuse values that are too old,
and say how each source is doing. The first two change when a source fetches
and what it holds. The third only reports, in new public types, and has the
first two to report on, so each is a branch.

## Scope

- **In:** `cooldown`, `expires_after`, `source.health()`, `poller.health()`,
  `Poller(on_fetch=)`, and the log of sources that start to fail and recover.
- **Out:** `jitter` and `retry_after` (G8), and the age that a fetched value
  comes with (G5).

## Phases

| Phase | Done when | Branch | PR | Status |
| --- | --- | --- | --- | --- |
| 1. Limits: `cooldown` and `expires_after` | A flood of `refresh()` calls starts one fetch for each cooldown, and an expired source reads as empty and is not ready | `claude/project-thread-hg3bxd` | #36 | Done |
| 2. Reports: `health()`, `on_fetch` and the log | Each health state has a test, and `on_fetch` sees every finished fetch | `claude/project-thread-hg3bxd` | | In progress |
