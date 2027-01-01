# Roadmap: ages, derived sources, snapshots and collectors of polling

**Status:** In progress

**Goal:** [aloy-polling 0.1](../milestones/polling-0.1.md), G5

What a service makes of its sources must be as honest about age as the
sources are. An age that comes with a value changes what a source stores. A
derived source builds on that, and runs code as its inputs change. A snapshot
and a collector only read, derived sources included, so they come last.

## Scope

- **In:** `Fetched`, `push(age=)`, `derive`, `snapshot`, `Snapshot` and
  `Collector`.
- **Out:** `derived` methods on a group (G6), and sending another service
  only what changed (a candidate for 0.2).

## Phases

| Phase | Done when | Branch | PR | Status |
| --- | --- | --- | --- | --- |
| 1. Ages: `Fetched` and `push(age=)` | In a chain of three sources, the last says how old the first one's value is | `claude/project-thread-hg3bxd` | #40 | Done |
| 2. Derived sources: `derive` | A derived reading carries the age and the error of its inputs, and is computed again when any of them changes | `claude/project-thread-hg3bxd` | #41 | Done |
| 3. Reading together and over time: `snapshot` and `Collector` | A snapshot with a `max_age` fetches what is too old and waits once for all of it, and a collector's window respects both its limits | `claude/project-thread-hg3bxd` | | In progress |
