# Planning

What is being built, in order. This page is the public roadmap.

| # | Milestone | Brings | Status |
| --- | --- | --- | --- |
| 1 | [Packaging spike](milestones/packaging-spike.md) | Proof that separately installed packages share the `aloy.` prefix on GIL and free-threaded Python | Released 2026-12-15 |
| 2 | [Foundation](milestones/foundation.md) | The workspace, the checks, CI and the workflow every later milestone uses | Released 2026-12-15 |
| 3 | [aloy-structures 0.1](milestones/structures-0.1.md) | The first released package, and the `aloy` bundle | Open |
| 4 | [aloy-geometry 0.1](milestones/geometry-0.1.md) | Vectors, rotations and shapes to measure and query | Planned |
| 5 | [aloy-polling 0.1](milestones/polling-0.1.md) | A fresh local copy of remote state, with its age and status | Planned |
| 6 | [aloy-graphs 0.1](milestones/graphs-0.1.md) | Shortest paths and structure, on grids, implicit graphs and stored graphs | Planned |
| 7 | [aloy-concurrency 0.1](milestones/concurrency-0.1.md) | Channels with `select`, atomics and locks, for threads and asyncio | Planned |
| 8 | Prune and plan | Anything that failed an admission test in practice is removed, and the deferred candidates are weighed for 0.2 | Planned |

Deferred, to be weighed again at milestone 8: optimisation (an
ask-and-tell optimiser is the form worth revisiting), control (PID and
fuzzy controllers) and a pub/sub hub. Each package's design is in
[`docs/`](../docs/design.md).

## The records

| Record | Where | Written |
| --- | --- | --- |
| Milestone | `milestones/<name>.md`, from [its template](milestones/TEMPLATE.md) | When the milestone opens. The branch that meets a goal marks it *Done* |
| Roadmap | `roadmaps/<feature>.md`, from [its template](roadmaps/TEMPLATE.md) | Only when one goal needs more than one branch |
| Branch plan | `plans/<branch>.md`, from [its template](plans/TEMPLATE.md) | First commit of a branch that may outlast a session. Deleted before its pull request opens |
| Decisions | [`decisions.md`](decisions.md) | When a choice constrains later work |

A milestone's status is *Planned*, *Open* or *Released* with its date. A
goal's is *To do*, *In progress*, *Done*, *Deferred* or *Dropped*.
`just status` reads both.

Bugs and proposals are [GitHub issues](https://github.com/OllieKampo/aloy/issues).
How to work on a milestone is in [`AGENTS.md`](../AGENTS.md).
