# Milestone: aloy-polling 0.1

**Status:** Planned

A fresh local copy of remote state, with its age and status, for threads
and asyncio. [`docs/polling.md`](../../docs/polling.md) has the calls, the
guarantees and two worked services. The package is pure Python unless the
scheduler benchmark says otherwise.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | `Source`, `Reading`, `Poller` and `ManualClock` | One test suite passes on threads, on asyncio and in both mixed modes, on GIL and free-threaded interpreters, with no real waits | To do |
| G2 | Every read call, pushed values and the idle timeout | Each guarantee in the design has a test: one fetch in flight, newer never loses to older, a failure is a reading | To do |
| G3 | `derive`, `snapshot` and `Collector` | A derived reading carries the age and error of its inputs, and a collector's window respects both its limits | To do |
| G4 | `SourceGroup`, with `polled` and `derived` | Two instances of one class have separate sources, and `open`, `close` and `max_concurrent` each have a test | To do |
| G5 | Keyed sources | A family respects `max_keys` and its idle timeout. This goal moves to 0.2 if it complicates the scheduler | To do |
| G6 | A scheduler that keeps time | A soak test shows no overlapping fetches and no drift, and a tick-jitter benchmark decides whether the scheduler is Rust or Python | To do |
| G7 | An agent can use the package unaided | The `first-use-tester` agent passes every task in `tests/agent_tasks.md` on its first attempt | To do |
| G8 | Released | `aloy-polling` 0.1.0 is on PyPI and in the `aloy` bundle | To do |

## Not in this milestone

- Database adapters. `Collector.drain()` and a recipe cover storage.
- Rates that adapt, conditional fetches and schedules tied to the wall
  clock. All three are candidates for later.
- Readings shared between processes, which needs an external store.
- The shape of the health object and how a push-only source is declared
  on a group. Both are settled in the branch that builds them.

## Outcome

_Not released yet._
