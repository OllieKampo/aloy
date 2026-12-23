# Milestone: aloy-polling 0.1

**Status:** Open

A fresh local copy of remote state, with its age and status, for threads
and asyncio. [`docs/polling.md`](../../docs/polling.md) has the calls, the
guarantees and two worked services. The package is pure Python, and ships
as one wheel for every platform, unless the scheduler benchmark says
otherwise. That benchmark is the first goal, so the question is closed
before anything else is built.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | Rust or Python, and the wheel that follows | A tick-jitter benchmark of a prototype scheduler decides it. If Python holds, the package builds without maturin as one `py3-none-any` wheel, and `just wheels` and the release checks accept that as a whole release | To do |
| G2 | `Source`, `Reading`, `Poller` and `ManualClock` | One test suite passes on threads, on asyncio and in both mixed modes, on GIL and free-threaded interpreters, with no real waits. A reading is fixed, pickles, and raises `EmptyReadingError` while empty | To do |
| G3 | Every read call, pushed values and the idle timeout | Each guarantee in the design has a test: one fetch in flight, which no waiting caller can cancel, newer never loses to older, a failure is a reading, a closed subscription is no longer demand, stopping the poller releases every waiter, and a poller starts again and takes new sources while it runs | To do |
| G4 | Cooldown, expiry, health and the fetch hook | A flood of `refresh()` calls starts one fetch for each cooldown, an expired source reads as empty and is not ready, each health state has a test, and `on_fetch` sees every finished fetch | To do |
| G5 | `derive`, `snapshot` and `Collector` | A derived reading carries the age and error of its inputs, and a collector's window respects both its limits | To do |
| G6 | `SourceGroup`, with `polled`, `derived` and `pushed` | Two instances of one class have separate sources, and `open`, `close` and `max_concurrent` each have a test | To do |
| G7 | Keyed sources | A family respects `max_keys` and its idle timeout. This goal moves to 0.2 if it complicates the scheduler | To do |
| G8 | A scheduler that keeps time | A soak test shows no overlapping fetches and no drift, and each rule of the schedule has a test: a skipped poll, a restarted count, retries that double up to the interval, and the default `timeout` and `fresh_for` | To do |
| G9 | An agent can use the package unaided | The `first-use-tester` agent passes every task in `tests/agent_tasks.md` on its first attempt | To do |
| G10 | Released | `aloy-polling` 0.1.0 is on PyPI and in the `aloy` bundle | To do |

## Not in this milestone

- Database adapters. `Collector.drain()` and a recipe cover storage.
- Rates that adapt, conditional fetches and schedules tied to the wall
  clock. All three are candidates for later.
- Readings shared between processes, which needs an external store.
- Streak thresholds on health and a callback for transitions.
  `consecutive_failures` and `subscribe(changed=True)` cover both.
- A name for a periodic job, such as `every`. A recipe shows a job as a
  source whose value nobody reads.

## Outcome

_Not released yet._
