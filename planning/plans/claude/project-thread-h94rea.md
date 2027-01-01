# Plan: `claude/project-thread-h94rea`

**Status:** Draft

**Goal:** [aloy-concurrency 0.1](../../milestones/concurrency-0.1.md), G8

## Objective

Release `aloy-concurrency` 0.1.0 and the `aloy` bundle 0.4.0, which adds it.
Every other goal of the milestone is done.

## Scope

- **In:** what the `release` skill asks for, and README links that also work on
  PyPI.
- **Out:** the Rust core on crates.io. Its calls take the binding's own way to
  sleep and to be woken, and Rust programs have crossbeam-channel and tokio.
  So it stays `publish = false`. That narrows the decision of 2026-12-21, that
  a core goes there once its package has an API.

## Acceptance criteria

1. `just release-plan` lists `aloy-concurrency` 0.1.0 and `aloy` 0.4.0 alone.
2. A fresh `first-use-tester` passes all six tasks from the final wheels.
3. The source distribution builds, and passes the package's tests, on Python
   3.12, 3.14t and 3.15t.
4. `twine check` passes, and each README link is absolute and leads somewhere.
5. The release's dry run passes on all five platforms.
6. After the merge and the developer's approval, a clean
   `pip install aloy-concurrency` and `pip install aloy` work from PyPI, and both
   versions have a tag and a GitHub release.

## Commit points

- [ ] `docs(concurrency): make the readme's links work on pypi`
- [ ] `docs: keep the concurrency core off crates.io`
- [ ] `chore(concurrency): release 0.1.0`

## The developer's part

- On PyPI, add a pending publisher for `aloy-concurrency`: owner `OllieKampo`,
  repository `aloy`, workflow `release.yml`, environment `release`.
- Merge, then approve the run.

## Next step

Agree this plan with the developer.
