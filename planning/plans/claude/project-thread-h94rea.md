# Plan: `claude/project-thread-h94rea`

**Status:** Agreed 1 January 2027, with the crate

**Goal:** [aloy-concurrency 0.1](../../milestones/concurrency-0.1.md), G8

## Objective

Release `aloy-concurrency` 0.1.0, the bundle `aloy` 0.4.0, and the crates
`aloy-concurrency-core` 0.1.0 and `aloy` 0.3.0. Every other goal is done.

## Scope

- **In:** what the `release` skill asks for, a README and examples for the
  crate, two functions that say how long a Rust thread waits, and README links
  that also work on PyPI.
- **Out:** async calls in Rust, and `concurrency` among the `aloy` crate's
  default features.

## Acceptance criteria

1. `just release-plan` lists those four releases alone.
2. A fresh `first-use-tester` passes all six tasks from the final wheels.
3. The source distribution builds, and passes the package's tests, on Python
   3.12, 3.14t and 3.15t.
4. `twine check` passes, and README links are absolute and lead somewhere.
5. The crate's examples run as tests, and its README says when another crate
   is the better choice.
6. The release's dry run passes on all five platforms.
7. After the release, a clean install of each from PyPI and crates.io works,
   and each has a tag and a GitHub release.

## Commit points

- [x] `feat(concurrency): let rust programs use the core`
- [x] `docs(concurrency): make the readme's links work on pypi`
- [ ] `chore(concurrency): release 0.1.0`

## The developer's part

- Add PyPI's pending publisher for `aloy-concurrency`.
- After the merge, publish `aloy-concurrency-core` by hand and set up its
  trusted publisher, and only then approve the run.

## Next step

Close the changelogs and the milestone, and add the package to the bundle.
