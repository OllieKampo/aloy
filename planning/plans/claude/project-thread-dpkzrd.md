# Plan: `claude/project-thread-dpkzrd`

**Status:** Agreed 2026-12-21

**Goal:** [aloy-structures 0.1](../../milestones/structures-0.1.md), G7

## Objective

Publish every release from CI, so that a release takes two clicks: merge
the release pull request, then approve the run. A merge to `main`
releases each package, bundle or crate whose version is not tagged yet,
through trusted publishing to PyPI and crates.io.

## Scope

- **In:** `.github/workflows/release.yml`; `tools/release.py`, which finds
  what to release and writes its notes; the `aloy` bundle in `bundle/`;
  manylinux wheels from `tools/wheels.py`; the release skill,
  `docs/design.md` and a decision replacing crates published by hand.
- **Out:** musllinux and Windows ARM wheels, and changelogs for crates.

## Acceptance criteria

1. A package or the bundle is released when its changelog has a dated
   section for its version and `<name>-v<version>` is not tagged. A
   publishable crate is released when `rust-<crate>-v<version>` is not
   tagged.
2. Every wheel kind is built for Linux x86_64 and aarch64
   (manylinux_2_28), macOS arm64 and x86_64 and Windows x64, with an
   sdist, and installed and imported before anything is published.
3. `just wheels` installs the bundle too, so a bundle range that misses a
   package's version fails CI.
4. One approval of the `release` environment publishes everything:
   packages before the bundle, a core before `aloy`. A rerun skips what
   is already published.
5. Each release gets its tag and a GitHub release whose notes are its
   changelog section.
6. A pull request that changes the release files runs everything except
   publishing.
7. `just release-plan` prints what a merge would release, and
   `just check` passes.

## Commit points

- [x] `build: build manylinux wheels and the aloy bundle`
- [ ] `ci: publish releases from ci when a release merges`
- [ ] `docs: describe releasing from ci`

## Next step

Write `tools/release.py` and `.github/workflows/release.yml`.
