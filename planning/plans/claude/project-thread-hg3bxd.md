# Plan: `claude/project-thread-hg3bxd`

**Status:** Agreed 2026-12-22

**Goal:** [aloy-polling 0.1](../../milestones/polling-0.1.md), G1

## Objective

Decide whether polling's scheduler is Python or Rust, by how late each
starts a fetch. Then ship the package the way the answer needs: as one
pure-Python wheel, if Python holds.

## Scope

- **In:** the benchmark, the wheel and release tooling, polling's Rust
  crates, family-wide "Rust cores" wording, two read defaults in the design.
- **Out:** the public API (G2 on), a pure-Python package template.

## Acceptance criteria

1. The benchmark times each fetch's first line against when it was due,
   for a Python scheduler, a Rust one and a bare sleep. It covers one fast
   source and 200 sources, on threads and asyncio, idle and beside a busy
   Python thread, on 3.12, 3.14 and 3.14t.
2. Rust is chosen only if its 99th-percentile lateness is at most half
   Python's and at least 1 ms lower, in any of those cases and in every
   repeated run. Then work stops for a new plan.
3. `just wheels` builds one `py3-none-any` wheel for polling, which
   imports on every interpreter and leaves the GIL off.
4. `release.py stage` takes that wheel as whole, and refuses a compiled
   package with a wheel missing or a pure one with none. Each has a test.
5. `just check` passes.

## Commit points

- [x] `docs(polling): settle empty snapshots and read timeouts`
- [x] `test(polling): race a python scheduler against a rust one`
- [ ] `ci: release a pure-python package whole`
- [ ] `build(polling): ship one pure-python wheel`
- [ ] `docs: claim rust only where it is used`

## Next step

Python held. Teach the wheel and release tools to take a package with no
`Cargo.toml`, then drop polling's crates.
