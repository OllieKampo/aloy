# Milestone: Foundation

**Status:** Released 2026-12-15

The workspace, the checks and the workflow that every package is built
with. It comes before any public API so that the first real item is
written the way every later one will be.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | One command runs every check | `just check` passes on a fresh clone | Done |
| G2 | A package starts from a template | `just new-package` makes a package that passes `just check` once its README is filled in | Done |
| G3 | The workflow is in the repository | `AGENTS.md`, five skills, two agents and two hooks exist, within the word budgets `just rules` enforces | Done |
| G4 | CI runs the checks everywhere | CI is green on `main`: Linux, macOS and Windows, GIL and free-threaded Python | Done |
| G5 | `main` is protected | Changes reach `main` only through a pull request with CI green, squash-merged | Done |
| G6 | Publishing is ready | Releases 0.1.0, 0.1.1 and 0.2.0 of `aloy` are deleted from PyPI, and a trusted publisher is set up for `aloy-structures` | Done |

G5 and G6 are settings on GitHub and PyPI that only the repository's owner
can change.

## Not in this milestone

- A documentation site. Package READMEs and `docs/design.md` are the
  documentation until the first release.
- The `aloy` bundle distribution, which arrives with the first package
  release.

## Outcome

`main` is protected and green on Linux, macOS and Windows. The PyPI project
`aloy` is kept with no releases until the bundle's 0.3.0. The trusted
publisher for `aloy-structures` expects a workflow named `release.yml` and
an environment named `pypi`, which structures 0.1 adds.
