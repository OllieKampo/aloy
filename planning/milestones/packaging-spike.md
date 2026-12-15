# Milestone: Packaging spike

**Status:** Released 2026-12-15

Every later milestone assumes that separately installed `aloy-*`
distributions can share the `aloy.` prefix, on GIL and free-threaded
Python. This milestone proves it with two packages built from the template.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | Packages installed from wheels share the `aloy.` prefix | `just wheels` imports both packages on Python 3.12, 3.13, 3.14 and free-threaded 3.14 | Done |
| G2 | The same holds in editable mode | `just setup`, then `just test`, passes | Done |
| G3 | A source distribution builds | Installing the sdist into a clean environment builds and imports the package | Done |
| G4 | The `abi3t` wheel loads on both builds of Python 3.15 | `just wheels` passes on 3.15 and free-threaded 3.15, with a final 3.15 release | Done |
| G5 | Every wheel kind builds on Linux, macOS and Windows | The CI `wheels` job is green on all three | Done |

The `abi3t` wheel needs a final 3.15. maturin names the compiled file
`_core.abi3t-<platform>.so`, which 3.15.0b4 does not look for.

## Not in this milestone

- Any public API. The two packages export only `__version__`.
- Publishing to PyPI, which the first package release covers.

## Outcome

Separately installed packages share the `aloy.` prefix. On Linux, macOS and
Windows, CI builds all three wheel kinds for all five packages and imports
them side by side on 3.12, 3.13, 3.14, 3.14t, 3.15 and 3.15t. The GIL stays
disabled on the free-threaded builds. Nothing was published.
