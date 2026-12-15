# Milestone: Packaging spike

**Status:** Open

Every later milestone assumes that separately installed `aloy-*`
distributions can share the `aloy.` prefix, on GIL and free-threaded
Python. This milestone proves it with two packages built from the template.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | Packages installed from wheels share the `aloy.` prefix | `just wheels` imports both packages on Python 3.12, 3.13, 3.14 and free-threaded 3.14 | Done |
| G2 | The same holds in editable mode | `just setup`, then `just test`, passes | Done |
| G3 | A source distribution builds | Installing the sdist into a clean environment builds and imports the package | Done |
| G4 | The `abi3t` wheel loads on both builds of Python 3.15 | `just wheels` passes on 3.15 and free-threaded 3.15, with a final 3.15 release | In progress |
| G5 | Every wheel kind builds on Linux, macOS and Windows | The CI `wheels` job is green on all three | To do |

G4 is confirmed only by hand so far. The wheel was built with 3.15.0b4,
which looks for `_core.abi3t.so`, while maturin names the file
`_core.abi3t-<platform>.so`, the name final 3.15 releases accept. Renamed
by hand, the same file imported on both builds of 3.15.0b4 and left the
GIL disabled on the free-threaded one. CI installs a final 3.15 and
settles it.

## Not in this milestone

- Any public API. The two packages export only `__version__`.
- Publishing to PyPI, which the first package release covers.

## Outcome

_Not released yet._
