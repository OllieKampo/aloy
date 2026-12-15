# Design

Aloy is a family of small, separately installable Python packages with Rust
cores. Each does one job, proves its speed with a benchmark, and is
documented so that an AI agent picks the right tool and uses it correctly
first time.

## What gets in

Every candidate passes four tests before it is added.

1. **Broad use.** One sentence says when to reach for it, and three
   unrelated kinds of project would.
2. **Not already solved.** The standard library or a dominant package does
   not already do it well. A package counts only if it is maintained and
   installs on the Python versions aloy supports, free-threaded builds
   included. A small or little-used library is named and benchmarked, but
   it does not block admission. `heapq`, `itertools`, `more-itertools`,
   `sortedcontainers` and NumPy set the bar; for graphs it is NetworkX and
   rustworkx, and for geometry Shapely and trimesh.
3. **Rust earns its place.** A benchmark in the repository shows the Rust
   version at least 2x faster than the best pure-Python alternative on a
   realistic workload. Otherwise it ships as plain Python or not at all.
4. **Fits its package.** It serves the package's one-sentence purpose and
   adds no required dependency.

These tests decide whether a type belongs. Once a type is in, the question
changes. A method or feature that someone holding a public aloy type would
reasonably expect it to have, without converting it to another library's
type first, is accepted even where it exists elsewhere, as long as the
work is small. Converting to an awkward interface is never the required
route to something that should be easy.

Rust wins when the loop stays in Rust: algorithms over interned ids,
numeric priorities, searches over a grid. It loses for containers of
arbitrary Python objects, because every hash and comparison calls back
into the interpreter, and for anything whose time is spent in the caller's
own Python functions.

## The packages

Each package's design, with worked examples and the reasoning behind it,
has its own page.

The pages are copies. A package's design is agreed in the maintainer's
design doc first, and `just export-design <saved-read>` rewrites the pages
from a saved read of that doc, so change the design there, not here.

| Package | For | Design |
| --- | --- | --- |
| `aloy-structures` | Data structures the standard library lacks | [structures.md](structures.md) |
| `aloy-geometry` | Vectors, rotations and shapes to measure and query | [geometry.md](geometry.md) |
| `aloy-polling` | A fresh local copy of remote state | [polling.md](polling.md) |
| `aloy-graphs` | Paths and structure, on grids, implicit graphs and stored graphs | [graphs.md](graphs.md) |
| `aloy-concurrency` | Passing work between threads and tasks, and guarding shared state | [concurrency.md](concurrency.md) |

No package depends on another, and none has a required third-party
dependency. Optimisation, control and a publish and subscribe hub are
deferred.

## The three layers of a package

| Layer | Where | Holds |
| --- | --- | --- |
| Core crate | `packages/<area>/core/` | Data structures and algorithms in pure Rust. No PyO3, so Rust projects can use it directly |
| Binding crate | `packages/<area>/src/` | Converts arguments, interns hashable objects to integer ids, maps Rust errors to Python exceptions. No algorithms |
| Python layer | `packages/<area>/python/aloy/<area>/` | Public names, docstrings with examples, stubs for the compiled module, pure-Python conveniences |

The same boundary rules apply in every package.

- **Intern at the edge.** Hashable Python objects become integer ids as
  they enter. Algorithms never touch a Python object.
- **Batch over chatter.** Every call that loads or queries, and so tends to
  run in a loop, has a bulk form ending in `_many`, such as `add_many`,
  because each call across the boundary has a fixed cost.
- **Release the interpreter.** Calls that can run long detach from the
  interpreter so other threads keep working.
- **Safe without the GIL.** No type relies on the interpreter lock. Binding
  classes take `&self` and lock inside Rust, because concurrent `&mut self`
  calls fail PyO3's runtime borrow check on free-threaded Python.
- **Errors map to built-ins.** A Rust error becomes a built-in such as
  `KeyError`, `ValueError`, `TimeoutError` or `RuntimeError`, or a subclass
  of one, never a bare `Exception`.
- **Behave like the standard library.** Types implement the matching
  `collections.abc` protocol, so `len`, `in`, iteration and `==` work as
  expected.
- **Behave like a built-in value.** Every value and container pickles,
  copies, compares and prints a `repr` that rebuilds it. A compiled class
  gets none of this for free. Objects that own threads, locks or
  connections, such as a `Poller`, a `Channel` or an `RWLock`, are exempt,
  and their docstrings say so.

## Built for agents

An agent cannot read Rust source in `site-packages`, so docstrings and
stubs are the only documentation it sees.

| Rule | In practice | Checked by |
| --- | --- | --- |
| The right tool is findable | Each package README fits one screen: purpose, use it when, not when, install, example | `just rules` |
| The wheel documents itself | Every public name has a docstring with a runnable example and its complexity; stubs ship beside the compiled module | Doctests; `just types` |
| One obvious way | One name per concept and one verb per meaning: `add` and `remove` for collections, `push` and `pop` for ordered streams, `send` and `receive` for channels, `merge` for combining, and `_many` on every bulk form. Keyword-only options, no global state | Review of the `API.txt` diff |
| Small surface | Explicit `__all__`; about 25 public names a package at most | `just api` |
| Errors say what to do | Each message gives the value received, what is valid and the fix | Tests assert on message text |
| Names stay put | Semantic versioning; a renamed name keeps an alias for two minor releases | `just api` |
| Agents succeed first try | A fresh agent gets small tasks with only the installed wheel; its first-attempt pass rate is tracked | The `first-use-tester` agent, before each release |

## Packaging

- `aloy` is an implicit namespace package. No `aloy/__init__.py` exists
  anywhere, which lets separately installed distributions share the
  prefix. `just rules` refuses one.
- Each compiled module is private: `aloy.<area>._core`.
- Python 3.12 and later. Free-threaded builds are a first-class target.
- Three wheels cover one platform: `abi3` for GIL builds from 3.12,
  `cp314t` for free-threaded 3.14, and `abi3t` for both builds from 3.15.
  `just wheels` builds them and tests them together.
- Each package has its own version. The `aloy` bundle, which installs them
  all, has a version of its own.
