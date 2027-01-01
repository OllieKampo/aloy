# Design

Aloy is a family of small, separately installable Python packages, with
Rust where a benchmark earns it. Each does one job and is documented so
that an AI agent picks the right tool and uses it correctly first time.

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

Each page is the agreed design. Change it in the same pull request as the
code it describes.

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
Left out altogether: motion planning and anything specific to robotics,
games, PySide6 GUIs, reinforcement learning, terminal plotting and
miscellaneous helpers.

Each package says what it leaves to others, so its own job stays clear.

| Package | Leaves out | Use instead |
| --- | --- | --- |
| `aloy-structures` | Sorted containers, caches, two-way maps, ordered sets | `sortedcontainers`, [cachebox](https://github.com/awolverp/cachebox), `bidict`, and `dict` keys |
| `aloy-geometry` | Combining shapes, mesh files and repair | Shapely, trimesh |
| `aloy-polling` | Keyed caches of function results, jobs run by calendar, retries as a general tool, carrying messages between services | [advanced-caching](https://pypi.org/project/advanced-caching/) or cachebox, a job scheduler, a retry library, HTTP, gRPC or a message broker |
| `aloy-graphs` | Flows, matching, centrality, community detection | NetworkX, one conversion call away |
| `aloy-concurrency` | Rate limiters, pub/sub, a `synchronized` decorator, and jobs on a timer that need retries or health | [pyrate-limiter](https://pypi.org/project/pyrate-limiter/) or [aiolimiter](https://pypi.org/project/aiolimiter/), a message broker, [wrapt](https://pypi.org/project/wrapt/), and `aloy-polling` |

Some items were cut or moved to keep each package sharp. `BiMap` holds
arbitrary Python objects, so Rust would not beat `bidict`; the pub/sub hub
is an application pattern, not a primitive; the fixed-rate clock became
the scheduler inside `aloy-polling`; and `aloy-optimize`, once planned as a
sixth package, is deferred.

## The three layers of a package

| Layer | Where | Holds |
| --- | --- | --- |
| Core crate | `packages/<area>/core/` | Data structures and algorithms in pure Rust. No PyO3, so Rust projects can use it directly |
| Binding crate | `packages/<area>/src/` | Converts arguments, interns hashable objects to integer ids, maps Rust errors to Python exceptions. No algorithms |
| Python layer | `packages/<area>/python/aloy/<area>/` | Public names, docstrings with examples, stubs for the compiled module, pure-Python conveniences |

How much each layer holds varies. `aloy-polling` is mostly Python, and its
core is the scheduler alone.

The same boundary rules apply in every package with a core.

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
  connections, or that threads share to change, such as a `Poller`, a
  `Channel`, an `RWLock` or an `AtomicInt`, are exempt, and their docstrings
  say so.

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
| Docs are machine-readable | `llms.txt` at the repository root indexes the docs, and every page is Markdown | Review |
| Agents succeed first try | A fresh agent gets small tasks with only the installed wheel; its first-attempt pass rate is tracked | The `first-use-tester` agent, before each release |

An error written to that rule:

```text
KeyError: node 'depot' is not in the graph.
shortest_path needs both ends to exist. Add it with graph.add_node('depot'),
or add an edge that uses it.
```

## Packaging

- `aloy` is an implicit namespace package. No `aloy/__init__.py` exists
  anywhere, which lets separately installed distributions share the
  prefix. `just rules` refuses one.
- Each compiled module is private: `aloy.<area>._core`.
- A package with no compiled code is built without maturin and ships one
  `py3-none-any` wheel. That wheel installs on every platform and is the
  whole of the package's release.
- Python 3.12 and later. Free-threaded builds are a first-class target.
- Three wheels cover one platform: `abi3` for GIL builds from 3.12,
  `cp314t` for free-threaded 3.14, and `abi3t` for both builds from 3.15.
  `aloy-concurrency` adds a fourth, `cp315t` for free-threaded 3.15 alone,
  which is faster there.
  `just wheels` builds them and tests them together. Linux counts as two
  platforms, glibc and musl, so that Alpine Linux gets wheels too.
- Every wheel and sdist carries both licence texts, and every crate builds
  on the Rust version it declares: `just wheels` and `just msrv` check.
- Each package has its own version. The `aloy` bundle, which installs them
  all, has a version of its own.

## Repository layout

Each package lives whole in one folder, so anyone working on graphs opens
`packages/graphs/` and nothing else.

```text
aloy/
├── AGENTS.md            how to build, test and add to this repo
├── README.md            what aloy is; one line and install command per package
├── llms.txt             index of the docs for agents using the library
├── justfile             one entry point: just check, just test graphs, just wheels
├── Cargo.toml           Cargo workspace: shared dependency versions, lints, release profile
├── pyproject.toml       uv workspace root: dev tools only, never published
├── uv.lock
├── packages/
│   ├── structures/
│   │   ├── README.md        one screen: purpose, use it when, not when, example
│   │   ├── API.txt          snapshot of every public name and signature
│   │   ├── CHANGELOG.md     what changed for users of this package
│   │   ├── pyproject.toml   distribution aloy-structures, maturin backend
│   │   ├── Cargo.toml       binding crate (PyO3)
│   │   ├── src/             bindings only: type conversion and errors
│   │   ├── core/            crate aloy-structures-core: pure Rust, no PyO3
│   │   ├── python/aloy/structures/
│   │   │                    __init__.py, _core.pyi, py.typed
│   │   ├── tests/           pytest and hypothesis
│   │   └── benches/         benchmarks against the named baseline
│   ├── geometry/
│   ├── polling/
│   ├── graphs/
│   └── concurrency/
├── crates/aloy/         the aloy crate on crates.io: re-exports the published cores
├── bundle/              the aloy distribution on PyPI: installs every released package
├── planning/            milestones, roadmaps, branch plans, decisions
├── docs/                design.md, one design page per package, and sources.md
├── tools/               the scripts behind the just recipes, and the package template
├── .claude/             skills, sub-agents and hooks
└── .github/             CI workflow, issue forms, pull request template
```

- **One lockfile.** The root is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces)
  with `packages/*` as members, and `just test graphs` runs one member's
  tests.
- **Shared `aloy.` prefix.** Each package's Python code sits in
  `python/aloy/<area>/`, and no `python/aloy/__init__.py` exists, as
  Packaging requires.
- **Private compiled module.** maturin's `module-name` setting puts each
  extension at `aloy.<area>._core`. Users import only from `aloy.<area>`.

## Tooling, testing and release

| Concern | Choice |
| --- | --- |
| Free-threaded testing | The full suite runs on free-threaded 3.14 and 3.15, plus a multi-threaded stress test for each type. A failure there blocks a merge |
| Lint and types | `ruff`, `cargo fmt`, `clippy` with warnings denied, mypy in strict mode, and stubtest against the compiled modules |
| Rust tests | Unit tests and `proptest` in each core crate |
| Python tests | `pytest` and `hypothesis`; each structure is checked against a simple pure-Python model of itself |
| Benchmarks | `criterion` in the core crate; a Python benchmark against the named baseline, with results in the package's `benches/README.md`, summarised in its README |
| CI | Every pull request runs every package's jobs, on Linux, macOS and Windows |
| Versions | Each package versioned on its own, 0.x until its API settles, tagged like `structures-v0.1.0`, and the bundle like `aloy-v0.3.0` |
| Bundle version | The `aloy` bundle is versioned on its own, from 0.3.0, and depends on a compatible range of each package. It takes a minor bump when a package makes a minor release or a new package joins, and needs no release for package patches. The root README carries a table of which package versions each bundle version installs |
| Publishing | CI publishes to PyPI and crates.io by trusted publishing. Once the maintainer approves the run, a merge to `main` releases each version that is not tagged yet: a package's or the bundle's when its changelog has a dated section for it, and a publishable crate's. A package is released only whole, with each of its wheel kinds for each of the seven platforms, which count Linux twice, on glibc and on musl, and the run stops before the approval otherwise. CI tags each release and writes its GitHub release from the changelog. A core crate goes to crates.io once its package has an API, its first version by hand, since crates.io trusts a workflow only for a crate it has, versioned apart from the package and tagged like `rust-aloy-structures-core-v0.1.0`. The `aloy` crate re-exports each published core as `aloy::<area>`, behind a feature of that name, and takes a minor bump when a core does |

The links behind this page and the package pages are in
[sources.md](sources.md).
