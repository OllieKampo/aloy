# ![aloy: building blocks for Python and Rust](docs/images/banner.svg)

Data structures, algorithms and tools for common programming problems,
as small Python packages and Rust crates. Install only the parts you
need.

Aloy is designed to be easy for AI agents to use. Every public name
carries a runnable example, complete type stubs ship in each wheel, and
error messages say how to fix the problem.

> **Status: early.** `aloy-structures` 0.1 and `aloy-concurrency` 0.1 are on
> PyPI. `aloy-polling` is in development, and the others are skeletons so far.
> [The roadmap](planning/README.md) says what comes next.

## Packages

| Package | Import | For | Status |
| --- | --- | --- | --- |
| [`aloy-structures`](packages/structures/) | `aloy.structures` | Data structures the standard library lacks | Released: 0.1 |
| [`aloy-geometry`](packages/geometry/) | `aloy.geometry` | Vectors, rotations and shapes to measure and query | Skeleton |
| [`aloy-polling`](packages/polling/) | `aloy.polling` | A fresh local copy of remote state, with its age and status | In development |
| [`aloy-graphs`](packages/graphs/) | `aloy.graphs` | Shortest paths and structure, on grids, implicit graphs and stored graphs | Skeleton |
| [`aloy-concurrency`](packages/concurrency/) | `aloy.concurrency` | Channels with `select`, atomics and locks, for threads and asyncio | Released: 0.1 |

Each package installs alone and depends on nothing:

```sh
pip install aloy-structures
```

Python 3.12 or later, including free-threaded builds. The pure-Rust
cores are crates too: [`aloy`](crates/aloy/) re-exports each one, behind
one feature per area.

## The aloy bundle

`pip install aloy` installs every released package. Each version of the
[bundle](bundle/) installs these package versions:

| aloy | aloy-structures | aloy-concurrency |
| --- | --- | --- |
| 0.4 | 0.1 | 0.1 |
| 0.3 | 0.1 | |

## Developing

You need [Rust](https://rustup.rs), [uv](https://docs.astral.sh/uv/) and
[just](https://just.systems).

```sh
just setup    # build every package in editable mode
just check    # everything CI checks
```

[`AGENTS.md`](AGENTS.md) has the rules for working here, for people and
for AI agents alike. [`docs/design.md`](docs/design.md) explains what
belongs in aloy and how a package is built.
[`CONTRIBUTING.md`](CONTRIBUTING.md) says how to propose a change.

## Licence

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT](LICENSE-MIT), at your option. Unless you say otherwise, any
contribution you submit is licensed the same way, with no further terms.
