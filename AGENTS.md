# Working in this repository

Aloy is a family of small Python packages, with Rust where a benchmark
earns it. Each installs alone: `pip install aloy-graphs` gives
`import aloy.graphs`. It is built so that an AI agent picks the right tool
and uses it correctly first time.

Read [`docs/design.md`](docs/design.md) once. It holds the four tests an
item must pass to be added, the three layers of a package, and the rules
that make the library usable from its docstrings and stubs alone.

Each package's agreed design is in `docs/<area>.md`, with worked examples
and the reasons for each choice. Read it before changing that package.

## Commands

| Command | Does |
| --- | --- |
| `just setup` | Builds every package in editable mode |
| `just check` | Everything CI checks. A change is done when this passes |
| `just test graphs` | One package's Rust and Python tests |
| `just fmt` | Formats Rust and Python |
| `just api-update` | Rewrites `API.txt` after a public API change |
| `just wheels` | Builds every wheel kind and tests them together |
| `just status` | The branch, its plan and the open milestone |
| `just release-plan` | What merging this commit to `main` would release |

## Where things live

- `packages/<area>/core/`: pure Rust, no PyO3. Every algorithm and data
  structure lives here.
- `packages/<area>/src/`: the PyO3 binding. It converts arguments, maps
  errors and releases the interpreter. It holds no algorithms.
- `packages/<area>/python/aloy/<area>/`: the public Python API, its
  docstrings, and `_core.pyi`, the stubs for the compiled module.
- A package with no compiled code, such as `polling`, has no `core/`,
  `src/`, `Cargo.toml` or `_core.pyi`.
- `packages/<area>/tests/`: pytest and hypothesis.
- `packages/<area>/benches/` and `core/benches/`: races against rivals,
  run only by `just bench <area>`. `just jitter` times polling's scheduler.
- `packages/<area>/API.txt`: a snapshot of the public API.
- `crates/aloy/`: the `aloy` crate, which re-exports each published core.
- `bundle/`: the `aloy` distribution, which installs every released
  package.
- `planning/`: milestones, roadmaps, branch plans and decisions.
- `tools/`: the scripts behind the `just` recipes.

## Rules no tool checks

- Nothing relies on the GIL. A binding class takes `&self` and locks inside
  Rust. Its docstring says whether it can be shared between threads.
- Every public name is in `__all__`, is typed, and has a docstring with a
  runnable example and its complexity.
- An error is a subclass of a built-in exception. Its message says what was
  received, what is valid and how to fix it.
- Every type pickles, copies, compares and prints a `repr` that rebuilds
  it.
- No package depends on another, and none has a required dependency.
- Rust needs a benchmark: at least 2x faster than the best pure-Python
  alternative on a realistic workload. Otherwise write it in Python, or
  leave it out.
- Every behaviour change has a test, and tests are deterministic. Each data
  structure is also property-tested against a simple pure-Python model.
- Comments say why, not what.
- The changelog is for users. Refactors, tooling and tests never appear in
  it.

## Workflow

- Work on a milestone goal starts with the `plan-branch` skill. Write no
  code until the developer agrees the plan.
- A small fix needs no plan. Branch from an up-to-date `main` and go.
- Name branches `<type>/<short-name>`, such as `feat/disjoint-set`.
- A commit is one logical change that passes `just check`. On a branch
  with a plan, each commit point ticks its box and rewrites **Next step**
  in the same commit, so a new session can resume from the repository.
- Commit subjects and pull request titles are Conventional Commits:
  `<type>(<package>): <summary>`, with type `feat`, `fix`, `perf`,
  `refactor`, `docs`, `test`, `build`, `ci` or `chore`, a lowercase summary
  and no full stop.
- Never commit to `main`. Pull requests are squash-merged.
- Finish a branch with the `finish-branch` skill. Open the pull request
  only when the developer asks.
- Other procedures: `add-item` for a new data structure or algorithm,
  `new-package` for a new package, `release` for a release.
- A decision that constrains later work is one dated line in
  [`planning/decisions.md`](planning/decisions.md). Do not argue a recorded
  decision again: replace it with a new entry that says why.
- Bugs and proposals are GitHub issues, not files in the repository.

Follow a skill whether or not your tool loads skills: each is a short
Markdown file in `.claude/skills/<name>/SKILL.md`.
