---
name: add-item
description: Add a data structure, algorithm or tool to a package, through every layer. Use when implementing a new public class or function in aloy, or when asked whether something belongs in a package.
---

# Add an item to a package

Work through the layers in order. `docs/design.md` has the rules each
layer follows.

1. **Admission.** Answer the four tests of `docs/design.md` in the branch
   plan: who uses it, what already exists, why Rust, and why this package.
   Name the baseline it must beat (a standard-library module or the
   dominant package). If it fails a test, stop and tell the developer.

2. **Core crate** (`packages/<area>/core/`). Implement it over plain Rust
   types and integer ids, with doc comments, unit tests, and a property
   test against a simple model. No PyO3 here.

3. **Benchmark.** Add a Criterion benchmark in `core/benches/` and a Python
   benchmark in `packages/<area>/benches/` that runs the item and its
   baseline on the same realistic workload, at more than one size. Run
   `just bench <area>` on a quiet machine. Under 2x faster: write it in
   Python or drop it, and say which.

4. **Binding** (`packages/<area>/src/`). Expose a class that takes `&self`
   and locks inside Rust. Intern hashable Python objects to ids at the
   boundary. Give every per-item method a bulk form. Release the
   interpreter around calls that can run long. Map each Rust error to a
   subclass of a built-in exception whose message says what was received,
   what is valid and how to fix it.

5. **Python layer** (`packages/<area>/python/aloy/<area>/`). Export the name
   and add it to `__all__`. Update `_core.pyi`. Write the docstring: a
   one-line summary, when to use it, a runnable example, the complexity of
   each operation, and whether it can be shared between threads. Implement
   the matching `collections.abc` protocol.

6. **Tests** (`packages/<area>/tests/`). Cover behaviour, each failure path
   with its message text, pickling, copying, equality and a `repr` that
   rebuilds the value, a hypothesis test against a pure-Python model,
   and a multi-threaded stress test, which CI runs on free-threaded
   Python.

7. **First-use task.** Add a small task to
   `packages/<area>/tests/agent_tasks.md`: a problem statement that does
   not name the item, and how to check an answer. The `first-use-tester`
   agent solves it from the installed wheel alone.

8. **Records.** Add the item to the package README under **Use it when**.
   Run `just api-update`, read the diff, and add the changelog entry. Then
   `just check`.

Put the benchmark figures, with the baseline, the workload and the
machine, in the pull request's description.
