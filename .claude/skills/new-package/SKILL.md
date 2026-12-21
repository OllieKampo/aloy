---
name: new-package
description: Start a new aloy package from the template and wire it into the repository. Use when a milestone opens a package that does not exist yet, or when asked to add or scaffold a package.
---

# Start a new package

A package is added only when `planning/decisions.md` or an agreed plan says
so. If neither does, ask the developer first.

1. **Agree the name and purpose.** The area is one lowercase word, such as
   `graphs`. It becomes the distribution `aloy-<area>`, the import
   `aloy.<area>` and two crates. The purpose is one sentence. Never
   pick an area that is also a standard-library module, such as
   `collections`: `from aloy import <area>` would hide that module.

2. **Create it.**

   ```sh
   just new-package <area> "<purpose>"
   ```

   This copies `tools/template/` to `packages/<area>/`. Both workspaces and
   every CI job find packages by folder, so nothing else needs wiring.

3. **Fill in the README.** Replace each `TODO` in
   `packages/<area>/README.md`: when to use the package, and when not to,
   naming what to use instead. `just rules` refuses a README with a `TODO`.

4. **Check it.**

   ```sh
   just setup
   just check
   just wheels
   ```

   `just wheels` proves the new package installs beside the others on
   every supported interpreter.

5. **Plan it.** Copy `planning/milestones/TEMPLATE.md` to
   `planning/milestones/<area>-0.1.md`, fill in its goals with the
   developer, and add its row to `planning/README.md`.

6. **List it.** Add a row to the package table in the root `README.md` and
   a line to `llms.txt`.

7. **Commit** as `feat(<area>): add the package skeleton`.

Tell the developer that the first release of a new distribution needs a
trusted publisher for `aloy-<area>` on PyPI, naming the workflow
`release.yml` and the environment `release`. A core's first version
goes to crates.io by hand, and then needs the same publisher there.
Only they can do these.
