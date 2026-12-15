---
name: release
description: Release a version of one package once its milestone's goals are settled. Check the goals, run the first-use tester, finalise the changelog, bump the version and close the milestone. Use when asked to release, cut, ship or bump a package, or when just status says a milestone is ready.
---

# Release a package

1. **Check it is ready.** Every goal of the package's milestone is *Done*,
   *Deferred* or *Dropped*, each of the last two with a reason. `main` is
   green. Work on a branch named `chore/release-<area>-<version>`.

2. **Test first use.** Run `just wheels`, then start the `first-use-tester`
   agent as a fresh sub-agent, giving it the area and the wheel folder,
   `target/wheels`. Report its first-attempt pass rate to the developer.
   Fix a docstring, stub or error message that misled it; open a GitHub
   issue for anything larger. The developer decides whether a failure
   blocks the release.

3. **Choose the version** with the developer. While a package is 0.x, a
   change that can break a user is a minor bump, and anything else a
   patch. Set it in `packages/<area>/Cargo.toml` and
   `packages/<area>/core/Cargo.toml`, which must agree, and in the
   binding's dependency on the core. Run `cargo check` to update
   `Cargo.lock`.

4. **Close the changelog.** In `packages/<area>/CHANGELOG.md`, rename
   **Unreleased** to `## <version> - <YYYY-MM-DD>` and add an empty
   **Unreleased** above it. A released section is never edited again.

5. **Close the milestone.** Fill in its **Outcome**, set **Status** to
   `Released <date>`, update its row in `planning/README.md`, and set the
   next milestone to *Open*.

6. **Update the bundle.** The `aloy` distribution installs every package.
   It takes a minor bump when a package makes a minor release or a new
   package joins, and needs no release for a patch. Update its
   dependency ranges and the compatibility table in the root `README.md`.

7. **Open the pull request** with the `finish-branch` skill, titled
   `chore(<area>): release <version>`.

8. **Tag.** After the merge, the developer tags `main` as
   `<area>-v<version>` and pushes the tag. The release workflow builds the
   wheels and publishes to PyPI. Do not tag or publish unless the
   developer asks.
