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

3. **Choose the versions** with the developer. While a package is 0.x, a
   change that can break a user is a minor bump, and anything else a
   patch. Set the package's in `packages/<area>/Cargo.toml`. The core
   crate is versioned on its own: if `core/src` changed since the tag
   `rust-aloy-<area>-core-v<version>`, bump `core/Cargo.toml` by the same
   rule, judged for Rust callers, and the binding's dependency on it. A
   core still `publish = false` drops that line. crates.io trusts a
   workflow only for a crate it has, so after the merge and before
   approving the run, the developer publishes its first version by hand
   and sets up its trusted publisher. Run `cargo check` to update
   `Cargo.lock`.

4. **Close the changelog.** In `packages/<area>/CHANGELOG.md`, rename
   **Unreleased** to `## <version> - <YYYY-MM-DD>` and add an empty
   **Unreleased** above it. A released section is never edited again.
   The dated section releases the version on merge.

5. **Close the milestone.** Fill in its **Outcome**, set **Status** to
   `Released <date>`, update its row in `planning/README.md`, and set the
   next milestone to *Open*.

6. **Update the bundle.** The `aloy` distribution installs every package.
   It takes a minor bump when a package makes a minor release or a new
   package joins, and needs no release for a patch. Update the version
   and ranges in `bundle/pyproject.toml`, close `bundle/CHANGELOG.md` as
   in step 4, and update the compatibility table and the package's
   status in the root `README.md`.
   The `aloy` crate in `crates/aloy/` follows the same rule for the cores:
   a core published for the first time joins it as a feature.

7. **Open the pull request** with the `finish-branch` skill, titled
   `chore(<area>): release <version>`. Its description lists what
   `just release-plan` prints, which must be exactly the releases meant.

8. **Publish.** The merge starts the release workflow. It builds and
   tests every wheel, stops unless every platform's are there, waits
   for the developer to approve the `release` environment, publishes
   each due version, tags it and writes its GitHub release. If a job
   fails or gets no runner, rerun the failed jobs: what was published
   is skipped. Never tag or publish by hand unless the developer asks.
