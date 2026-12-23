"""Find what a merge to main releases, then publish it and write its notes.

    just release-plan    # what a merge of this commit would release

A package or the bundle is due when its changelog has a dated section for
its version, `## 0.1.0 - 2026-12-21`, and `<area>-v<version>` (`aloy-v`
for the bundle) is not tagged yet. A crate bound for crates.io is due
when `rust-<crate>-v<version>` is not tagged yet. The release workflow,
.github/workflows/release.yml, runs the subcommands in this order:

    plan            say what is due
    stage           copy the files PyPI takes into dist/packages and dist/bundle,
                    refusing a compiled package that lacks a wheel for any
                    platform, and a pure-Python one that lacks its only wheel
    publish-crates  publish each due crate not on crates.io yet, cores first
    github          tag each release and write its GitHub release

Every subcommand works the plan out again from the tags, so a rerun after
a failure skips whatever was finished. With --dry-run, each takes
everything that could be released and changes nothing, so that a pull
request exercises them all.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wheels import BUNDLE, PURE_WHEEL, ROOT, WHEEL_KINDS, bundle_areas, is_pure

# The platforms a compiled package is released for: each runner in the matrix of the
# release workflow's wheels job, with the system and the machine in the tags
# of the wheels it builds. A Linux runner builds for glibc and for musl, as
# tools/wheels.py says. Staging refuses a package that lacks a wheel for any
# of them, and tools/tests checks this list against the matrix.
PLATFORMS = {
    "ubuntu-latest": [("manylinux", "x86_64"), ("musllinux", "x86_64")],
    "ubuntu-24.04-arm": [("manylinux", "aarch64"), ("musllinux", "aarch64")],
    "macos-latest": [("macosx", "arm64")],
    "macos-15-intel": [("macosx", "x86_64")],
    "windows-latest": [("win", "amd64")],
}
# Every runner builds and tests the wheel of a package with no compiled code.
# The files are all alike, so the release takes this one's, with the sdists.
PURE_RUNNER = "ubuntu-latest"


@dataclass(frozen=True)
class Release:
    """One version of a package, the bundle or a crate."""

    kind: str  # "package", "bundle" or "crate"
    name: str  # its name on PyPI or crates.io
    version: str
    folder: Path

    @property
    def area(self) -> str:
        """Name a package by its area, as its tag and folder do."""
        return self.name.removeprefix("aloy-")

    @property
    def tag(self) -> str:
        """Name the tag that marks this version as released."""
        if self.kind == "crate":
            return f"rust-{self.name}-v{self.version}"
        return f"{self.area}-v{self.version}"

    @property
    def registry(self) -> str:
        """Name the registry this goes to."""
        return "crates.io" if self.kind == "crate" else "PyPI"


def git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, encoding="utf-8"
    )
    if result.returncode != 0:
        sys.exit(f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def run(arguments: list[str], stdin: str | None = None) -> None:
    print("$", " ".join(arguments), flush=True)
    if subprocess.run(arguments, cwd=ROOT, input=stdin, text=True).returncode:
        sys.exit(f"{arguments[0]} failed")


def read_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def candidates() -> list[Release]:
    """List everything the repository can publish, in publishing order."""
    releases = []
    for project in sorted(ROOT.glob("packages/*/pyproject.toml")):
        if is_pure(project.parent):
            version = read_toml(project)["project"]["version"]
        else:
            # The binding crate's, as maturin reads it.
            version = read_toml(project.parent / "Cargo.toml")["package"]["version"]
        name = f"aloy-{project.parent.name}"
        releases.append(Release("package", name, version, project.parent))
    # The bundle follows the packages, so that it never names one that PyPI
    # does not have yet.
    bundle = read_toml(BUNDLE / "pyproject.toml")["project"]
    releases.append(Release("bundle", bundle["name"], bundle["version"], BUNDLE))
    # A core goes before the aloy crate, which depends on it.
    cores = sorted(ROOT.glob("packages/*/core/Cargo.toml"))
    for manifest in [*cores, *sorted(ROOT.glob("crates/*/Cargo.toml"))]:
        crate = read_toml(manifest)["package"]
        if crate.get("publish", True) is not False:
            releases.append(
                Release("crate", crate["name"], crate["version"], manifest.parent)
            )
    return releases


def changelog_section(release: Release) -> str | None:
    """Return the changelog's section for this version, or None if undated."""
    text = (release.folder / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = rf"^## {re.escape(release.version)} - \d{{4}}-\d{{2}}-\d{{2}}\n"
    match = re.search(heading + r"(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    return match[1].strip() if match else None


def tagged(pattern: str) -> list[str]:
    return git("tag", "--list", pattern, "--sort=-v:refname").splitlines()


def due(release: Release) -> bool:
    if tagged(release.tag):
        return False
    return release.kind == "crate" or changelog_section(release) is not None


def check_bundle(chosen: list[Release]) -> None:
    """Refuse a bundle that names a package version PyPI will not have.

    The bundle is tested with each package as it stands, so that version
    must be released already or released now.
    """
    if not any(release.kind == "bundle" for release in chosen):
        return
    releasing = {release.area for release in chosen if release.kind == "package"}
    versions = {r.area: r.version for r in candidates() if r.kind == "package"}
    for area in bundle_areas():
        if area not in versions:
            sys.exit(f"the bundle installs aloy-{area}, which is not a package here")
        version = versions[area]
        if area not in releasing and not tagged(f"{area}-v{version}"):
            sys.exit(
                f"the bundle is tested with aloy-{area} {version}, which is "
                "not on PyPI and not due now; date the section for "
                f"{version} in packages/{area}/CHANGELOG.md, or move the "
                "bundle's range back"
            )


def plan(dry_run: bool = False) -> list[Release]:
    releases = candidates()
    if dry_run:
        bundled = set(bundle_areas())
        return [r for r in releases if r.kind != "package" or r.area in bundled]
    chosen = [release for release in releases if due(release)]
    check_bundle(chosen)
    return chosen


def notes(release: Release) -> str:
    """Write a release's GitHub notes."""
    if release.kind == "crate":
        page = f"https://crates.io/crates/{release.name}/{release.version}"
        docs = f"https://docs.rs/{release.name}/{release.version}"
        lines = [f"On [crates.io]({page}), with its [documentation]({docs})."]
        previous = [t for t in tagged(f"rust-{release.name}-v*") if t != release.tag]
        if not previous:
            return "\n".join([*lines, "", "The first release."])
        folder = release.folder.relative_to(ROOT).as_posix()
        log = git("log", "--format=- %s", f"{previous[0]}..HEAD", "--", folder)
        changes = log or "- Nothing in the crate's own folder."
        return "\n".join([*lines, "", f"Changes since {previous[0]}:", "", changes])
    section = changelog_section(release) or "_No dated changelog section yet._"
    page = f"https://pypi.org/project/{release.name}/{release.version}/"
    install = f"pip install {release.name}=={release.version}"
    return f"{section}\n\nOn [PyPI]({page}):\n\n```sh\n{install}\n```"


def command_plan(arguments: argparse.Namespace) -> None:
    # A dry run still works out the real plan, so that a pull request shows
    # what its merge would release, and fails if that would fail.
    due_now = plan()
    chosen = plan(arguments.dry_run)
    packages = [release.area for release in chosen if release.kind == "package"]
    bundle = any(release.kind == "bundle" for release in chosen)
    crates = [release.name for release in chosen if release.kind == "crate"]
    # The bundle is tested with the packages it installs, so build those too.
    build = sorted({*packages, *(bundle_areas() if bundle else [])})
    outputs = {
        "packages": json.dumps(packages),
        "bundle": json.dumps(bundle),
        "crates": json.dumps(crates),
        "build-areas": " ".join(build),
    }

    commit = git("rev-parse", "--short", "HEAD")
    if not due_now:
        print(f"{commit} releases nothing: each version is tagged or undated")
    else:
        print(f"{commit} releases:")
        for release in due_now:
            label = f"{release.name} {release.version}"
            print(f"  {label:<30} to {release.registry:<10} tagged {release.tag}")
    if arguments.dry_run:
        names = ", ".join(f"{r.name} {r.version}" for r in chosen)
        print(f"the dry run builds and tests {names}")
    if not tagged("*"):
        print("no tags here, so everything looks due: run `git fetch --tags`")

    if arguments.github_output:
        with arguments.github_output.open("a", encoding="utf-8") as output:
            output.writelines(f"{key}={value}\n" for key, value in outputs.items())
    if arguments.summary:
        if arguments.dry_run:
            parts = ["# Dry run: nothing is published", ""]
            parts += ["What merging this commit would release:", ""]
        else:
            parts = ["# Releases", ""]
        if not due_now:
            parts += ["Nothing.", ""]
        for release in due_now:
            title = f"{release.name} {release.version} to {release.registry}"
            parts += [f"## {title}", "", notes(release), ""]
        with arguments.summary.open("a", encoding="utf-8") as summary:
            summary.write("\n".join(parts) + "\n")


def file_stem(release: Release) -> str:
    # Wheel and sdist names normalise the project name's hyphens.
    return f"{release.name.replace('-', '_')}-{release.version}"


def missing_wheels(wheels: list[Path]) -> list[str]:
    """Name each wheel that a package's wheels lack, and the runner it is from."""
    built = [
        (runner, system, machine)
        for runner, platforms in PLATFORMS.items()
        for system, machine in platforms
    ]
    found = set()
    for wheel in wheels:
        # aloy_structures-0.1.0-cp312-abi3-manylinux_2_28_x86_64.whl
        *_, python, abi, platform = wheel.stem.split("-")
        for _, system, machine in built:
            if platform.startswith(system) and platform.endswith(f"_{machine}"):
                found.add((f"{python}-{abi}", system, machine))
    return [
        f"{kind} for {system} {machine} from {runner}"
        for runner, system, machine in built
        for kind in WHEEL_KINDS.values()
        if (kind, system, machine) not in found
    ]


def check_whole(dist: Path, package: Release, why: str = "") -> None:
    """Refuse a package that lacks a wheel of any kind for any platform.

    A runner that never came leaves its platform out without failing
    anything else, and PyPI would take the release without it. A package
    with no compiled code has one wheel, which is the whole of it.
    """
    stem = file_stem(package)
    if is_pure(package.folder):
        found = (dist / f"{stem}-{PURE_WHEEL}.whl").is_file()
        missing = [] if found else [f"{PURE_WHEEL} from {PURE_RUNNER}"]
    else:
        missing = missing_wheels(sorted(dist.glob(f"{stem}-*.whl")))
    if missing:
        count = "1 wheel" if len(missing) == 1 else f"{len(missing)} wheels"
        sys.exit(
            f"{why}{stem} lacks {count}: {', '.join(missing)}; "
            "re-run the wheel jobs that did not finish"
        )


def command_stage(arguments: argparse.Namespace) -> None:
    packages = {r.area: r for r in candidates() if r.kind == "package"}
    files = []
    # Everything is checked before anything is copied.
    for release in plan(arguments.dry_run):
        if release.kind == "crate":
            continue
        stem = file_stem(release)
        wheels = sorted(arguments.dist.glob(f"{stem}-*.whl"))
        sdist = arguments.dist / f"{stem}.tar.gz"
        if not wheels or not sdist.is_file():
            sys.exit(f"{arguments.dist} lacks the wheels or the sdist of {stem}")
        if release.kind == "package":
            check_whole(arguments.dist, release)
        else:
            # The bundle's one wheel is built once. The wheel jobs test it
            # with the packages it installs, so a platform that lacks their
            # wheels is one the bundle was not tested on.
            for area in bundle_areas():
                if area not in packages:
                    sys.exit(f"the bundle installs aloy-{area}, not a package here")
                why = f"{stem} was not tested on every platform: "
                check_whole(arguments.dist, packages[area], why)
        files.append((release, [*wheels, sdist]))

    staged = {"packages": False, "bundle": False}
    for release, paths in files:
        kind = "bundle" if release.kind == "bundle" else "packages"
        folder = arguments.out / kind
        folder.mkdir(parents=True, exist_ok=True)
        for path in paths:
            shutil.copy2(path, folder)
        staged[kind] = True
        print(f"staged {release.name} {release.version}, wheels: {len(paths) - 1}")
    # A rerun stages only what was not released, so the uploads go by this.
    write_outputs(arguments.github_output, staged)


def on_crates_io(name: str, version: str) -> bool:
    name = name.lower()
    if len(name) <= 3:
        prefix = f"{len(name)}" + (f"/{name[0]}" if len(name) == 3 else "")
    else:
        prefix = f"{name[:2]}/{name[2:4]}"
    try:
        url = f"https://index.crates.io/{prefix}/{name}"
        with urllib.request.urlopen(url, timeout=60) as page:
            lines = page.read().decode("utf-8").splitlines()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise
    return any(json.loads(line)["vers"] == version for line in lines if line)


def command_publish_crates(arguments: argparse.Namespace) -> None:
    selection = []
    for release in plan(arguments.dry_run):
        if release.kind != "crate":
            continue
        # A crate's first version goes up by hand, since crates.io trusts a
        # workflow only for a crate it has; a rerun finds its own work.
        if on_crates_io(release.name, release.version):
            print(f"{release.name} {release.version} is on crates.io already")
        else:
            selection += ["-p", release.name]
    write_outputs(arguments.github_output, {"left": bool(selection)})
    if arguments.dry_run or arguments.github_output:
        print("would publish:", " ".join(selection[1::2]) or "nothing")
    elif selection:
        # One call publishes them in dependency order, each waiting for the
        # last to reach the index.
        run(["cargo", "publish", *selection])


def command_github(arguments: argparse.Namespace) -> None:
    commit = git("rev-parse", "HEAD")
    for release in plan(arguments.dry_run):
        title = f"{release.name} {release.version}"
        create = ["gh", "release", "create", release.tag, "--target", commit]
        create += ["--title", title, "--notes-file", "-"]
        # The repository's Latest release is then a Python one, not a crate.
        if release.kind == "crate":
            create.append("--latest=false")
        if arguments.dry_run:
            print("would run:", " ".join(create), "with notes:", notes(release), "")
        else:
            run(create, stdin=notes(release))


def write_outputs(path: Path | None, outputs: dict[str, bool]) -> None:
    if path:
        with path.open("a", encoding="utf-8") as output:
            output.writelines(f"{k}={json.dumps(v)}\n" for k, v in outputs.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--dry-run", action="store_true", help="take everything; change nothing"
    )
    common.add_argument("--github-output", type=Path, help="write job outputs here")

    command = commands.add_parser("plan", parents=[common], help="say what is due")
    command.add_argument("--summary", type=Path, help="write a Markdown summary here")
    command.set_defaults(handler=command_plan)

    command = commands.add_parser(
        "stage", parents=[common], help="copy the files PyPI takes"
    )
    command.add_argument("--dist", type=Path, default=ROOT / "target" / "wheels")
    command.add_argument("--out", type=Path, default=ROOT / "dist")
    command.set_defaults(handler=command_stage)

    command = commands.add_parser(
        "publish-crates",
        parents=[common],
        help="publish the due crates; with --github-output, only write `left`",
    )
    command.set_defaults(handler=command_publish_crates)

    command = commands.add_parser(
        "github", parents=[common], help="tag and write GitHub releases"
    )
    command.set_defaults(handler=command_github)

    arguments = parser.parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
