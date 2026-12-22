"""Check the repository's own rules: the ones a tool can enforce.

    just rules                              # the checks that need no git base
    python tools/rules.py --ci --base origin/main --pr-title "feat: ..."

Each check is here because it must hold every time. Writing it in
AGENTS.md instead would spend words on something an agent can forget.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Word limits. The total covers every file an agent is told to follow.
AGENTS_WORDS = 800
SKILL_WORDS = 500
AGENT_WORDS = 500
PLAN_WORDS = 300
TOTAL_WORDS = 5000

README_SECTIONS = ["## Use it when", "## Not when", "## Install", "## Example"]
README_LINES = 60

TITLE = re.compile(
    r"(feat|fix|perf|refactor|docs|test|build|ci|chore)"
    r"(\([a-z0-9-]+\))?: [a-z0-9`].*[^.]"
)
TITLE_LENGTH = 72


def words(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").split())


def name(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def check_budgets() -> list[str]:
    problems = []
    limits = [(ROOT / "AGENTS.md", AGENTS_WORDS)]
    limits += [(p, SKILL_WORDS) for p in ROOT.glob(".claude/skills/*/SKILL.md")]
    limits += [(p, AGENT_WORDS) for p in ROOT.glob(".claude/agents/*.md")]
    total = 0
    for path, limit in limits:
        count = words(path)
        total += count
        if count > limit:
            problems.append(f"{name(path)} has {count} words; the limit is {limit}")
    if total > TOTAL_WORDS:
        problems.append(
            f"AGENTS.md, the skills and the agents total {total} words; "
            f"the limit is {TOTAL_WORDS}"
        )
    for path in ROOT.glob("planning/plans/**/*.md"):
        if path.name != "TEMPLATE.md" and words(path) > PLAN_WORDS:
            problems.append(
                f"{name(path)} has {words(path)} words; the limit is {PLAN_WORDS}"
            )
    return problems


def check_packages() -> list[str]:
    problems = []
    for package in sorted(p.parent for p in ROOT.glob("packages/*/pyproject.toml")):
        readme = package / "README.md"
        text = readme.read_text(encoding="utf-8")
        for section in README_SECTIONS:
            if section not in text.splitlines():
                problems.append(f"{name(readme)} has no '{section}' section")
        if len(text.splitlines()) > README_LINES:
            problems.append(
                f"{name(readme)} is over {README_LINES} lines; it must fit one screen"
            )
        if "TODO" in text:
            problems.append(f"{name(readme)} still has a TODO")
        for required in ("API.txt", "CHANGELOG.md"):
            if not (package / required).is_file():
                problems.append(f"{name(package)} has no {required}")
    for init in ROOT.glob("packages/*/python/aloy/__init__.py"):
        problems.append(
            f"{name(init)} must not exist: aloy is a namespace shared by every "
            "package, and an __init__.py there hides the others"
        )
    return problems


def root_licences() -> dict[str, bytes]:
    return {
        licence: (ROOT / licence).read_bytes()
        for licence in ("LICENSE-MIT", "LICENSE-APACHE")
    }


def check_distributions() -> list[str]:
    """Check that every distribution bound for PyPI ships both licence texts."""
    problems = []
    licences = root_licences()
    packages = sorted(ROOT.glob("packages/*/pyproject.toml"))
    for project in [*packages, ROOT / "bundle" / "pyproject.toml"]:
        folder = project.parent
        settings = tomllib.loads(project.read_text(encoding="utf-8"))["project"]
        # A build backend cannot reach above the folder of its pyproject.toml.
        for licence, text in licences.items():
            copy = folder / licence
            if not copy.is_file() or copy.read_bytes() != text:
                problems.append(
                    f"{name(folder)} goes to PyPI, so it needs an exact copy "
                    f"of the root {licence}; copy it there"
                )
            elif licence not in settings.get("license-files", []):
                problems.append(f"{name(project)} must list {licence} in license-files")
    return problems


def check_crates() -> list[str]:
    """Check that every crate bound for crates.io can be published as it is."""
    problems = []
    licences = root_licences()
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    minimum = f"Rust {workspace['workspace']['package']['rust-version']} or later"
    for manifest in sorted(
        [*ROOT.glob("packages/*/core/Cargo.toml"), *ROOT.glob("crates/*/Cargo.toml")]
    ):
        crate = manifest.parent
        package = tomllib.loads(manifest.read_text(encoding="utf-8"))["package"]
        if package.get("publish", True) is False:
            continue
        # cargo leaves a missing licence out of the package without a word.
        for licence, text in licences.items():
            copy = crate / licence
            if not copy.is_file() or copy.read_bytes() != text:
                problems.append(
                    f"{name(crate)} goes to crates.io, so it needs an exact copy "
                    f"of the root {licence}; copy it there"
                )
            elif licence not in package.get("include", [licence]):
                problems.append(f"{name(manifest)} must list {licence} in include")
        for key in ("description", "readme", "keywords", "categories"):
            if key not in package:
                problems.append(f"{name(manifest)} goes to crates.io and has no {key}")
        # crates.io shows the README beside the manifest's rust-version.
        readme = crate / package.get("readme", "README.md")
        if readme.is_file() and minimum not in " ".join(
            readme.read_text(encoding="utf-8").split()
        ):
            problems.append(
                f"{name(readme)} must say '{minimum}', as rust-version in "
                "Cargo.toml does"
            )
    return problems


def check_plans() -> list[str]:
    plans = [
        path
        for path in ROOT.glob("planning/plans/**/*.md")
        if path.name != "TEMPLATE.md"
    ]
    return [
        f"{name(path)} must be deleted before the pull request opens "
        "(its content moves to the description)"
        for path in plans
    ]


def diff(base: str, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "diff", f"{base}...HEAD", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.exit(f"cannot compare with {base}: {result.stderr.strip()}")
    return result.stdout


def changed_files(base: str) -> set[str]:
    return set(diff(base, "--name-only").split())


def changed_classes(api_diff: str) -> set[str] | None:
    """Name the classes an API snapshot's diff changes.

    None means a changed line is outside every class, such as a module-level
    name.
    """
    classes: set[str] = set()
    current: str | None = None
    hunk = False
    for line in api_diff.splitlines():
        if line.startswith("@@"):
            hunk = True
            continue
        if not hunk or line[:1] not in (" ", "+", "-"):
            continue
        text = line[1:]
        if text.startswith("class "):
            current = text.removeprefix("class ").split("(")[0].rsplit(".")[-1]
        elif not text.startswith(" "):
            current = None
        if line[0] != " ":
            if current is None:
                return None
            classes.add(current)
    return classes


def unreleased_additions(changelog: Path) -> set[str]:
    """Read the names a changelog lists under Unreleased, Added."""
    names = set()
    release = section = ""
    for line in changelog.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            release, section = line, ""
        elif line.startswith("### "):
            section = line
        elif release == "## Unreleased" and section == "### Added":
            match = re.match(r"- `(\w+)`", line)
            if match:
                names.add(match[1])
    return names


def check_changelogs(base: str) -> list[str]:
    changed = changed_files(base)
    problems = []
    for path in sorted(changed):
        match = re.fullmatch(r"packages/([^/]+)/API\.txt", path)
        if not match or f"packages/{match[1]}/CHANGELOG.md" in changed:
            continue
        # A class not yet released has no users to tell: its Added line
        # covers every change to it until the release.
        classes = changed_classes(diff(base, "--unified=1000000", "--", path))
        changelog = ROOT / "packages" / match[1] / "CHANGELOG.md"
        if classes is not None and classes <= unreleased_additions(changelog):
            continue
        problems.append(
            f"{path} changed, so packages/{match[1]}/CHANGELOG.md needs an "
            "entry under Unreleased saying what changed for users; a change "
            "only to classes listed under Unreleased, Added needs none"
        )
    return problems


def check_title(title: str) -> list[str]:
    if not TITLE.fullmatch(title):
        return [
            f"pull request title {title!r} must read '<type>(<package>): <summary>', "
            "with a lowercase summary and no full stop, such as "
            "'feat(structures): add DisjointSet'"
        ]
    if len(title) > TITLE_LENGTH:
        return [f"pull request title is over {TITLE_LENGTH} characters"]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ci", action="store_true", help="also refuse leftover plans")
    parser.add_argument("--base", help="git revision to compare changelogs against")
    parser.add_argument("--pr-title", help="pull request title to check")
    arguments = parser.parse_args()

    problems = check_budgets() + check_packages() + check_distributions()
    problems += check_crates()
    if arguments.ci:
        problems += check_plans()
    if arguments.base:
        problems += check_changelogs(arguments.base)
    if arguments.pr_title is not None:
        problems += check_title(arguments.pr_title)

    for problem in problems:
        print(f"rules: {problem}")
    if problems:
        sys.exit(1)
    print("rules: all checks pass")


if __name__ == "__main__":
    main()
