"""The rules that keep what is published true to what the repository says.

Each test writes a small repository, with one package, the bundle and one
crate, breaks one thing in it, and reads the problem the rules report.
"""

from pathlib import Path

import pytest
import rules

LICENCES = ("LICENSE-MIT", "LICENSE-APACHE")
PROJECT = '[project]\nname = "aloy-{name}"\nlicense-files = {listed}\n'
CRATE = """\
[package]
name = "aloy-one-core"
description = "One."
readme = "README.md"
keywords = ["one"]
categories = ["algorithms"]
"""


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write a repository that breaks no rule, and point the rules at it."""
    for name in ["", "packages/one", "bundle", "packages/one/core"]:
        folder = tmp_path / name
        folder.mkdir(parents=True, exist_ok=True)
        for licence in LICENCES:
            (folder / licence).write_text(f"the text of {licence}\n", encoding="utf-8")
    for name in ["packages/one", "bundle"]:
        project = PROJECT.format(name=Path(name).name, listed=list(LICENCES))
        (tmp_path / name / "pyproject.toml").write_text(project, encoding="utf-8")
    workspace = '[workspace.package]\nrust-version = "1.88"\n'
    (tmp_path / "Cargo.toml").write_text(workspace, encoding="utf-8")
    core = tmp_path / "packages/one/core"
    (core / "Cargo.toml").write_text(CRATE, encoding="utf-8")
    # Wrapped as a README wraps it.
    (core / "README.md").write_text("Needs Rust 1.88\nor later.\n", encoding="utf-8")
    monkeypatch.setattr(rules, "ROOT", tmp_path)
    return tmp_path


def test_whole_repository_breaks_no_rule(root: Path) -> None:
    assert rules.check_distributions() == []
    assert rules.check_crates() == []


@pytest.mark.parametrize("folder", ["packages/one", "bundle"])
def test_distribution_without_a_licence_copy_is_named(root: Path, folder: str) -> None:
    (root / folder / "LICENSE-MIT").unlink()
    assert rules.check_distributions() == [
        f"{folder} goes to PyPI, so it needs an exact copy of the root "
        "LICENSE-MIT; copy it there"
    ]


def test_licence_copy_that_differs_from_the_root_is_named(root: Path) -> None:
    (root / "bundle" / "LICENSE-APACHE").write_text("another text\n", encoding="utf-8")
    assert rules.check_distributions() == [
        "bundle goes to PyPI, so it needs an exact copy of the root "
        "LICENSE-APACHE; copy it there"
    ]


def test_licence_left_out_of_license_files_is_named(root: Path) -> None:
    project = root / "packages/one/pyproject.toml"
    listed = PROJECT.format(name="one", listed=["LICENSE-MIT"])
    project.write_text(listed, encoding="utf-8")
    assert rules.check_distributions() == [
        "packages/one/pyproject.toml must list LICENSE-APACHE in license-files"
    ]


def test_crate_readme_must_name_the_declared_rust_version(root: Path) -> None:
    readme = root / "packages/one/core/README.md"
    readme.write_text("Needs Rust 1.85 or later.\n", encoding="utf-8")
    assert rules.check_crates() == [
        "packages/one/core/README.md must say 'Rust 1.88 or later', as "
        "rust-version in Cargo.toml does"
    ]


def test_unpublished_crate_needs_no_rust_version_in_its_readme(root: Path) -> None:
    core = root / "packages/one/core"
    (core / "Cargo.toml").write_text(CRATE + "publish = false\n", encoding="utf-8")
    (core / "README.md").write_text("Nothing yet.\n", encoding="utf-8")
    assert rules.check_crates() == []
