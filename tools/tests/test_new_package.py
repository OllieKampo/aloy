"""A new package starts with what the rules ask of every package."""

import re
import tomllib
from pathlib import Path

import msrv
import new_package
import pytest

LICENCES = ("LICENSE-MIT", "LICENSE-APACHE")


def test_new_package_carries_both_licences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for licence in LICENCES:
        text = (new_package.ROOT / licence).read_bytes()
        (tmp_path / licence).write_bytes(text)
    monkeypatch.setattr(new_package, "ROOT", tmp_path)
    package = new_package.create("scratch", "A package made by a test.")
    project = tomllib.loads((package / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["license-files"] == list(LICENCES)
    for licence in LICENCES:
        assert (package / licence).read_bytes() == (tmp_path / licence).read_bytes()


def test_declared_rust_version_is_read_from_the_workspace() -> None:
    assert re.fullmatch(r"1\.\d+(\.\d+)?", msrv.declared())
