"""A release that lacks a wheel for any platform must never be staged.

GitHub can drop a wheel job that no runner took and leave the rest of the
run looking finished. These tests name the files a release holds, as the
release workflow's wheel jobs build them, and take some away.
"""

import argparse
import re
from pathlib import Path

import pytest
import release
from wheels import ROOT, WHEEL_KINDS, is_pure

# The platform tags of each runner's wheels, as its release job names them.
TAGS = {
    "ubuntu-latest": ["manylinux_2_28_x86_64", "musllinux_1_2_x86_64"],
    "ubuntu-24.04-arm": ["manylinux_2_28_aarch64", "musllinux_1_2_aarch64"],
    "macos-latest": ["macosx_11_0_arm64"],
    "macos-15-intel": ["macosx_10_12_x86_64"],
    "windows-latest": ["win_amd64"],
}
# Three wheel kinds for each of the seven platforms.
WHOLE = 21
PURE = "aloy_probe-0.1.0-py3-none-any.whl"


def wheel_names(stem: str, runners: list[str] | None = None) -> list[str]:
    return [
        f"{stem}-{kind}-{tag}.whl"
        for runner in (TAGS if runners is None else runners)
        for tag in TAGS[runner]
        for kind in WHEEL_KINDS.values()
    ]


def build(dist: Path, without: str = "") -> None:
    """Write every file of a dry run's releases, but those naming `without`."""
    dist.mkdir()
    for candidate in release.plan(dry_run=True):
        stem = release.file_stem(candidate)
        if candidate.kind == "bundle" or is_pure(candidate.folder):
            names = [f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"]
        elif candidate.kind == "package":
            names = [*wheel_names(stem), f"{stem}.tar.gz"]
        else:
            names = []
        for name in names:
            if not without or without not in name:
                (dist / name).touch()


def stage(folder: Path) -> None:
    # A dry run takes everything the repository can release and asks git nothing.
    arguments = argparse.Namespace(
        dry_run=True, dist=folder / "wheels", out=folder / "dist", github_output=None
    )
    release.command_stage(arguments)


def test_platforms_are_the_release_workflows_runners() -> None:
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    matrix = re.search(r"^ +os: \[(.+)\]$", workflow, re.MULTILINE)
    assert matrix is not None
    assert matrix[1].split(", ") == list(release.PLATFORMS) == list(TAGS)
    for runner, platforms in release.PLATFORMS.items():
        assert len(platforms) == len(TAGS[runner])
        for (system, machine), tag in zip(platforms, TAGS[runner], strict=True):
            assert tag.startswith(system) and tag.endswith(f"_{machine}")


def test_whole_set_of_wheels_lacks_nothing() -> None:
    wheels = [Path(name) for name in wheel_names("aloy_structures-0.1.0")]
    assert len(wheels) == WHOLE
    assert release.missing_wheels(wheels) == []


def test_wheels_with_two_platform_tags_count() -> None:
    old = "manylinux_2_17_x86_64.manylinux2014_x86_64"
    wheels = [Path(name) for name in wheel_names("aloy_structures-0.1.0")]
    wheels = [
        Path(wheel.name.replace("manylinux_2_28_x86_64", old)) for wheel in wheels
    ]
    assert release.missing_wheels(wheels) == []


@pytest.mark.parametrize("runner", list(TAGS))
def test_dropped_runner_is_named_with_each_wheel_it_owed(runner: str) -> None:
    others = [name for name in TAGS if name != runner]
    wheels = [Path(name) for name in wheel_names("aloy_structures-0.1.0", others)]
    assert release.missing_wheels(wheels) == [
        f"{kind} for {system} {machine} from {runner}"
        for system, machine in release.PLATFORMS[runner]
        for kind in ("cp312-abi3", "cp314-cp314t", "cp315-abi3.abi3t")
    ]


def test_one_missing_wheel_kind_is_named() -> None:
    wheels = [Path(name) for name in wheel_names("aloy_structures-0.1.0")]
    wheels = [wheel for wheel in wheels if "cp314t-win" not in wheel.name]
    assert release.missing_wheels(wheels) == [
        "cp314-cp314t for win amd64 from windows-latest"
    ]


def test_glibc_wheel_does_not_stand_for_the_musl_one() -> None:
    wheels = [Path(name) for name in wheel_names("aloy_structures-0.1.0")]
    wheels = [wheel for wheel in wheels if "musllinux_1_2_aarch64" not in wheel.name]
    assert release.missing_wheels(wheels) == [
        "cp312-abi3 for musllinux aarch64 from ubuntu-24.04-arm",
        "cp314-cp314t for musllinux aarch64 from ubuntu-24.04-arm",
        "cp315-abi3.abi3t for musllinux aarch64 from ubuntu-24.04-arm",
    ]


def test_wheel_for_both_kinds_of_mac_stands_for_neither() -> None:
    wheels = [
        Path(name.replace("macosx_11_0_arm64", "macosx_11_0_universal2"))
        for name in wheel_names("aloy_structures-0.1.0")
        if "macosx_10_12" not in name
    ]
    assert len(release.missing_wheels(wheels)) == 6


def test_stage_copies_a_whole_release(tmp_path: Path) -> None:
    build(tmp_path / "wheels")
    stage(tmp_path)
    packages = sorted(path.name for path in (tmp_path / "dist/packages").iterdir())
    bundle = sorted(path.name for path in (tmp_path / "dist/bundle").iterdir())
    released = [r for r in release.plan(dry_run=True) if r.kind == "package"]
    wheels = [name for name in packages if name.endswith(".whl")]
    pure = [r for r in released if is_pure(r.folder)]
    compiled = len(released) - len(pure)
    assert compiled and len(wheels) == WHOLE * compiled + len(pure)
    assert len(bundle) == 2
    built = sorted(path.name for path in (tmp_path / "wheels").iterdir())
    assert sorted([*packages, *bundle]) == built


@pytest.mark.parametrize(
    "tag", ["macosx_11_0_arm64", "cp314t-win_amd64", "musllinux_1_2_x86_64"]
)
def test_stage_refuses_a_release_that_lacks_a_wheel(tmp_path: Path, tag: str) -> None:
    build(tmp_path / "wheels", without=tag)
    with pytest.raises(SystemExit, match=r"lacks .* re-run the wheel jobs"):
        stage(tmp_path)
    assert not (tmp_path / "dist").exists()


def test_stage_refuses_a_bundle_not_tested_on_every_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build(tmp_path / "wheels", without="macosx_11_0_arm64")
    # Only the bundle is due: its packages were released before.
    bundle = [r for r in release.candidates() if r.kind == "bundle"]
    monkeypatch.setattr(release, "plan", lambda dry_run=False: bundle)
    with pytest.raises(SystemExit, match="was not tested on every platform"):
        stage(tmp_path)
    assert not (tmp_path / "dist").exists()


@pytest.fixture
def pure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> release.Release:
    """Make a package with no Cargo.toml the only thing a release takes."""
    folder = tmp_path / "packages" / "probe"
    folder.mkdir(parents=True)
    package = release.Release("package", "aloy-probe", "0.1.0", folder)
    monkeypatch.setattr(release, "plan", lambda dry_run=False: [package])
    (tmp_path / "wheels").mkdir()
    (tmp_path / "wheels" / "aloy_probe-0.1.0.tar.gz").touch()
    return package


def test_stage_takes_one_pure_wheel_as_a_whole_release(
    tmp_path: Path, pure: release.Release
) -> None:
    (tmp_path / "wheels" / PURE).touch()
    stage(tmp_path)
    staged = sorted(path.name for path in (tmp_path / "dist/packages").iterdir())
    assert staged == [PURE, "aloy_probe-0.1.0.tar.gz"]


@pytest.mark.parametrize(
    ("wheels", "message"),
    [
        ([], "lacks the wheels or the sdist"),
        (wheel_names("aloy_probe-0.1.0"), "lacks 1 wheel: py3-none-any from ubuntu-"),
    ],
    ids=["none", "compiled"],
)
def test_stage_refuses_a_pure_package_without_its_wheel(
    tmp_path: Path, pure: release.Release, wheels: list[str], message: str
) -> None:
    for name in wheels:
        (tmp_path / "wheels" / name).touch()
    with pytest.raises(SystemExit, match=message):
        stage(tmp_path)
    assert not (tmp_path / "dist").exists()


def test_stage_refuses_a_compiled_package_with_only_a_pure_wheel(
    tmp_path: Path, pure: release.Release
) -> None:
    (pure.folder / "Cargo.toml").touch()
    (tmp_path / "wheels" / PURE).touch()
    with pytest.raises(SystemExit, match="lacks 21 wheels"):
        stage(tmp_path)


def test_every_candidates_version_is_its_own() -> None:
    for candidate in release.candidates():
        if candidate.kind == "package" and is_pure(candidate.folder):
            project = release.read_toml(candidate.folder / "pyproject.toml")
            assert candidate.version == project["project"]["version"]


def test_release_workflow_uploads_a_pure_wheel_once() -> None:
    # Two artifacts with a file of one name would overwrite each other.
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "            !target/wheels/*-py3-none-any.whl\n" in workflow
    assert workflow.count("            target/wheels/*-py3-none-any.whl\n") == 1
