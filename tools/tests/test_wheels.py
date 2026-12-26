"""A wheel or an sdist without both licence texts must be named.

Both licences ask that their text goes with every copy of the code, and
aloy-structures 0.1.0 reached PyPI without it. So must a glibc wheel that
does not load the system's unwinder, which crashed programs on Python 3.12.
These tests write small archives shaped as maturin and hatchling write
theirs.
"""

import io
import tarfile
import zipfile
from pathlib import Path

import pytest
import wheels

TEXTS = {licence: (wheels.ROOT / licence).read_bytes() for licence in wheels.LICENCES}


def write_wheel(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as wheel:
        for name, text in files.items():
            wheel.writestr(name, text)
    return path


def write_sdist(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as sdist:
        for name, text in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(text)
            sdist.addfile(member, io.BytesIO(text))
    return path


def test_wheel_with_both_texts_lacks_nothing(tmp_path: Path) -> None:
    folder = "aloy_structures-0.1.1.dist-info/licenses"
    files = {f"{folder}/{licence}": text for licence, text in TEXTS.items()}
    name = "aloy_structures-0.1.1-cp312-abi3-musllinux_1_2_x86_64.whl"
    assert wheels.unlicensed(write_wheel(tmp_path / name, files)) == []


def test_sdist_with_both_texts_lacks_nothing(tmp_path: Path) -> None:
    files = {f"aloy-0.3.1/{licence}": text for licence, text in TEXTS.items()}
    assert wheels.unlicensed(write_sdist(tmp_path / "aloy-0.3.1.tar.gz", files)) == []


@pytest.mark.parametrize("missing", wheels.LICENCES)
def test_wheel_without_a_text_names_it(tmp_path: Path, missing: str) -> None:
    folder = "aloy-0.3.1.dist-info/licenses"
    files = {f"{folder}/{licence}": TEXTS[licence] for licence in TEXTS}
    del files[f"{folder}/{missing}"]
    wheel = write_wheel(tmp_path / "aloy-0.3.1-py3-none-any.whl", files)
    assert wheels.unlicensed(wheel) == [missing]


def test_text_outside_the_licenses_folder_does_not_count(tmp_path: Path) -> None:
    # Where the 0.1.0 sdist had them: in the core crate's folder only.
    core = "aloy_structures-0.1.0/packages/structures/core"
    files = {f"{core}/{licence}": text for licence, text in TEXTS.items()}
    sdist = write_sdist(tmp_path / "aloy_structures-0.1.0.tar.gz", files)
    assert wheels.unlicensed(sdist) == list(wheels.LICENCES)
    files = {f"aloy/structures/{licence}": text for licence, text in TEXTS.items()}
    name = "aloy_structures-0.1.0-cp312-abi3-win_amd64.whl"
    assert wheels.unlicensed(write_wheel(tmp_path / name, files)) == list(
        wheels.LICENCES
    )


def test_changed_text_does_not_count(tmp_path: Path) -> None:
    files = {f"aloy-0.3.1/{licence}": text for licence, text in TEXTS.items()}
    files["aloy-0.3.1/LICENSE-MIT"] = b"MIT"
    sdist = write_sdist(tmp_path / "aloy-0.3.1.tar.gz", files)
    assert wheels.unlicensed(sdist) == ["LICENSE-MIT"]


@pytest.mark.parametrize(
    ("module", "platform", "lacks"),
    [
        (b"\x7fELF libgcc_s.so.1 libc.so.6", "manylinux_2_28_x86_64", False),
        (b"\x7fELF libc.so.6", "manylinux_2_28_x86_64", True),
        (b"\x7fELF libc.so", "musllinux_1_2_x86_64", False),
    ],
)
def test_glibc_wheel_without_the_systems_unwinder_is_named(
    tmp_path: Path, module: bytes, platform: str, lacks: bool
) -> None:
    name = f"aloy_structures-0.1.1-cp312-abi3-{platform}.whl"
    wheel = write_wheel(tmp_path / name, {"aloy/structures/_core.abi3.so": module})
    assert wheels.lacks_unwinder(wheel) is lacks
