"""Build every wheel kind for every package, then prove they install together.

    just wheels

Three wheels cover every supported interpreter on one platform:

    built with    wheel tag    loads on
    3.12          abi3         GIL builds, 3.12 and later
    3.14t         cp314t       free-threaded 3.14
    3.15          abi3t        GIL and free-threaded builds, 3.15 and later

On Linux each is built twice, once for each C library a Linux system may
have: manylinux_2_28 for glibc, and musllinux_1_2 for musl, which Alpine
Linux uses. zig links them against those versions, whatever this machine
has, so they are the wheels a release publishes.

A package with no compiled code, one without a Cargo.toml, needs none of
that: it is built once, as a py3-none-any wheel that loads everywhere.

The script also builds the `aloy` bundle in bundle/, and refuses a wheel
or sdist that lacks either licence text. For each interpreter under test,
it makes a clean environment, installs every package and the bundle from
the built wheels only, and checks that they import side by side under the
shared aloy namespace. A bundle range that misses a package's version
fails here. On a free-threaded build it also checks that the import
leaves the GIL disabled. A musl wheel loads only where musl is the C
library, so on Linux the same test runs again inside an Alpine Linux
container, which takes Docker.

    just wheels --areas structures    # one package, and those the bundle installs
    just wheels --no-alpine           # on a Linux machine without Docker
"""

from __future__ import annotations

import argparse
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "bundle"
LINUX = sys.platform == "linux"
MATURIN = ["uvx", "--from", f"maturin{'[zig]' if LINUX else ''}>=1.14,<2", "maturin"]
# The Rust target of a musl build on this machine, x86_64 or aarch64.
MUSL = f"{platform.machine()}-unknown-linux-musl"
# What maturin is told for each platform this machine builds for. PyPI takes
# a Linux wheel only with a tag that names its C library and the oldest
# version it loads on, and a wheel linked on a newer one would not load there.
BUILDS = (
    [
        ["--zig", "--compatibility", "manylinux_2_28"],
        ["--zig", "--compatibility", "musllinux_1_2", "--target", MUSL],
    ]
    if LINUX
    else [[]]
)
# Alpine Linux with uv, which fetches a musl build of each interpreter.
ALPINE = "ghcr.io/astral-sh/uv:alpine"
# Exact copies of these two sit beside each pyproject.toml (tools/rules.py),
# and every wheel and sdist must carry them.
LICENCES = ("LICENSE-MIT", "LICENSE-APACHE")
# The interpreter each wheel kind is built with and the tags its file name
# carries, as in the table above. A release must hold each kind for each
# platform: tools/release.py checks the names.
WHEEL_KINDS = {
    "3.12": "cp312-abi3",
    "3.14t": "cp314-cp314t",
    "3.15": "cp315-abi3.abi3t",
}
BUILD_WITH = list(WHEEL_KINDS)
# The tags of the one wheel a package with no compiled code has.
PURE_WHEEL = "py3-none-any"
TEST_ON = ["3.12", "3.13", "3.14", "3.14t", "3.15", "3.15t"]

SMOKE = """
import importlib, sys, sysconfig
from importlib.metadata import distribution
import aloy
version, *areas = sys.argv[1:]
free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
running = "{}.{}".format(*sys.version_info) + "t" * free_threaded
assert running == version, f"asked for Python {version}, got {running}"
assert getattr(aloy, "__file__", None) is None, "aloy must be a namespace"
tags = set()
for area in areas:
    module = importlib.import_module(f"aloy.{area}")
    dist = distribution(f"aloy-{area}")
    assert module.__version__ == dist.version, area
    wheel = dist.read_text("WHEEL") or ""
    # cp312-abi3-musllinux_1_2_x86_64 is reported without its first part.
    tags.update(
        line.split(": ")[1].split("-", 1)[1]
        for line in wheel.splitlines()
        if line.startswith("Tag: ")
    )
if free_threaded:
    assert not sys._is_gil_enabled(), "an import re-enabled the GIL"
print(",".join(sorted(tags)))
"""


def run(arguments: list[str], cwd: Path = ROOT) -> str:
    # uv and maturin write UTF-8 everywhere; Windows would decode it as cp1252.
    result = subprocess.run(arguments, cwd=cwd, capture_output=True, encoding="utf-8")
    if result.returncode != 0:
        print("$", " ".join(arguments))
        print(result.stdout + result.stderr)
        sys.exit(result.returncode)
    return result.stdout


def interpreter(version: str) -> str:
    # A bare "3.14" also finds a free-threaded 3.14, so ask for the GIL.
    # uv accepts "+gil" when finding a Python, but not when installing one.
    request = version if version.endswith("t") else f"{version}+gil"
    find = ["uv", "python", "find", request]
    found = subprocess.run(find, capture_output=True, encoding="utf-8")
    if found.returncode != 0:
        run(["uv", "python", "install", version])
        return run(find).strip()
    return found.stdout.strip()


def bundle_areas() -> list[str]:
    """Name the packages the bundle installs, from its dependencies."""
    text = (BUNDLE / "pyproject.toml").read_text(encoding="utf-8")
    requirements = tomllib.loads(text)["project"]["dependencies"]
    names = [re.split(r"[\s;<>=!~\[]", line, maxsplit=1)[0] for line in requirements]
    return [name.removeprefix("aloy-") for name in names]


def is_pure(package: Path) -> bool:
    """Say whether the package in this folder has no compiled code."""
    return not (package / "Cargo.toml").is_file()


def wheel_count(areas: list[str]) -> int:
    """Count the wheels this machine builds for these packages."""
    compiled = len(BUILD_WITH) * len(BUILDS)
    return sum(1 if is_pure(ROOT / "packages" / a) else compiled for a in areas)


def build(areas: list[str], dist: Path, release: bool) -> None:
    profile = ["--release"] if release else []
    if LINUX:
        # The pinned toolchain comes without the standard library for musl.
        # cargo installs that toolchain where it is missing; rustup alone
        # would only say so.
        run(["cargo", "--version"])
        run(["rustup", "target", "add", MUSL])
    for area in areas:
        package = ROOT / "packages" / area
        if is_pure(package):
            print(f"building aloy-{area}, which has no compiled code", flush=True)
            run(["uv", "build", str(package), "--out-dir", str(dist)])
            continue
        for version in BUILD_WITH:
            print(f"building aloy-{area} with Python {version}", flush=True)
            target = ["--interpreter", interpreter(version), "--out", str(dist)]
            for system in BUILDS:
                run([*MATURIN, "build", *profile, *system, *target], cwd=package)
        run([*MATURIN, "sdist", "--out", str(dist)], cwd=package)
    print("building the aloy bundle", flush=True)
    run(["uv", "build", str(BUNDLE), "--out-dir", str(dist)])


def unlicensed(path: Path) -> list[str]:
    """Name each licence text that a wheel or an sdist lacks.

    A wheel holds them in its .dist-info/licenses folder and an sdist at
    its top level, each the same as the copy at the root.
    """
    # aloy_structures-0.1.0-cp312-abi3-win_amd64.whl, aloy_structures-0.1.0.tar.gz
    if path.suffix == ".whl":
        folder = "-".join(path.name.split("-")[:2]) + ".dist-info/licenses"
        with zipfile.ZipFile(path) as wheel:
            names = set(wheel.namelist())
            found = {
                licence: wheel.read(f"{folder}/{licence}")
                for licence in LICENCES
                if f"{folder}/{licence}" in names
            }
    else:
        folder = path.name.removesuffix(".tar.gz")
        found = {}
        with tarfile.open(path) as sdist:
            for licence in LICENCES:
                try:
                    member = sdist.extractfile(f"{folder}/{licence}")
                except KeyError:
                    continue
                if member is not None:
                    found[licence] = member.read()
    return [
        licence
        for licence in LICENCES
        if found.get(licence) != (ROOT / licence).read_bytes()
    ]


def test(areas: list[str], dist: Path, versions: list[str]) -> list[tuple[str, str]]:
    names = [f"aloy-{area}" for area in areas]
    rows = []
    for version in versions:
        with tempfile.TemporaryDirectory() as scratch:
            venv = Path(scratch) / "venv"
            run(["uv", "venv", "--python", interpreter(version), str(venv)])
            windows = sys.platform == "win32"
            python = venv / ("Scripts/python.exe" if windows else "bin/python")
            install = ["uv", "pip", "install", "--python", str(python)]
            # Wheels only: an interpreter with no matching wheel must fail
            # here, not fall back to building the sdist.
            source = ["--no-index", "--only-binary", ":all:", "--find-links", str(dist)]
            run([*install, *source, *names, "aloy"])
            # From the scratch directory, so the repo is not on sys.path.
            smoke = [str(python), "-c", SMOKE, version, *areas]
            tags = run(smoke, cwd=Path(scratch)).strip()
        rows.append((version, tags))
        print(
            f"Python {version:<6} imported {', '.join(names)} from {tags} wheels, "
            "with the bundle",
            flush=True,
        )
    return rows


def find_docker() -> str:
    """Find Docker, or stop: asked before the build, which takes minutes."""
    docker = shutil.which("docker")
    if not docker or subprocess.run([docker, "info"], capture_output=True).returncode:
        sys.exit(
            "testing the musl wheels takes Docker, which is not running here: "
            "start it, or pass --no-alpine to leave those wheels untested"
        )
    return docker


def test_on_alpine(
    docker: str, areas: list[str], dist: Path, versions: list[str]
) -> None:
    """Run the same test inside Alpine Linux, where the musl wheels load."""
    print(f"\nin {ALPINE}, with the musl wheels:", flush=True)
    # Read-only: the test writes to the container's own scratch space.
    mounts = ["--volume", f"{ROOT}:/aloy:ro", "--volume", f"{dist}:/wheels:ro"]
    script = ["uv", "run", "--no-project", "--python", BUILD_WITH[0], "python"]
    script += ["/aloy/tools/wheels.py", "--no-build", "--dist", "/wheels"]
    script += ["--areas", *areas, "--test-on", *versions]
    print(run([docker, "run", "--rm", *mounts, ALPINE, *script]), end="", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dist", type=Path, default=ROOT / "target" / "wheels")
    parser.add_argument("--debug", action="store_true", help="unoptimised build")
    parser.add_argument("--test-on", nargs="+", default=TEST_ON, metavar="VERSION")
    parser.add_argument(
        "--areas",
        nargs="+",
        metavar="AREA",
        help="build only these packages, and those the bundle installs",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="test the wheels that --dist holds already",
    )
    parser.add_argument(
        "--no-alpine",
        action="store_true",
        help="on Linux, leave the musl wheels untested: for a machine without Docker",
    )
    arguments = parser.parse_args()

    every = sorted(path.parent.name for path in ROOT.glob("packages/*/pyproject.toml"))
    unknown = set(arguments.areas or []) - set(every)
    if unknown:
        sys.exit(f"no such package: {', '.join(sorted(unknown))}; choose from {every}")
    areas = sorted(set(arguments.areas or every) | set(bundle_areas()))
    dist = arguments.dist.resolve()
    if arguments.no_build:
        test(areas, dist, arguments.test_on)
        return
    docker = find_docker() if LINUX and not arguments.no_alpine else None
    shutil.rmtree(dist, ignore_errors=True)
    dist.mkdir(parents=True)

    build(areas, dist, release=not arguments.debug)
    # Each package's wheels start aloy_<area>; the bundle's starts aloy-.
    wheels = sorted(path.name for path in dist.glob("aloy_*.whl"))
    expected = wheel_count(areas)
    print(f"\nbuilt {len(wheels)} wheels:")
    for wheel in wheels:
        print(f"  {wheel}")
    if len(wheels) != expected:
        sys.exit(
            f"expected {expected} wheels: one for each wheel kind and platform of "
            "a compiled package, and one for a package with no compiled code"
        )
    lacking = [
        f"{path.name} lacks {licence}"
        for path in sorted([*dist.glob("*.whl"), *dist.glob("*.tar.gz")])
        for licence in unlicensed(path)
    ]
    if lacking:
        sys.exit(
            "every wheel and sdist must carry both licence texts, listed in "
            "license-files in its pyproject.toml:\n  " + "\n  ".join(lacking)
        )
    print("every wheel and sdist carries both licence texts\n")
    test(areas, dist, arguments.test_on)
    if docker:
        test_on_alpine(docker, areas, dist, arguments.test_on)
    elif LINUX:
        print("\nthe musl wheels were built and not tested, as --no-alpine asks")
    print("\nevery package and the bundle install and import on every interpreter")


if __name__ == "__main__":
    main()
