"""Build every wheel kind for every package, then prove they install together.

    just wheels

Three wheels cover every supported interpreter on one platform:

    built with    wheel tag    loads on
    3.12          abi3         GIL builds, 3.12 and later
    3.14t         cp314t       free-threaded 3.14
    3.15          abi3t        GIL and free-threaded builds, 3.15 and later

On Linux the wheels are manylinux_2_28, as PyPI requires: zig links them
against an old glibc, so they are the wheels a release publishes.

The script also builds the `aloy` bundle in bundle/. For each interpreter
under test, it makes a clean environment, installs every package and the
bundle from the built wheels only, and checks that they import side by
side under the shared aloy namespace. A bundle range that misses a
package's version fails here. On a free-threaded build it also checks
that the import leaves the GIL disabled.

    just wheels --areas structures    # one package, and those the bundle installs
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "bundle"
LINUX = sys.platform == "linux"
MATURIN = ["uvx", "--from", f"maturin{'[zig]' if LINUX else ''}>=1.14,<2", "maturin"]
# PyPI takes a Linux wheel only with a manylinux tag, and a wheel linked on
# a new glibc would not load on an older one.
MANYLINUX = ["--zig", "--compatibility", "manylinux_2_28"] if LINUX else []
# The interpreter each wheel kind is built with and the tags its file name
# carries, as in the table above. A release must hold each kind for each
# platform: tools/release.py checks the names.
WHEEL_KINDS = {
    "3.12": "cp312-abi3",
    "3.14t": "cp314-cp314t",
    "3.15": "cp315-abi3.abi3t",
}
BUILD_WITH = list(WHEEL_KINDS)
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
    tags.update(
        line.split(": ")[1].split("-")[1]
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


def build(areas: list[str], dist: Path, release: bool) -> None:
    profile = ["--release"] if release else []
    for area in areas:
        package = ROOT / "packages" / area
        for version in BUILD_WITH:
            print(f"building aloy-{area} with Python {version}", flush=True)
            target = ["--interpreter", interpreter(version), "--out", str(dist)]
            run([*MATURIN, "build", *profile, *MANYLINUX, *target], cwd=package)
        run([*MATURIN, "sdist", "--out", str(dist)], cwd=package)
    print("building the aloy bundle", flush=True)
    run(["uv", "build", str(BUNDLE), "--out-dir", str(dist)])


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
            "with the bundle"
        )
    return rows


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
    arguments = parser.parse_args()

    every = sorted(path.parent.name for path in ROOT.glob("packages/*/pyproject.toml"))
    unknown = set(arguments.areas or []) - set(every)
    if unknown:
        sys.exit(f"no such package: {', '.join(sorted(unknown))}; choose from {every}")
    areas = sorted(set(arguments.areas or every) | set(bundle_areas()))
    dist = arguments.dist.resolve()
    shutil.rmtree(dist, ignore_errors=True)
    dist.mkdir(parents=True)

    build(areas, dist, release=not arguments.debug)
    # Each package's wheels start aloy_<area>; the bundle's starts aloy-.
    wheels = sorted(path.name for path in dist.glob("aloy_*.whl"))
    expected = len(areas) * len(BUILD_WITH)
    print(f"\nbuilt {len(wheels)} wheels:")
    for wheel in wheels:
        print(f"  {wheel}")
    if len(wheels) != expected:
        sys.exit(f"expected {expected} wheels, one per package and wheel kind")
    print()
    test(areas, dist, arguments.test_on)
    print("\nevery package and the bundle install and import on every interpreter")


if __name__ == "__main__":
    main()
