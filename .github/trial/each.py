"""Temporary: tests the release wheel an installer picks on each Python, and
races it there. It goes before this branch's pull request opens."""

import json
import pathlib
import subprocess
import sys
import tempfile
import time

root = pathlib.Path.cwd()
failed = False
began = time.time()
order, races = sys.argv[1:]


def run(*command, limit=240):
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out:
        try:
            code = subprocess.run(
                list(map(str, command)), stdout=out, stderr=subprocess.STDOUT, timeout=limit
            ).returncode
        except subprocess.TimeoutExpired:
            code = "TOO LONG"
        out.seek(0)
        return code, out.read()


versions = ["3.12", "3.13", "3.14+gil", "3.14t", "3.15+gil", "3.15t"]
if order == "backwards":
    versions.reverse()
for version in versions:
    with tempfile.TemporaryDirectory() as scratch:
        venv = pathlib.Path(scratch) / "venv"
        python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        install = ["uv", "pip", "install", "--python", python, "--only-binary", ":all:"]
        for command in (
            ["uv", "venv", "--python", version, venv],
            [*install, "--no-index", "--find-links", root / "target/wheels", "aloy-concurrency"],
            [*install, "pytest", "hypothesis", "pytest-benchmark"],
        ):
            code, text = run(*command)
            if code:
                print(version, "SETUP FAILED", text[-2000:], flush=True)
                failed = True
        if sys.platform != "win32":
            code, text = run(*install, "uvloop")
            print(version, "uvloop", code, flush=True)
        code, module = run(
            python,
            "-c",
            "from aloy.concurrency import _core; import pathlib; print(pathlib.Path(_core.__file__).name)",
        )
        pytest = [python, "-m", "pytest", "-c", root / "pyproject.toml", "-p", "no:cacheprovider"]
        for _ in range(3 if races != "only" else 0):
            code, text = run(
                *pytest,
                "-v",
                "--durations=3",
                "-o",
                "faulthandler_timeout=60",
                *[
                    root / f"packages/concurrency/tests/test_{name}.py"
                    for name in ("concurrent_map", "package")
                ],
            )
            last = [l for l in text.splitlines() if " passed" in l or " failed" in l]
            print("EACH", f"{time.time() - began:.0f}s", version, module.strip(), (last or ["no result"])[-1], code, flush=True)
            for line in text.splitlines():
                if "s call " in line:
                    print("  SLOW", line, flush=True)
            if code:
                failed = True
                print(text[-12000:], flush=True)
        if races != "test":
            print(run(python, root / ".github/trial/convoy.py", 15)[1], flush=True)
        if races == "test" or version not in ("3.14+gil", "3.14t", "3.15+gil", "3.15t"):
            continue
        code, text = run(*install, "cereggii")
        if code:
            print(version, "NO RIVALS", text[-1500:], flush=True)
        for name in ("concurrent_map",):
            result = pathlib.Path(scratch) / f"{name}.json"
            code, text = run(
                *pytest,
                "-q",
                root / f"packages/concurrency/benches/test_{name}.py",
                "--benchmark-only",
                "--benchmark-json",
                result,
            )
            if code:
                print(version, name, code, text[-3000:], flush=True)
                failed = True
            if not result.exists():
                continue
            groups = {}
            for race in json.loads(result.read_text())["benchmarks"]:
                groups.setdefault(race["group"], {})[race["params"]["rival"]] = race["stats"]["median"]
            for group, times in groups.items():
                print("RACE", version, group, json.dumps(times), flush=True)
sys.exit(failed)
