"""Temporary: tests the release wheels on each Python, and races them against
those of main. It goes before this branch's pull request opens."""

import pathlib
import subprocess
import sys
import tempfile
import time

root = pathlib.Path.cwd()
failed = False
began = time.time()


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


for version in ["3.12", "3.14+gil", "3.14t", "3.15+gil", "3.15t"]:
    pythons = {}
    with tempfile.TemporaryDirectory() as scratch:
        for name, wheels in (("new", root / "target/wheels"), ("old", root / "old/target/wheels")):
            venv = pathlib.Path(scratch) / name
            python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            install = ["uv", "pip", "install", "--no-cache", "--python", python, "--only-binary", ":all:"]
            pythons[name] = python
            for command in (
                ["uv", "venv", "--python", version, venv],
                [*install, "--no-index", "--find-links", wheels, "aloy-concurrency"],
                [*install, "pytest", "hypothesis"],
            ):
                code, text = run(*command)
                if code:
                    print(version, "SETUP FAILED", text[-2000:], flush=True)
                    failed = True
        where = "from aloy.concurrency import _core; import pathlib; print(pathlib.Path(_core.__file__).name)"
        code, module = run(pythons["new"], "-c", where)
        pytest = [pythons["new"], "-m", "pytest", "-c", root / "pyproject.toml", "-p", "no:cacheprovider"]
        for _ in range(3):
            code, text = run(
                *pytest, "-v", "--durations=3", "-o", "faulthandler_timeout=60",
                *[root / f"packages/concurrency/tests/test_{name}.py" for name in ("atomic", "package")],
            )
            last = [l for l in text.splitlines() if " passed" in l or " failed" in l]
            print("EACH", f"{time.time() - began:.0f}s", version, module.strip(), (last or ["no result"])[-1], code, flush=True)
            for line in text.splitlines():
                if "s call " in line:
                    print("  SLOW", line, flush=True)
            if code:
                failed = True
                print(text[-12000:], flush=True)
        if version.endswith("t"):
            for name in ("old", "new", "old", "new"):
                for line in run(pythons[name], root / ".github/trial/bind.py")[1].splitlines():
                    print("RACE", name, line, flush=True)
sys.exit(failed)
