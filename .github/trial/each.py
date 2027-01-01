"""Temporary: tests the release wheels on each Python, and races them against
those of main. It goes before this branch's pull request opens."""

import concurrent.futures
import pathlib
import re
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


STRESS = (
    "lose or loses or whole or mix or fought or at_once or one_token or share_the or share_a"
)


def soak(version):
    """Repeat the stress tests for ten minutes, beside the other Python's."""
    python = pathlib.Path(tempfile.mkdtemp()) / "venv"
    bin = python / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    install = ["uv", "pip", "install", "--no-cache", "--python", bin, "--only-binary", ":all:"]
    for command in (
        ["uv", "venv", "--python", version, python],
        [*install, "--no-index", "--find-links", root / "target/wheels", "aloy-concurrency"],
        [*install, "pytest", "hypothesis"],
    ):
        code, text = run(*command)
        if code:
            return [f"SOAK {version} SETUP FAILED {text[-2000:]}"], True
    began, lines, runs, bad, slowest, tests = time.time(), [], 0, 0, 0, 0
    while time.time() - began < 600:
        at = time.time()
        code, text = run(
            bin, "-m", "pytest", "-c", root / "pyproject.toml", "-p", "no:cacheprovider",
            "-q", "-o", "faulthandler_timeout=60", root / "packages/concurrency/tests", "-k", STRESS,
        )
        runs += 1
        slowest = max(slowest, time.time() - at)
        last = ([l for l in text.splitlines() if " passed" in l or " failed" in l] or ["no result"])[-1]
        tests += int((re.findall(r"(\d+) passed", last) or [0])[0])
        if code:
            bad += 1
            lines.append(f"SOAK {version} run {runs} {code}\n{text[-9000:]}")
    lines.append(f"EACH SOAK {version} {runs} runs, {bad} failed, {tests} tests passed, slowest {slowest:.0f} s, last: {last}")
    return lines, bool(bad)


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
        for _ in range(1):
            code, text = run(
                *pytest, "-v", "--durations=3", "-o", "faulthandler_timeout=60",
                *[root / f"packages/concurrency/tests/test_{name}.py" for name in ("atomic", "package", "channel", "tick", "cancel_token")],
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
with concurrent.futures.ThreadPoolExecutor() as pool:
    for lines, bad in pool.map(soak, ["3.14t", "3.15t"]):
        print(*lines, sep="\n", flush=True)
        failed |= bad
sys.exit(failed)
