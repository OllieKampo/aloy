"""Runs the asyncio and thread tests on every Python, each from the wheel an
installer picks there, and says where a test that takes over a minute is.
"""

import json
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
                list(map(str, command)),
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=limit,
            ).returncode
        except subprocess.TimeoutExpired:
            code = "TOO LONG"
        out.seek(0)
        return code, out.read()


versions = ["3.12", "3.13", "3.14+gil", "3.14t", "3.15+gil", "3.15t"]
if sys.argv[1:] == ["backwards"]:
    versions.reverse()
for version in versions:
    with tempfile.TemporaryDirectory() as scratch:
        venv = pathlib.Path(scratch) / "venv"
        python = venv / (
            "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        )
        for command in (
            ["uv", "venv", "--python", version, venv],
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                "--no-index",
                "--only-binary",
                ":all:",
                "--find-links",
                root / "target/wheels",
                "aloy-concurrency",
            ],
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                "pytest",
                "hypothesis",
                *(["uvloop"] if sys.platform != "win32" else []),
                "pytest-benchmark",
                "--only-binary",
                ":all:",
            ],
        ):
            code, text = run(*command)
            if code:
                print(version, "SETUP FAILED", text[-2000:], flush=True)
                failed = True
        code, module = run(
            python,
            "-c",
            "from aloy.concurrency import _core; import pathlib; print(pathlib.Path(_core.__file__).name)",
        )
        for n in range(3):
            code, text = run(
                python,
                "-m",
                "pytest",
                "-v",
                "--durations=4",
                "-o",
                "faulthandler_timeout=60",
                "-c",
                root / "pyproject.toml",
                "-p",
                "no:cacheprovider",
                *[
                    root / f"packages/concurrency/tests/test_{name}.py"
                    for name in (
                        "channel",
                        "cancel_token",
                        "tick",
                        "select",
                        "channel_async",
                        "select_async",
                        "event_loop",
                    )
                ],
            )
            print(
                "EACH",
                f"{time.time() - began:.0f}s",
                version,
                module.strip(),
                (
                    [l for l in text.splitlines() if " passed" in l or " failed" in l]
                    or ["no result"]
                )[-1],
                code,
                flush=True,
            )
            for line in text.splitlines():
                if "s call " in line:
                    print("  SLOW", line, flush=True)
            if code:
                failed = True
                print(text[-12000:], flush=True)
        code, text = run(python, root / ".github/trial/counts.py", 10)
        print(
            "EACH",
            f"{time.time() - began:.0f}s",
            version,
            code,
            text.strip()[-300:],
            flush=True,
        )
        failed |= code != 0
        code, text = run(
            python,
            "-m",
            "pytest",
            "-q",
            "-c",
            root / "pyproject.toml",
            "-p",
            "no:cacheprovider",
            root / "packages/concurrency/benches/test_cancel_token.py",
            "-k",
            "of_a_task",
            "--benchmark-only",
            "--benchmark-json",
            pathlib.Path(scratch) / "race.json",
        )
        try:
            runs = {
                race["params"]["rival"]: race["stats"]["median"]
                for race in json.load(open(pathlib.Path(scratch) / "race.json"))[
                    "benchmarks"
                ]
            }
            print(
                "TOKENS",
                version,
                f"{runs['aloy'] * 1e3:.1f} us",
                f"{runs['threading.Event'] / runs['aloy']:.2f}x",
                flush=True,
            )
        except Exception as error:
            print("TOKENS", version, code, repr(error), text[-1500:], flush=True)
        code, text = run(python, root / ".github/trial/tickcost.py")
        print(version, code, text.strip()[-300:], flush=True)
        code, text = run(
            python, root / "packages/concurrency/benches/tick_lateness.py", 6
        )
        for line in text.strip().splitlines():
            print("TICKS", version, line, flush=True)
        failed |= code != 0
sys.exit(failed)
