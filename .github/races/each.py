"""Temporary: races the release wheels for 3.14t and 3.15t with up to 16
threads. It goes before this branch's pull request opens."""

import json
import pathlib
import subprocess
import sys
import tempfile

root = pathlib.Path.cwd()
failed = False


def run(*command, limit=900):
    done = subprocess.run(
        list(map(str, command)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit,
        encoding="utf-8", errors="replace",
    )
    return done.returncode, done.stdout


versions = ["3.14t", "3.15t"]
if sys.argv[1] == "backwards":
    versions.reverse()
for version in versions:
    scratch = pathlib.Path(tempfile.mkdtemp())
    python = scratch / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    install = ["uv", "pip", "install", "--no-cache", "--python", python, "--only-binary", ":all:"]
    for command in (
        ["uv", "venv", "--python", version, scratch / "venv"],
        [*install, "--no-index", "--find-links", root / "target/wheels", "aloy-concurrency"],
        [*install, "pytest", "pytest-benchmark", "cereggii", "aiologic"],
    ):
        code, text = run(*command)
        if code:
            print(version, "SETUP FAILED", text[-2000:], flush=True)
            failed = True
    for name in ("atomic", "channel", "concurrent_map"):
        result = scratch / f"{name}.json"
        code, text = run(
            python, "-m", "pytest", "-c", root / "pyproject.toml", "-p", "no:cacheprovider", "-q",
            root / f"packages/concurrency/benches/test_{name}.py", "--benchmark-only", "--benchmark-json", result,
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
