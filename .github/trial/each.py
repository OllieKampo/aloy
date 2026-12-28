"""Runs the tests three times, the count of references and the timing of
ticks, on every Python, each from the wheel that an installer picks there."""
import pathlib, subprocess, sys, tempfile
root = pathlib.Path.cwd(); failed = False
def run(*command):
    done = subprocess.run(list(map(str, command)), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return done.returncode, done.stdout + done.stderr
for version in ["3.12", "3.13", "3.14+gil", "3.14t", "3.15+gil", "3.15t"]:
    with tempfile.TemporaryDirectory() as scratch:
        venv = pathlib.Path(scratch) / "venv"; python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        for command in (["uv", "venv", "--python", version, venv], ["uv", "pip", "install", "--python", python, "--no-index", "--only-binary", ":all:", "--find-links", root / "target/wheels", "aloy-concurrency"], ["uv", "pip", "install", "--python", python, "pytest", "hypothesis", *(["uvloop"] if sys.platform != "win32" else []), "--only-binary", ":all:"]):
            code, text = run(*command)
            if code: print(version, "SETUP FAILED", text[-2000:], flush=True); failed = True
        code, module = run(python, "-c", "from aloy.concurrency import _core; import pathlib; print(pathlib.Path(_core.__file__).name)")
        for n in range(3):
            code, text = run(python, "-m", "pytest", "-q", "-c", root / "pyproject.toml", "-p", "no:cacheprovider", *[root / f"packages/concurrency/tests/test_{name}.py" for name in ("channel", "cancel_token", "tick", "select", "channel_async", "select_async", "event_loop")])
            print("EACH", version, module.strip(), ([l for l in text.splitlines() if " passed" in l or " failed" in l] or ["no result"])[-1], code, flush=True)
            if code: failed = True; print(text[-6000:], flush=True)
        code, text = run(python, root / ".github/trial/counts.py", 10)
        print("EACH", version, text.strip()[-300:], flush=True); failed |= code != 0
        code, text = run(python, root / "packages/concurrency/benches/tick_lateness.py", 6)
        for line in text.strip().splitlines(): print("TICKS", version, line, flush=True)
        failed |= code != 0
sys.exit(failed)
