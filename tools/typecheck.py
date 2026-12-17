"""Type-check every package and compare its stubs with the compiled module.

    just types

Runs mypy in strict mode over each package's Python layer and over tools/,
then stubtest over each package, which fails when a .pyi file disagrees
with what the compiled module really exports. A package's tests/typed/
folder, if it has one, holds calls whose types are asserted: mypy checks
it too.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(arguments: list[str], environment: dict[str, str]) -> bool:
    print("$", " ".join(arguments), flush=True)
    return subprocess.run(arguments, cwd=ROOT, env=environment).returncode == 0


def main() -> None:
    sources = sorted(ROOT.glob("packages/*/python"))
    areas = [source.parent.name for source in sources]
    environment = dict(os.environ)
    environment["MYPYPATH"] = os.pathsep.join(str(source) for source in sources)
    mypy = [sys.executable, "-m", "mypy", "--strict"]
    namespace = ["--namespace-packages", "--explicit-package-bases"]
    passed = run([*mypy, "tools", "--exclude", "tools/template/"], environment)
    for area in areas:
        passed &= run([*mypy, *namespace, "-p", f"aloy.{area}"], environment)
        stubtest = [sys.executable, "-m", "mypy.stubtest", f"aloy.{area}"]
        passed &= run(stubtest, environment)
        typed = Path("packages", area, "tests", "typed")
        if (ROOT / typed).is_dir():
            passed &= run([*mypy, typed.as_posix()], environment)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
