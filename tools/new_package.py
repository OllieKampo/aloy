"""Create packages/<area>/ from tools/template/.

    uv run --no-project python tools/new_package.py graphs \
        --purpose "Graphs with any hashable node, and search over them."

The area is one lowercase word. It becomes the distribution aloy-<area>,
the import aloy.<area> and the crates aloy-<area> and aloy-<area>-core.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "tools" / "template"
AREA = re.compile(r"[a-z][a-z0-9]*")


def render(text: str, area: str, purpose: str) -> str:
    return text.replace("__area__", area).replace("__purpose__", purpose)


def create(area: str, purpose: str) -> Path:
    if not AREA.fullmatch(area):
        sys.exit(f"area {area!r} must be one lowercase word, such as 'graphs'")
    if not purpose.endswith("."):
        sys.exit("the purpose must be one sentence ending in a full stop")
    target = ROOT / "packages" / area
    if target.exists():
        sys.exit(f"{target.relative_to(ROOT)} already exists")
    for source in sorted(TEMPLATE.rglob("*")):
        if source.is_dir():
            continue
        relative = render(source.relative_to(TEMPLATE).as_posix(), area, purpose)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        text = source.read_text(encoding="utf-8")
        destination.write_text(
            render(text, area, purpose), encoding="utf-8", newline="\n"
        )
    # Exact copies, which the package's pyproject.toml lists in license-files.
    for licence in ("LICENSE-MIT", "LICENSE-APACHE"):
        shutil.copyfile(ROOT / licence, target / licence)
    api = target / "API.txt"
    api.write_text(f"aloy.{area}.__version__: str\n", encoding="utf-8", newline="\n")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("area", help="one lowercase word, such as 'graphs'")
    parser.add_argument(
        "--purpose",
        required=True,
        help="one sentence saying what the package is for",
    )
    arguments = parser.parse_args()
    target = create(arguments.area, arguments.purpose)
    print(f"created {target.relative_to(ROOT).as_posix()}/")
    print("next: fill in its README, then run `just setup` and `just check`")


if __name__ == "__main__":
    main()
