"""Check or update each package's API.txt, the snapshot of its public API.

    just api            # fail if a package's public API differs from API.txt
    just api-update     # rewrite API.txt from the installed packages

API.txt lists every name in a package's __all__ with its signature. A
reviewer reads its diff to see exactly what a branch changes for users,
and CI asks for a changelog entry whenever it changes.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent

# Attributes every class has, or every abstract base class gives, which say
# nothing about its API.
NOISE = frozenset(
    {
        "__abstractmethods__",
        "__annotate__",
        "__annotations__",
        "__dict__",
        "__doc__",
        "__firstlineno__",
        "__module__",
        "__orig_bases__",
        "__parameters__",
        "__qualname__",
        "__slots__",
        "__static_attributes__",
        "__type_params__",
        "__weakref__",
    }
)


def signature(obj: object) -> str:
    """Give a callable's parameters and their defaults, without annotations.

    Compiled callables carry no annotations, so Python ones drop theirs to
    read alike. The types are checked against the stubs by `just types`.
    """
    try:
        found = inspect.signature(obj)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "(...)"
    plain = [
        parameter.replace(annotation=inspect.Parameter.empty)
        for parameter in found.parameters.values()
    ]
    bare = found.replace(parameters=plain, return_annotation=inspect.Signature.empty)
    return str(bare)


def members(cls: type) -> dict[str, object]:
    """Collect what a class defines or inherits from aloy's own classes.

    A public class may extend a private compiled one, which holds the methods.
    """
    found: dict[str, object] = {}
    for base in reversed(cls.__mro__):
        if base.__module__.startswith("aloy."):
            found.update(vars(base))
    return found


def describe_class(qualified: str, cls: type) -> list[str]:
    lines = [f"class {qualified}{signature(cls)}"]
    # What a class inherits from outside aloy, as a mapping's keys() and ==,
    # is part of its API, though members() does not list it.
    for base in cls.__bases__:
        if not base.__module__.startswith("aloy.") and base is not object:
            lines.append(f"    extends {base.__module__}.{base.__qualname__}")
    for name, member in sorted(members(cls).items()):
        if name in NOISE or (name.startswith("_") and not name.endswith("__")):
            continue
        if isinstance(member, property):
            lines.append(f"    {name}: property")
        elif isinstance(member, (staticmethod, classmethod)):
            kind = type(member).__name__
            lines.append(f"    {kind} {name}{signature(member.__func__)}")
        elif callable(member):
            lines.append(f"    def {name}{signature(member)}")
        else:
            lines.append(f"    {name}: {type(member).__name__}")
    return lines


def describe(module: ModuleType) -> str:
    lines: list[str] = []
    for name in sorted(module.__all__):
        obj = getattr(module, name)
        qualified = f"{module.__name__}.{name}"
        if inspect.isclass(obj):
            lines.extend(describe_class(qualified, obj))
        elif callable(obj):
            lines.append(f"def {qualified}{signature(obj)}")
        else:
            lines.append(f"{qualified}: {type(obj).__name__}")
    return "\n".join(lines) + "\n"


def packages(selected: list[str]) -> list[Path]:
    found = sorted(path.parent for path in ROOT.glob("packages/*/API.txt"))
    if selected:
        found = [path for path in found if path.name in selected]
        missing = set(selected) - {path.name for path in found}
        if missing:
            sys.exit(f"no such package: {', '.join(sorted(missing))}")
    return found


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"check", "update"}:
        sys.exit("usage: api.py check|update [package ...]")
    update = sys.argv[1] == "update"
    stale = []
    for package in packages(sys.argv[2:]):
        current = describe(importlib.import_module(f"aloy.{package.name}"))
        snapshot = package / "API.txt"
        if snapshot.read_text(encoding="utf-8") == current:
            continue
        if update:
            snapshot.write_text(current, encoding="utf-8", newline="\n")
            print(f"updated {snapshot.relative_to(ROOT).as_posix()}")
        else:
            stale.append(snapshot.relative_to(ROOT).as_posix())
    if stale:
        for path in stale:
            print(f"{path} does not match the package's public API")
        sys.exit("run `just api-update`, review the diff, and add a changelog entry")
    if not update:
        print("API snapshots match")


if __name__ == "__main__":
    main()
