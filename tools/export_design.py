"""Write docs/<area>.md from a saved read of the Claude design doc.

    just export-design <saved-read>

The design is agreed in a Claude doc first, and docs/<area>.md is a copy of
that doc's section for each package. Run this when the doc changes, so the
copies in the repository do not fall behind.

<saved-read> is a file holding a whole read of the doc's main tab, in any of
the forms a Claude session ends up with: the doc's XML, the read tool's JSON
result, or the file a session saves when that result is too long to show.
Each package under packages/ takes the section whose heading is its area
with a capital letter, such as "Structures".

The script uses the standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKS = {"bold", "italic", "code", "link", "strike"}

# One run of text: the marks on it, its link target and the text.
type Segment = tuple[tuple[str, ...], str | None, str]


def load(path: Path) -> ET.Element:
    """Find the doc's XML in any of the forms a saved read takes."""
    raw = path.read_text(encoding="utf-8")
    if raw.lstrip().startswith("["):
        # A saved tool result: a list of parts, each with its text.
        raw = "".join(part.get("text", "") for part in json.loads(raw))
    if not raw.lstrip().startswith("<doc"):
        # The result may open with a notice, so start at its first brace.
        result, _ = json.JSONDecoder().raw_decode(raw[raw.index("{") :])
        data = result["data"]
        if not data.get("complete", True):
            sys.exit("The read is not complete. Read the whole tab and try again.")
        print(f"design doc at revision {data['rev']}")
        raw = data["xml"]
    return ET.fromstring(raw)


def segments(
    element: ET.Element, marks: tuple[str, ...] = (), href: str | None = None
) -> Iterator[Segment]:
    if element.tag in MARKS:
        marks = (*marks, element.tag)
        if element.tag == "link":
            href = element.get("href")
    if element.tag == "date":
        yield ((), None, element.get("value", ""))
    elif element.tag == "mention":
        yield ((), None, element.get("label") or element.get("name") or "")
    if element.text:
        yield (marks, href, element.text)
    for child in element:
        yield from segments(child, marks, href)
        if child.tail:
            yield (marks, href, child.tail)


def emphasise(text: str, mark: str) -> str:
    """Put the mark around the words, leaving outer spaces outside it."""
    core = text.strip()
    if not core:
        return text
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()) :]
    return f"{lead}{mark}{core}{mark}{trail}"


def render_runs(runs: list[Segment], order: list[str], in_table: bool) -> str:
    """Render runs, grouping neighbours that share a mark under one pair."""
    if not order:
        out = []
        for marks, _, text in runs:
            if in_table:
                text = text.replace("|", "\\|")
            out.append(f"`{text}`" if "code" in marks else text)
        return "".join(out)
    mark, rest = order[0], order[1:]
    out, start = [], 0
    while start < len(runs):
        marked = mark in runs[start][0]
        end = start
        while (
            end < len(runs)
            and (mark in runs[end][0]) == marked
            and (not marked or runs[end][1] == runs[start][1])
        ):
            end += 1
        inner = render_runs(runs[start:end], rest, in_table)
        if not marked:
            out.append(inner)
        elif mark == "link":
            out.append(f"[{inner}]({runs[start][1]})")
        else:
            out.append(emphasise(inner, "**" if mark == "bold" else "*"))
        start = end
    return "".join(out)


def inline(paragraph: ET.Element, in_table: bool = False) -> str:
    runs: list[Segment] = []
    for marks, href, text in segments(paragraph):
        if not text:
            continue
        if runs and runs[-1][:2] == (marks, href):
            runs[-1] = (marks, href, runs[-1][2] + text)
        else:
            runs.append((marks, href, text))
    text = render_runs(runs, ["link", "bold", "italic"], in_table).strip()
    # Collapse doubled spaces, but not inside code.
    parts = text.split("`")
    for index in range(0, len(parts), 2):
        parts[index] = re.sub(r" {2,}", " ", parts[index])
    return "`".join(parts)


def block(element: ET.Element, depth: int = 0) -> list[str]:
    """Return the Markdown lines of one block of the doc."""
    if element.tag == "paragraph":
        text = inline(element)
        level = element.get("heading")
        return [("#" * int(level) + " " if level else "") + text] if text else []
    if element.tag == "codeBlock":
        code = "".join(element.itertext())
        return ["```" + (element.get("language") or ""), *code.split("\n"), "```"]
    if element.tag == "list":
        lines = []
        ordered = element.get("kind") == "ordered"
        indent = "  " * depth
        for number, item in enumerate(element, start=1):
            parts = [line for child in item for line in block(child, depth + 1)]
            if not parts:
                continue
            lines.append(indent + (f"{number}. " if ordered else "- ") + parts[0])
            lines += [f"{indent}  {part}" for part in parts[1:]]
        return lines
    if element.tag == "table":
        rows = [
            "| "
            + " | ".join(" ".join(inline(p, True) for p in cell) for cell in row)
            + " |"
            for row in element
        ]
        if rows:
            rows.insert(1, "|" + " --- |" * len(element[0]))
        return rows
    return []


def sections(root: ET.Element) -> dict[str, list[ET.Element]]:
    """Split the tab into its sections, by their level-2 headings."""
    found: dict[str, list[ET.Element]] = {}
    current: list[ET.Element] | None = None
    for element in root:
        if element.tag == "paragraph" and element.get("heading") == "2":
            current = found.setdefault(inline(element), [])
        elif current is not None:
            current.append(element)
    return found


def page(area: str, elements: list[ET.Element]) -> str:
    chunks = []
    for element in elements:
        lines = block(element)
        if not lines:
            continue
        if element.tag == "paragraph" and element.get("heading"):
            # The section becomes a page, so each heading moves up a level.
            lines = [lines[0][1:]]
        chunks.append("\n".join(lines))
    head = (
        f"# aloy-{area}: design\n\n"
        f"The agreed design of `aloy-{area}`, with the reasoning behind it. "
        "It is the reference for building the package. "
        "[`design.md`](design.md) holds the rules every package shares.\n\n"
    )
    return head + "\n\n".join(chunks) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("read", type=Path, help="a saved read of the doc's main tab")
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    arguments = parser.parse_args()

    found = sections(load(arguments.read))
    areas = sorted(p.name for p in (ROOT / "packages").iterdir() if p.is_dir())
    missing = [area for area in areas if area.capitalize() not in found]
    if missing:
        sys.exit(
            "The doc has no section for: "
            + ", ".join(missing)
            + ". Its sections are: "
            + ", ".join(found)
        )
    for area in areas:
        target = arguments.out / f"{area}.md"
        text = page(area, found[area.capitalize()])
        changed = not target.exists() or target.read_text(encoding="utf-8") != text
        target.write_text(text, encoding="utf-8")
        state = "updated" if changed else "unchanged"
        shown = target.relative_to(ROOT) if target.is_relative_to(ROOT) else target
        print(f"{shown}: {len(text.split())} words, {state}")


if __name__ == "__main__":
    main()
