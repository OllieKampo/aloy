"""IntervalTree against intervaltree, on booking, band and annotation workloads.

    just bench structures

Each workload is built once from a fixed seed and run on every
implementation, which must give the same answer before it is timed. Every
implementation adds its entries one call at a time and asks one question
per call, written the way that library's own documentation would have a
user write it, with the work inlined rather than behind helper functions.

- booking: requests for one room, each booked only if it clashes with
  nothing already booked, then the free slots in a working day, asked for
  a quarter as many days as there are requests.
- bands: contiguous bands, such as tax bands or address ranges, and four
  lookups per band of which band holds a number.
- annotations: notes over a text, most a word long, some a sentence and a
  few a section; then the notes on each screen of a reader scrolling
  through the text once, a tenth of the notes removed, and the same
  screens asked again.

The gate is twice the speed of intervaltree, the general-purpose rival,
written in pure Python. aloy's bulk calls are reported whatever they show,
and so is the standard library's bisect idiom, a sorted list of starts,
where ranges never overlap: in booking and bands, but not annotations.
ncls is not raced: it cannot change once built, its author recommends
ruranges in its place, and neither had a Windows wheel when checked on
2026-12-18.
"""

from __future__ import annotations

import bisect
import functools
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from aloy.structures import IntervalTree

SIZES = [1_000, 100_000]


@dataclass(frozen=True)
class Workload:
    """Entries to add, questions to ask, entries to remove, and the answer
    every rival must give."""

    entries: list[tuple[int, int, str]]
    queries: list[Any]
    removals: list[tuple[int, int, str]]
    answer: Any


# The answers come from plain models built on bisect, so that neither
# library under test decides what is right.


def free_slots(
    booked: list[tuple[int, int]], starts: list[int], start: int, end: int
) -> list[tuple]:
    """The gaps in a window among sorted bookings that never overlap."""
    index = max(bisect.bisect_right(starts, start) - 1, 0)
    gaps, edge = [], start
    for s, e in booked[index:]:
        if s >= end:
            break
        if e <= start:
            continue
        if s > edge:
            gaps.append((edge, s))
        edge = max(edge, e)
    if edge < end:
        gaps.append((edge, end))
    return gaps


@functools.cache
def booking(size: int) -> Workload:
    """Requests of 15 minutes to 2 hours over a diary of size hours."""
    rng = random.Random(size)
    span = size * 60
    entries = []
    for n in range(size):
        start = rng.randrange(span)
        entries.append((start, start + rng.randrange(15, 121, 5), f"request-{n}"))
    days = [
        (start, start + 480)
        for start in (rng.randrange(span) for _ in range(size // 4))
    ]
    booked: list[tuple[int, int]] = []
    accepted = []
    for start, end, value in entries:
        index = bisect.bisect_left(booked, (start, end))
        before = booked[index - 1] if index else None
        after = booked[index] if index < len(booked) else None
        if (before is None or before[1] <= start) and (
            after is None or after[0] >= end
        ):
            booked.insert(index, (start, end))
            accepted.append(value)
    starts = [start for start, _ in booked]
    free = [free_slots(booked, starts, start, end) for start, end in days]
    return Workload(entries, days, [], (accepted, free))


@functools.cache
def bands(size: int) -> Workload:
    """Contiguous bands of random widths, and four lookups per band."""
    rng = random.Random(size + 1)
    edges = [0]
    for _ in range(size):
        edges.append(edges[-1] + rng.randint(1, 20_000))
    entries = [(edges[n], edges[n + 1], f"band-{n}") for n in range(size)]
    points = [rng.randrange(edges[-1]) for _ in range(4 * size)]
    answer = [entries[bisect.bisect_right(edges, point) - 1][2] for point in points]
    return Workload(entries, points, [], answer)


def notes_on(
    entries: list[tuple[int, int, str]], screens: list[tuple[int, int]]
) -> list:
    entries = sorted(entries)
    starts = [start for start, _, _ in entries]
    widest = max(end - start for start, end, _ in entries)
    found = []
    for low, high in screens:
        first = bisect.bisect_left(starts, low - widest)
        last = bisect.bisect_left(starts, high)
        found.append(sorted(v for _, end, v in entries[first:last] if end > low))
    return found


@functools.cache
def annotations(size: int) -> Workload:
    """Notes over a text of 20 characters per note: 70% a word long, 25% a
    sentence, 5% a section; and one screen of 2,000 characters for each
    2,000 in the text."""
    rng = random.Random(size + 2)
    length = size * 20
    entries = []
    for n in range(size):
        kind = rng.random()
        if kind < 0.7:
            width = rng.randint(3, 12)
        elif kind < 0.95:
            width = rng.randint(20, 200)
        else:
            width = min(rng.randint(1_000, 20_000), length // 2)
        start = rng.randrange(length - width)
        entries.append((start, start + width, f"note-{n}"))
    screens = [
        (start, start + 2_000)
        for start in (rng.randrange(length - 2_000) for _ in range(length // 2_000))
    ]
    removals = rng.sample(entries, size // 10)
    gone = set(removals)
    kept = [entry for entry in entries if entry not in gone]
    answer = (notes_on(entries, screens), notes_on(kept, screens))
    return Workload(entries, screens, removals, answer)


# booking: the requests accepted, and each day's free slots.


def booking_aloy(work: Workload) -> tuple[list[str], list[list[tuple]]]:
    diary = IntervalTree()
    accepted = [
        value
        for start, end, value in work.entries
        if diary.add_if_free(start, end, value)
    ]
    free = [diary.gaps(start, end) for start, end in work.queries]
    return accepted, free


def booking_intervaltree(work: Workload) -> tuple[list[str], list[list[tuple]]]:
    from intervaltree import IntervalTree as Rival

    diary = Rival()
    accepted = []
    for start, end, value in work.entries:
        # overlaps(start, end) reads every boundary in the tree, so the
        # faster overlap is used, as a user who measured would.
        if not diary.overlap(start, end):
            diary.addi(start, end, value)
            accepted.append(value)
    free = []
    for start, end in work.queries:
        # intervaltree has no gaps call, so the day's bookings are sorted
        # and walked, as a user would.
        gaps, edge = [], start
        for slot in sorted(diary.overlap(start, end), key=lambda iv: iv.begin):
            if slot.begin > edge:
                gaps.append((edge, slot.begin))
            edge = max(edge, slot.end)
        if edge < end:
            gaps.append((edge, end))
        free.append(gaps)
    return accepted, free


def booking_bisect(work: Workload) -> tuple[list[str], list[list[tuple]]]:
    # Bookings never overlap, so sorted by start they are sorted by end too.
    booked: list[tuple[int, int]] = []
    starts: list[int] = []
    accepted = []
    for start, end, value in work.entries:
        index = bisect.bisect_left(starts, start)
        if (not index or booked[index - 1][1] <= start) and (
            index == len(booked) or booked[index][0] >= end
        ):
            booked.insert(index, (start, end))
            starts.insert(index, start)
            accepted.append(value)
    free = []
    for start, end in work.queries:
        gaps, edge = [], start
        index = max(bisect.bisect_right(starts, start) - 1, 0)
        while index < len(booked) and booked[index][0] < end:
            slot_start, slot_end = booked[index]
            if slot_start > edge:
                gaps.append((edge, slot_start))
            edge = max(edge, slot_end)
            index += 1
        if edge < end:
            gaps.append((edge, end))
        free.append(gaps)
    return accepted, free


# bands: the band each number falls in.


def bands_aloy(work: Workload) -> list[str]:
    table = IntervalTree()
    for start, end, value in work.entries:
        table.add(start, end, value)
    return [table.at(point)[0][2] for point in work.queries]


def bands_aloy_bulk(work: Workload) -> list[str]:
    table = IntervalTree(work.entries)
    return [found[0][2] for found in table.at_many(work.queries)]


def bands_bisect(work: Workload) -> list[str]:
    # The bands leave no gaps, so the last band starting at or before a
    # number holds it.
    starts: list[int] = []
    names: list[str] = []
    for start, _, value in work.entries:
        index = bisect.bisect_left(starts, start)
        starts.insert(index, start)
        names.insert(index, value)
    return [names[bisect.bisect_right(starts, point) - 1] for point in work.queries]


def bands_intervaltree(work: Workload) -> list[str]:
    from intervaltree import IntervalTree as Rival

    table = Rival()
    for start, end, value in work.entries:
        table.addi(start, end, value)
    return [next(iter(table.at(point))).data for point in work.queries]


# annotations: the notes on each screen, before and after the removals.


def annotations_aloy(work: Workload) -> tuple[list, list]:
    notes = IntervalTree()
    for start, end, value in work.entries:
        notes.add(start, end, value)
    before = [
        [value for _, _, value in notes.overlapping(s, e)] for s, e in work.queries
    ]
    for start, end, value in work.removals:
        notes.remove(start, end, value)
    after = [
        [value for _, _, value in notes.overlapping(s, e)] for s, e in work.queries
    ]
    return before, after


def annotations_aloy_bulk(work: Workload) -> tuple[list, list]:
    notes = IntervalTree(work.entries)
    before = [
        [value for _, _, value in found]
        for found in notes.overlapping_many(work.queries)
    ]
    notes.remove_many(work.removals)
    after = [
        [value for _, _, value in found]
        for found in notes.overlapping_many(work.queries)
    ]
    return before, after


def annotations_intervaltree(work: Workload) -> tuple[list, list]:
    from intervaltree import IntervalTree as Rival

    notes = Rival()
    for start, end, value in work.entries:
        notes.addi(start, end, value)
    before = [[note.data for note in notes.overlap(s, e)] for s, e in work.queries]
    for start, end, value in work.removals:
        notes.removei(start, end, value)
    after = [[note.data for note in notes.overlap(s, e)] for s, e in work.queries]
    return before, after


REPLAYS: dict[str, dict[str, Callable[[Workload], Any]]] = {
    "booking": {
        "aloy": booking_aloy,
        "intervaltree": booking_intervaltree,
        "bisect": booking_bisect,
    },
    "bands": {
        "aloy": bands_aloy,
        "aloy, bulk": bands_aloy_bulk,
        "intervaltree": bands_intervaltree,
        "bisect": bands_bisect,
    },
    "annotations": {
        "aloy": annotations_aloy,
        "aloy, bulk": annotations_aloy_bulk,
        "intervaltree": annotations_intervaltree,
    },
}
WORKLOADS = {"booking": booking, "bands": bands, "annotations": annotations}
RIVALS = ["aloy", "aloy, bulk", "intervaltree", "bisect"]


def normalised(workload: str, answer: Any) -> Any:
    # intervaltree answers a query with a set, so notes are compared sorted,
    # outside the timing.
    if workload == "annotations":
        return tuple([sorted(found) for found in phase] for phase in answer)
    return answer


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("workload", list(REPLAYS))
@pytest.mark.parametrize("rival", RIVALS)
def test_replay(benchmark: Any, rival: str, workload: str, size: int) -> None:
    replay = REPLAYS[workload].get(rival)
    if replay is None and rival == "bisect":
        pytest.skip(f"{workload} has ranges that overlap, which bisect cannot search")
    if replay is None:
        pytest.skip(f"{workload} needs each call's answer, so it has no bulk form")
    if rival == "intervaltree":
        pytest.importorskip("intervaltree", reason="install the bench group")
    work = WORKLOADS[workload](size)
    assert normalised(workload, replay(work)) == work.answer
    benchmark.group = f"{workload}, {size:,} entries"
    rounds = 20 if size < 10_000 else 3
    benchmark.pedantic(replay, args=(work,), rounds=rounds, warmup_rounds=1)
