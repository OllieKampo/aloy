"""PriorityQueue against its rivals, on replayed search and job-queue traces.

    just bench structures

Each workload is a trace of queue calls, recorded once from a fixed seed and
replayed against every implementation, so all of them do the same work.
Priorities never tie, so every implementation pops the same items in the same
order, and each replay's result is checked against the trace before it is
timed. Each replay is written the way that library's own documentation would
have a user write it, with the work inlined rather than behind helper
functions, which favours the rivals.

- search: the calls Dijkstra's algorithm makes on a random graph with eight
  edges per node, one push for each node found or improved and one pop for
  each node settled. Every call is a single push or pop.
- jobs: a job queue that starts full, then for 100 ticks takes single calls
  to add, re-prioritise and cancel jobs in random order, and takes every job
  that is due at the end of each tick.

The gate is twice the speed of pqdict and heapdict. The heapq idiom, as the
heapq documentation writes it, and rheaps are reported whatever they show.
"""

from __future__ import annotations

import functools
import itertools
import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from typing import Any

import pytest

from aloy.structures import PriorityQueue

SIZES = [1_000, 100_000]
TICKS = 100


@dataclass(frozen=True)
class Trace:
    """Calls to replay, and the pops they must give.

    A push is ``(item, priority)``. In ``search`` a pop is ``None``. In
    ``jobs`` a cancel is ``(item, None)`` and taking what is due by ``now``
    is ``(None, now)``. ``load`` fills the queue before the first call.
    """

    load: list[tuple[Any, float]]
    calls: list[Any]
    pops: list[tuple[Any, float]]


@functools.cache
def search_trace(size: int) -> Trace:
    """Record Dijkstra's algorithm on a random graph of ``size`` nodes."""
    rng = random.Random(size)
    graph = [
        [(rng.randrange(size), rng.uniform(1.0, 2.0)) for _ in range(8)]
        for _ in range(size)
    ]
    best = {0: 0.0}
    settled: set[int] = set()
    heap = [(0.0, 0)]
    calls: list[Any] = [(0, 0.0)]
    pops = []
    while heap:
        distance, node = heappop(heap)
        if node in settled or best[node] != distance:
            continue
        settled.add(node)
        calls.append(None)
        pops.append((node, distance))
        for neighbour, weight in graph[node]:
            found = distance + weight
            if neighbour not in settled and found < best.get(neighbour, math.inf):
                best[neighbour] = found
                heappush(heap, (found, neighbour))
                calls.append((neighbour, found))
    return checked(Trace([], calls, pops))


@functools.cache
def jobs_trace(size: int) -> Trace:
    """Record a job queue of about ``size`` jobs over ``TICKS`` ticks."""
    rng = random.Random(size)
    horizon = 100.0  # each tick is 1.0, so about 1% of the jobs fall due
    names = (f"job-{n}" for n in itertools.count())
    queued: dict[str, float] = {}
    order: list[str] = []  # the queued jobs, for picking one at random
    where: dict[str, int] = {}
    heap: list[tuple[float, str]] = []
    calls: list[Any] = []
    pops: list[tuple[Any, float]] = []

    def push(job: str, deadline: float) -> None:
        if job not in queued:
            where[job] = len(order)
            order.append(job)
        queued[job] = deadline
        heappush(heap, (deadline, job))

    def drop(job: str) -> None:
        del queued[job]
        last = order.pop()
        if last != job:
            order[where[job]] = last
            where[last] = where[job]
        del where[job]

    now = 0.0
    load = [(next(names), rng.uniform(0.0, horizon)) for _ in range(size)]
    for job, deadline in load:
        push(job, deadline)
    for _ in range(TICKS):
        cancels = size // 200
        changes = [0] * (size // 50) + [1] * cancels
        changes += [2] * (size - len(queued) + cancels)
        rng.shuffle(changes)
        for change in changes:
            if change == 1:
                job = rng.choice(order)
                drop(job)
                calls.append((job, None))
            else:
                job = rng.choice(order) if change == 0 else next(names)
                deadline = now + rng.uniform(0.0, horizon)
                push(job, deadline)
                calls.append((job, deadline))
        now += 1.0
        calls.append((None, now))
        while heap and heap[0][0] <= now:
            deadline, job = heappop(heap)
            if queued.get(job) == deadline:
                drop(job)
                pops.append((job, deadline))
    return checked(Trace(load, calls, pops))


def checked(trace: Trace) -> Trace:
    """Refuse a trace with a tie, which rivals may break in different orders."""
    pushed = [priority for _, priority in trace.load]
    pushed += [call[1] for call in trace.calls if call is not None and None not in call]
    assert len(set(pushed)) == len(pushed), "a priority repeats: change the seed"
    return trace


def search_aloy(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a search trace on an aloy PriorityQueue."""
    queue: PriorityQueue[int, float] = PriorityQueue()
    popped = []
    for call in trace.calls:
        if call is None:
            popped.append(queue.pop())
        else:
            queue.push(call[0], call[1])
    return popped


def jobs_aloy(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a job-queue trace on an aloy PriorityQueue."""
    queue = PriorityQueue(trace.load)
    popped = []
    for item, priority in trace.calls:
        if item is None:
            popped += queue.pop_through(priority)
        elif priority is None:
            queue.remove(item)
        else:
            queue.push(item, priority)
    return popped


def search_heapq(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a search trace on the heapq documentation's idiom."""
    heap: list[list[Any]] = []
    entries: dict[Any, list[Any]] = {}
    removed = "<removed-task>"
    counter = itertools.count()
    popped = []
    for call in trace.calls:
        if call is None:
            while True:
                priority, _, item = heappop(heap)
                if item is not removed:
                    del entries[item]
                    break
            popped.append((item, priority))
        else:
            item, priority = call
            if item in entries:
                entries.pop(item)[-1] = removed
            entry = [priority, next(counter), item]
            entries[item] = entry
            heappush(heap, entry)
    return popped


def jobs_heapq(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a job-queue trace on the heapq documentation's idiom."""
    counter = itertools.count()
    heap = [[priority, next(counter), item] for item, priority in trace.load]
    heapify(heap)
    entries = {entry[2]: entry for entry in heap}
    removed = "<removed-task>"
    popped = []
    for item, priority in trace.calls:
        if item is None:
            while heap and heap[0][0] <= priority:
                due, _, task = heappop(heap)
                if task is not removed:
                    del entries[task]
                    popped.append((task, due))
        elif priority is None:
            entries.pop(item)[-1] = removed
        else:
            if item in entries:
                entries.pop(item)[-1] = removed
            entry = [priority, next(counter), item]
            entries[item] = entry
            heappush(heap, entry)
    return popped


def search_pqdict(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a search trace on pqdict."""
    from pqdict import pqdict

    queue = pqdict()
    popped = []
    for call in trace.calls:
        if call is None:
            popped.append(queue.popitem())
        else:
            queue[call[0]] = call[1]
    return popped


def jobs_pqdict(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a job-queue trace on pqdict."""
    from pqdict import pqdict

    queue = pqdict(trace.load)
    popped = []
    for item, priority in trace.calls:
        if item is None:
            while queue and queue.topitem()[1] <= priority:
                popped.append(queue.popitem())
        elif priority is None:
            del queue[item]
        else:
            queue[item] = priority
    return popped


def search_heapdict(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a search trace on heapdict."""
    from heapdict import heapdict

    queue = heapdict()
    popped = []
    for call in trace.calls:
        if call is None:
            popped.append(queue.popitem())
        else:
            queue[call[0]] = call[1]
    return popped


def jobs_heapdict(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a job-queue trace on heapdict."""
    from heapdict import heapdict

    queue = heapdict(trace.load)
    popped = []
    for item, priority in trace.calls:
        if item is None:
            while queue and queue.peekitem()[1] <= priority:
                popped.append(queue.popitem())
        elif priority is None:
            del queue[item]
        else:
            queue[item] = priority
    return popped


def search_rheaps(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a search trace on rheaps, keeping each item's handle."""
    from rheaps import DaryArrayAddressableHeap

    heap = DaryArrayAddressableHeap(4)
    handles: dict[Any, Any] = {}
    popped = []
    for call in trace.calls:
        if call is None:
            priority, item = heap.pop()
            del handles[item]
            popped.append((item, priority))
        else:
            item, priority = call
            handle = handles.get(item)
            if handle is None:
                handles[item] = heap.insert(priority, item)
            elif priority < heap.key(handle):
                heap.decrease_key(handle, priority)
            else:
                heap.delete(handle)
                handles[item] = heap.insert(priority, item)
    return popped


def jobs_rheaps(trace: Trace) -> list[tuple[Any, Any]]:
    """Replay a job-queue trace on rheaps, keeping each item's handle."""
    from rheaps import DaryArrayAddressableHeap

    heap = DaryArrayAddressableHeap(4)
    handles = {item: heap.insert(priority, item) for item, priority in trace.load}
    popped = []
    for item, priority in trace.calls:
        if item is None:
            while heap and heap.peek()[1] <= priority:
                due, task = heap.pop()
                del handles[task]
                popped.append((task, due))
        elif priority is None:
            heap.delete(handles.pop(item))
        else:
            handle = handles.get(item)
            if handle is None:
                handles[item] = heap.insert(priority, item)
            elif priority < heap.key(handle):
                heap.decrease_key(handle, priority)
            else:
                heap.delete(handle)
                handles[item] = heap.insert(priority, item)
    return popped


REPLAYS: dict[str, dict[str, Callable[[Trace], list[tuple[Any, Any]]]]] = {
    "search": {
        "aloy": search_aloy,
        "heapq": search_heapq,
        "pqdict": search_pqdict,
        "heapdict": search_heapdict,
        "rheaps": search_rheaps,
    },
    "jobs": {
        "aloy": jobs_aloy,
        "heapq": jobs_heapq,
        "pqdict": jobs_pqdict,
        "heapdict": jobs_heapdict,
        "rheaps": jobs_rheaps,
    },
}
TRACES = {"search": search_trace, "jobs": jobs_trace}


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("workload", list(REPLAYS))
@pytest.mark.parametrize("rival", list(REPLAYS["search"]))
def test_replay(benchmark: Any, rival: str, workload: str, size: int) -> None:
    if rival not in ("aloy", "heapq"):
        pytest.importorskip(rival, reason="install the bench group")
    trace = TRACES[workload](size)
    replay = REPLAYS[workload][rival]
    assert replay(trace) == trace.pops
    benchmark.group = f"{workload}, {size:,} items"
    rounds = 20 if size < 10_000 else 3
    benchmark.pedantic(replay, args=(trace,), rounds=rounds, warmup_rounds=1)
