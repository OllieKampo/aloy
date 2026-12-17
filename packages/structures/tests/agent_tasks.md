# First-use tasks: aloy-structures

Problems for the `first-use-tester` agent, which solves them with only the
installed package to read. A task states a problem and never names the type
that solves it, so finding the right tool is part of the test.

For each task, write the solution as `solution.py` in an empty folder, save
the task's check beside it as `check.py`, and run `python check.py` there.
It prints `pass`, or stops at the first assertion that fails. Every task
uses aloy-structures and not `heapq`; the check looks for that.

## 1. A job scheduler

Write `run(events)`, which replays a list of scheduling events in order:

- `("add", job, time)` schedules `job`, a string, to run at `time`, a
  number. If the job is already waiting, it moves to the new time.
- `("cancel", job)` stops a waiting job from running. Cancelling a job that
  is not waiting does nothing.
- `("tick", now)` runs every waiting job whose time is at or before `now`,
  earliest first. Jobs with equal times run in the order they were added,
  and moving a job to a different time counts as adding it again. Adding a
  waiting job at the time it already has changes nothing.

Return one list per tick: the jobs that ran at that tick, in the order they
ran. Schedules can hold 100,000 jobs, so no event may take time in
proportion to the number waiting.

```python
from pathlib import Path

from solution import run

source = Path("solution.py").read_text()
assert "aloy.structures" in source and "heapq" not in source

assert run([]) == []
assert run(
    [
        ("add", "backup", 5),
        ("add", "email", 2),
        ("add", "report", 2),
        ("tick", 1),
        ("add", "email", 9),
        ("cancel", "report"),
        ("cancel", "missing"),
        ("add", "index", 5.0),
        ("add", "backup", 5),
        ("tick", 5),
        ("cancel", "backup"),
        ("add", "email", 9),
        ("tick", 100),
        ("tick", 200),
    ]
) == [[], ["backup", "index"], ["email"], []]
assert run(
    [("add", "a", 3), ("add", "b", 3), ("add", "a", 4), ("add", "a", 3), ("tick", 3)]
) == [["b", "a"]]
print("pass")
```

## 2. The cheapest route

Write `cheapest_path(graph, start, goal)`. `graph` maps every node to a dict
of its neighbours and the cost of the edge to each, a number of 0 or more.
Return the cheapest path from `start` to `goal` as a list of nodes, from
`start` to `goal` inclusive, or `None` if `goal` cannot be reached. Where
several paths cost the least, return any one of them. Graphs can have a
million edges.

```python
import heapq
import math
import random
from pathlib import Path

from solution import cheapest_path

source = Path("solution.py").read_text()
assert "aloy.structures" in source and "heapq" not in source


def least_cost(graph, start, goal):
    settled, frontier = set(), [(0, start)]
    while frontier:
        cost, node = heapq.heappop(frontier)
        if node == goal:
            return cost
        if node not in settled:
            settled.add(node)
            for neighbour, step in graph[node].items():
                heapq.heappush(frontier, (cost + step, neighbour))
    return None


graph = {
    "a": {"b": 4, "c": 1},
    "b": {"d": 1},
    "c": {"b": 2, "d": 5},
    "d": {},
    "e": {"a": 1},
}
assert cheapest_path(graph, "a", "d") == ["a", "c", "b", "d"]
assert cheapest_path(graph, "a", "a") == ["a"]
assert cheapest_path(graph, "a", "e") is None

rng = random.Random(7)
graph = {
    node: {rng.randrange(2_000): rng.uniform(1, 10) for _ in range(8)}
    for node in range(2_000)
}
for goal in rng.sample(range(2_000), 20):
    path, expected = cheapest_path(graph, 0, goal), least_cost(graph, 0, goal)
    if expected is None:
        assert path is None
    else:
        assert path[0] == 0 and path[-1] == goal
        cost = sum(graph[a][b] for a, b in zip(path, path[1:]))
        assert math.isclose(cost, expected)
print("pass")
```

## 3. An auction's top bids

Write `winners(events, k)`, which replays an auction's events in order:

- `("bid", bidder, amount)` sets the bidder's bid, replacing any earlier
  one.
- `("withdraw", bidder)` removes the bidder's bid. Withdrawing a bid that
  does not exist does nothing.

Return the `k` highest bids as `(bidder, amount)` tuples, highest first, or
every bid if there are fewer than `k`. Equal bids rank in the order they
were placed; changing a bid's amount counts as placing it again, but
repeating the same amount does not.

```python
from pathlib import Path

from solution import winners

source = Path("solution.py").read_text()
assert "aloy.structures" in source and "heapq" not in source

events = [
    ("bid", "ann", 50),
    ("bid", "bob", 70),
    ("bid", "cat", 50.0),
    ("bid", "dan", 90),
    ("withdraw", "dan"),
    ("withdraw", "eve"),
    ("bid", "ann", 50),
    ("bid", "bob", 40),
    ("bid", "fay", 50),
    ("bid", "gus", 60),
    ("bid", "gus", 50),
]
assert winners(events, 3) == [("ann", 50), ("cat", 50), ("fay", 50)]
assert winners(events, 10) == [
    ("ann", 50),
    ("cat", 50),
    ("fay", 50),
    ("gus", 50),
    ("bob", 40),
]
assert winners(events, 0) == []
assert winners([], 3) == []
print("pass")
```
