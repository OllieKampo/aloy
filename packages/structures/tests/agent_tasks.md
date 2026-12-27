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

## 4. Linked accounts

Write a class `Linker` that works out which accounts belong to one person.
Two accounts belong to the same person when they share an email address,
directly or through a chain of other accounts.

- `add(account, emails)` records an account, which is any hashable id,
  with a list of email addresses. Adding an account again adds the new
  emails to it.
- `same_person(a, b)` tells whether two accounts belong to the same person.
  It raises `KeyError` for an account that was never added.
- `people()` returns every person as a set of account ids, in a list
  ordered by each person's earliest added account.

A linker can hold 200,000 accounts and is asked `same_person` after every
`add`, so neither call may take time in proportion to the number of
accounts.

```python
import random
from pathlib import Path

from solution import Linker

source = Path("solution.py").read_text()
assert "aloy.structures" in source
assert "scipy" not in source and "networkx" not in source


def reference(adds):
    order, first_owner, links = [], {}, {}
    for account, emails in adds:
        if account not in links:
            links[account] = set()
            order.append(account)
        for email in emails:
            owner = first_owner.setdefault(email, account)
            links[account].add(owner)
            links[owner].add(account)
    seen, people = set(), []
    for account in order:
        if account not in seen:
            person, stack = set(), [account]
            while stack:
                member = stack.pop()
                if member not in person:
                    person.add(member)
                    stack.extend(links[member])
            seen |= person
            people.append(person)
    return people


linker = Linker()
linker.add("a1", ["ann@example.com"])
linker.add("a2", ["bob@example.com"])
linker.add("a3", ["ann@work.example", "ann@example.com"])
linker.add("a4", [])
assert linker.same_person("a1", "a3")
assert not linker.same_person("a1", "a2")
assert linker.same_person("a4", "a4")
linker.add("a2", ["ann@work.example"])
assert linker.same_person("a2", "a1")
try:
    linker.same_person("a1", "missing")
except KeyError:
    pass
else:
    raise AssertionError("an account never added must raise KeyError")
assert linker.people() == [{"a1", "a2", "a3"}, {"a4"}]
assert Linker().people() == []

rng = random.Random(4)
adds = [
    (
        rng.randrange(2_500),
        [f"user{rng.randrange(4_000)}@example.com" for _ in range(rng.randrange(3))],
    )
    for _ in range(3_000)
]
linker = Linker()
for account, emails in adds:
    linker.add(account, emails)
people = reference(adds)
assert linker.people() == people
person_of = {account: n for n, person in enumerate(people) for account in person}
accounts = list(person_of)
for _ in range(1_000):
    a, b = rng.choice(accounts), rng.choice(accounts)
    assert linker.same_person(a, b) == (person_of[a] == person_of[b])
print("pass")
```

## 5. A room's diary

Write a class `Diary` for one meeting room. Times are numbers, ints or
floats, and a booking from `start` to `end` holds the room from `start` up
to but not including `end`, so one that ends as another starts does not
clash with it.

- `book(start, end, title)` books the room and returns `True`, or books
  nothing and returns `False` if the booking would overlap one already
  made. It raises `ValueError` unless `end` is after `start`.
- `cancel(start, end, title)` removes that booking, and raises
  `ValueError` if there is none.
- `during(start, end)` returns the titles of the bookings that overlap a
  range, earliest first.
- `free(start, end)` returns the free periods inside a window as
  `(start, end)` tuples, in order, each as long as it can be.

A diary can hold 100,000 bookings, so no call may take time in proportion
to the number of bookings.

```python
import random
from pathlib import Path

from solution import Diary

source = Path("solution.py").read_text()
assert "aloy.structures" in source and "bisect" not in source
assert "import intervaltree" not in source and "from intervaltree" not in source

diary = Diary()
assert diary.book(540, 630, "planning")
assert diary.book(780, 840, "review")
assert diary.book(630, 660, "standup")  # starts as planning ends
assert not diary.book(600, 700, "interview")
assert not diary.book(839.5, 900, "late")
assert diary.during(600, 700) == ["planning", "standup"]
assert diary.during(660, 780) == []
assert diary.free(480, 1080) == [(480, 540), (660, 780), (840, 1080)]
assert diary.free(540, 660) == []
diary.cancel(630, 660, "standup")
assert diary.free(600, 700) == [(630, 700)]
for bad in [lambda: diary.cancel(630, 660, "standup"), lambda: diary.book(9, 9, "x")]:
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("a missing booking or an empty one must raise ValueError")
assert Diary().free(0, 60) == [(0, 60)]

rng = random.Random(11)
diary, booked = Diary(), []
for n in range(3_000):
    start = rng.randrange(100_000)
    end = start + rng.choice([15, 30, 45, 60, 90])
    clash = any(s < end and start < e for s, e, _ in booked)
    assert diary.book(start, end, f"m{n}") == (not clash)
    if not clash:
        booked.append((start, end, f"m{n}"))
    if booked and rng.random() < 0.1:
        diary.cancel(*booked.pop(rng.randrange(len(booked))))
booked.sort()
for _ in range(300):
    low = rng.randrange(100_000)
    high = low + rng.randrange(1, 2_000)
    found = [(s, e, t) for s, e, t in booked if s < high and low < e]
    assert diary.during(low, high) == [t for _, _, t in found]
    gaps, edge = [], low
    for s, e, _ in found:
        if s > edge:
            gaps.append((edge, s))
        edge = max(edge, e)
    if edge < high:
        gaps.append((edge, high))
    assert diary.free(low, high) == gaps
print("pass")
```

## 6. Call routing

Write a class `Router` for a telephone exchange. Prefixes and numbers are
strings, such as `"+44"` and `"+442079460000"`.

- `add(prefix, carrier)` sends the numbers that start with `prefix` to
  `carrier`, replacing any carrier the prefix had.
- `remove(prefix)` stops routing a prefix, and raises `KeyError` if it is
  not routed.
- `route(number)` returns the carrier of the longest routed prefix that
  starts `number`, or `None` if none does.
- `prefixes(start, limit)` returns at most `limit` routed prefixes that
  begin with `start`, in sorted order, for an operator typing a prefix.

A router can hold a million prefixes. `route` runs for every call placed
and `prefixes` for every key typed, so neither may take time in proportion
to the number of prefixes, nor `prefixes` to the number that begin with
`start`.

```python
import random
from pathlib import Path

from solution import Router

source = Path("solution.py").read_text()
assert "aloy.structures" in source and "bisect" not in source

router = Router()
router.add("+1", "north")
router.add("+44", "west")
router.add("+441481", "island")
router.add("+44", "east")
assert router.route("+441481720000") == "island"
assert router.route("+442079460000") == "east"
assert router.route("+1") == "north"
assert router.route("+999") is None
assert router.route("") is None
assert router.prefixes("+4", 10) == ["+44", "+441481"]
assert router.prefixes("+4", 1) == ["+44"]
assert router.prefixes("", 10) == ["+1", "+44", "+441481"]
assert router.prefixes("+5", 10) == []
router.remove("+441481")
assert router.route("+441481720000") == "east"
try:
    router.remove("+441481")
except KeyError:
    pass
else:
    raise AssertionError("removing a prefix that is not routed must raise KeyError")
router.add("", "default")
assert router.route("+999") == "default"

rng = random.Random(5)
reference, router = {}, Router()
for n in range(5_000):
    prefix = "+" + "".join(rng.choice("0123") for _ in range(rng.randrange(1, 6)))
    if prefix in reference and rng.random() < 0.3:
        router.remove(prefix)
        del reference[prefix]
    else:
        router.add(prefix, f"c{n}")
        reference[prefix] = f"c{n}"
for _ in range(2_000):
    number = "+" + "".join(rng.choice("0123") for _ in range(8))
    found = [prefix for prefix in reference if number.startswith(prefix)]
    expected = reference[max(found, key=len)] if found else None
    assert router.route(number) == expected
    start, limit = number[: rng.randrange(1, 5)], rng.randrange(5)
    under = sorted(prefix for prefix in reference if prefix.startswith(start))
    assert router.prefixes(start, limit) == under[:limit]
print("pass")
```

## 7. A latency monitor

Write a class `Latency` that summarises a service's response times, in
milliseconds, as they arrive.

- `Latency(window)` makes an empty monitor whose recent figures cover the
  last `window` response times, a whole number of 1 or more.
- `record(ms)` adds one response time, and `record_many(times)` adds any
  iterable of them, in order. Both raise `ValueError` for a time that is
  NaN or infinite, and `record_many` then adds none of its times.
- `recent()` returns a dict of figures over the last `window` times, or
  over every time if fewer have arrived: `"mean"`, `"stdev"`, the sample
  standard deviation, `"p95"`, the 95th percentile, interpolated between
  the two nearest ranks as NumPy does by default, and `"max"`.
- `overall()` returns a dict of figures over every time recorded:
  `"count"`, `"mean"`, `"stdev"`, `"min"` and `"max"`.
- `combine(other)` adds another monitor's times to this one's overall
  figures, as when several servers report to one dashboard. Its recent
  figures stay as they were, and `other` does not change.

`recent()` and `overall()` are asked only once two times have arrived. A
monitor records a million times an hour, so `record` may not take time in
proportion to the window, nor `overall` to the number of times recorded.

```python
import math
import random
from pathlib import Path

from solution import Latency

source = Path("solution.py").read_text()
assert "aloy.structures" in source
assert "statistics" not in source and "numpy" not in source and "deque" not in source

RECENT = ("mean", "stdev", "p95", "max")
OVERALL = ("count", "mean", "stdev", "min", "max")


def agrees(got, times, keys):
    ordered = sorted(times)
    count = len(ordered)
    mean = math.fsum(ordered) / count
    rank = 0.95 * (count - 1)
    low = math.floor(rank)
    high = min(low + 1, count - 1)
    want = {
        "count": count,
        "mean": mean,
        "stdev": math.sqrt(math.fsum((t - mean) ** 2 for t in ordered) / (count - 1)),
        "p95": ordered[low] + (ordered[high] - ordered[low]) * (rank - low),
        "min": ordered[0],
        "max": ordered[-1],
    }
    assert sorted(got) == sorted(keys), got
    for key in keys:
        assert math.isclose(got[key], want[key], rel_tol=1e-9), (key, got, want)


monitor = Latency(3)
monitor.record(10)
monitor.record_many([20, 30.0, 40])
agrees(monitor.recent(), [20, 30, 40], RECENT)  # mean 30, stdev 10, p95 39
agrees(monitor.overall(), [10, 20, 30, 40], OVERALL)
for bad in ([50, math.nan], [math.inf]):
    try:
        monitor.record_many(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("a time that is NaN or infinite must raise ValueError")
try:
    monitor.record(-math.inf)
except ValueError:
    pass
else:
    raise AssertionError("a time that is NaN or infinite must raise ValueError")
agrees(monitor.recent(), [20, 30, 40], RECENT)
agrees(monitor.overall(), [10, 20, 30, 40], OVERALL)

other = Latency(5)
other.record_many(iter([5, 15]))
monitor.combine(other)
agrees(monitor.overall(), [10, 20, 30, 40, 5, 15], OVERALL)
agrees(monitor.recent(), [20, 30, 40], RECENT)
agrees(other.overall(), [5, 15], OVERALL)

rng = random.Random(9)
monitor, times = Latency(50), []
for n in range(5_000):
    if rng.random() < 0.1:
        batch = [rng.lognormvariate(4, 0.5) for _ in range(rng.randrange(1, 30))]
        monitor.record_many(batch)
        times.extend(batch)
    else:
        time = rng.lognormvariate(4, 0.5)
        monitor.record(time)
        times.append(time)
    if n % 50 == 1:
        agrees(monitor.recent(), times[-50:], RECENT)
        agrees(monitor.overall(), times, OVERALL)
print("pass")
```

## 8. A pump's pressure

A pump reports its pressure in bar, sometimes many times a second and
sometimes not for a minute. Write a class `Pressure` that watches it as it
runs, and a function `steepest_fall` that searches its log.

- `Pressure(seconds)` makes an empty monitor of the last `seconds` seconds,
  a number above 0.
- `record(bar)` adds a reading that arrives now.
- `recent()` returns a dict of figures over the readings of the last
  `seconds` seconds, as of this call: `"count"`, `"mean"`, `"max"` and
  `"trend"`, the least-squares slope of the pressure against time, in bar
  per second. It returns `None` when there are no such readings, and
  `"trend"` is `None` while all of them arrived at the same moment. The
  four figures are always over the same readings, though the clock runs on
  while `recent()` works.
- `steepest_fall(log, seconds)` takes a list of `(time, bar)` tuples in time
  order, whose times are seconds since 1970. For each entry it finds the
  trend, as above, over the `seconds` seconds up to that entry, and it
  returns the time of the entry where the trend was lowest, or `None` if no
  entry has a trend.

A reading exactly `seconds` old no longer counts. Now is what
`time.monotonic()` returns. The check puts its own clock in its place, so
do not import the function by name. Pumps run for years, so memory may grow
only with the readings of the last `seconds` seconds.

```python
import math
import random
import time
from fractions import Fraction
from pathlib import Path

now, tick, moments = 5_000.0, 0.0, []


def monotonic():
    """A clock that runs on by `tick` seconds each time it is read."""
    global now
    now += tick
    moments.append(now)
    return now


time.monotonic = monotonic

from solution import Pressure, steepest_fall

source = Path("solution.py").read_text()
assert "aloy.structures" in source
assert "statistics" not in source and "numpy" not in source and "deque" not in source


def trend(kept):
    xs, ys = [Fraction(t) for t, _ in kept], [Fraction(bar) for _, bar in kept]
    x, y = sum(xs) / len(xs), sum(ys) / len(ys)
    spread = sum((a - x) ** 2 for a in xs)
    if spread == 0:
        return None
    return float(sum((a - x) * (b - y) for a, b in zip(xs, ys)) / spread)


def figures(readings, seconds, moment):
    kept = [(t, bar) for t, bar in readings if moment - t < seconds]
    if not kept:
        return None
    bars = [bar for _, bar in kept]
    return {
        "count": len(kept),
        "mean": math.fsum(bars) / len(kept),
        "max": max(bars),
        "trend": trend(kept),
    }


def same(a, b):
    if a is None or b is None:
        return a is b
    if isinstance(b, dict):
        return sorted(a) == sorted(b) and all(same(a[key], b[key]) for key in b)
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def agrees(got, readings, seconds):
    want = figures(readings, seconds, now)
    assert same(got, want), (got, want)


pump, readings = Pressure(10), []
assert pump.recent() is None
for step, bar in [(0, 8), (0, 6.5), (4, 7), (3, 5), (2.5, 4), (1, 3)]:
    now += step
    pump.record(bar)
    readings.append((now, bar))
    agrees(pump.recent(), readings, 10)
for step in [2, 1.5, 2.5, 3, 0.5, 1]:  # the pump has gone quiet
    now += step
    agrees(pump.recent(), readings, 10)
assert pump.recent() is None
pump.record(9)
assert pump.recent() == {"count": 1, "mean": 9, "max": 9, "trend": None}

rng = random.Random(8)
pump, readings = Pressure(2.5), []
for _ in range(3_000):
    now += rng.choice([0, 0.125, 0.25, 0.25, 0.5, 3])
    if rng.random() < 0.8:
        readings.append((now, rng.uniform(2, 9)))
        pump.record(readings[-1][1])
    else:
        agrees(pump.recent(), readings[-200:], 2.5)

pump, readings = Pressure(3), []
for _ in range(100):
    now += rng.choice([0.25, 0.5, 1])
    readings.append((now, rng.uniform(2, 9)))
    pump.record(readings[-1][1])
    # The clock runs on while the figures are read, and they must all be
    # right for one of its readings.
    tick, moments = 0.25, []
    got = pump.recent()
    tick = 0.0
    assert any(same(got, figures(readings[-50:], 3, at)) for at in moments), got

assert steepest_fall([], 60) is None
assert steepest_fall([(1.7e9, 5), (1.7e9, 4), (1.7e9 + 60, 1)], 60) is None
assert steepest_fall([(0, 9), (1, 5), (2, 4), (3, 3)], 2) == 1
log, start = [], 1_766_000_000.0
for _ in range(2_000):
    start += rng.choice([0, 0.5, 1, 1, 2, 40])
    log.append((start, rng.uniform(2, 9)))
found = []
for index, (at, _) in enumerate(log):
    recent = log[max(0, index - 200) : index + 1]
    slope = trend([(t, bar) for t, bar in recent if at - t < 15])
    if slope is not None:
        found.append((slope, at))
assert steepest_fall(log, 15) == min(found)[1]
print("pass")
```
