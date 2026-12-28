# First-use tasks: aloy-concurrency

Problems for the `first-use-tester` agent, which solves them with only the
installed package to read. A task states a problem and never names the type
that solves it, so finding the right tool is part of the test.

For each task, write the solution as `solution.py` in an empty folder, save
the task's check beside it as `check.py`, and run `python check.py` there.
It prints `pass`, or stops at the first assertion that fails. Every task
uses aloy-concurrency, and neither `queue` nor a lock of its own; the check
looks for that.

## 1. Readings into a database

Write `Recorder(insert, batch, limit)`, a context manager. Any number of
threads call `recorder.record(reading)`, and one background thread stores the
readings by calling `insert(readings)`, which can be slow. `readings` is a
list of at most `batch` of them, in the order they were recorded.

A reading is stored as soon as `insert` is free: nothing waits for a batch to
fill up. While `insert` is busy, at most `limit` readings are kept waiting,
and `record` waits for room beyond that.

Leaving the `with` block stores every reading that has been recorded, and
returns once `insert` has finished. After that, `record` raises an error.

```python
import threading
from pathlib import Path

from solution import Recorder

source = Path("solution.py").read_text()
assert "aloy.concurrency" in source
assert "import queue" not in source and "Lock(" not in source
assert "Condition(" not in source

stored, busy, free = [], threading.Event(), threading.Event()


def insert(readings):
    stored.append(list(readings))
    busy.set()
    assert free.wait(20)


with Recorder(insert, batch=3, limit=5) as recorder:
    recorder.record(0)
    assert busy.wait(20)  # the first is stored alone, and at once
    for reading in range(1, 6):
        recorder.record(reading)  # these five fit
    late = threading.Thread(target=recorder.record, args=(6,))
    late.start()
    late.join(0.2)
    assert late.is_alive()  # and one more waits for room
    free.set()
    late.join(20)
    assert not late.is_alive()

assert stored[0] == [0]
assert [reading for batch in stored for reading in batch] == list(range(7))
assert max(map(len, stored)) == 3
try:
    recorder.record(7)
except Exception:
    pass
else:
    raise AssertionError("record worked after the block had ended")

counts = []
with Recorder(lambda readings: counts.append(len(readings)), 50, 100) as recorder:
    threads = [
        threading.Thread(target=lambda: [recorder.record(n) for n in range(1000)])
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
assert sum(counts) == 4000 and max(counts) <= 50
print("pass")
```

## 2. One clerk, several duties

Write `Clerk(ship, restock, report, every)`, a context manager with one
background thread, which makes every call to these three functions. Any number
of threads call `clerk.order(item)` and `clerk.give_back(item)`, and neither
waits for the clerk.

The clerk calls `ship(item)` for each order and `restock(item)` for each item
given back, both in the order they came, and `report()` every `every` seconds,
at a steady rate, whether or not there is anything else to do. However many
orders are waiting, an item given back waits for no more than a few of them.

Leaving the `with` block stops the clerk. It finishes the call it is in and
makes no more, though orders may be left, and does not wait for the next
report.

```python
import threading
import time
from pathlib import Path

from solution import Clerk

source = Path("solution.py").read_text()
assert "aloy.concurrency" in source
for own in ("import queue", "Lock(", "Condition(", "Event(", "sleep(", "Timer("):
    assert own not in source, own

calls, threads, started = [], set(), threading.Event()
gate = threading.Event()


def note(what):
    def call(*item):
        threads.add(threading.get_ident())
        calls.append((what, *item))
        started.set()
        assert gate.wait(20)

    return call


# A quiet duty beside a busy one. The first order holds the clerk up.
with Clerk(note("ship"), note("restock"), note("report"), every=3600) as clerk:
    for item in range(1000):
        clerk.order(item)
    assert started.wait(20)
    clerk.give_back("cup")
    gate.set()
    deadline = time.monotonic() + 20
    while ("restock", "cup") not in calls:
        assert time.monotonic() < deadline
        time.sleep(0.001)
assert calls.index(("restock", "cup")) < 10
shipped = [call[1] for call in calls if call[0] == "ship"]
assert shipped == list(range(len(shipped)))
assert threads and threading.get_ident() not in threads and len(threads) == 1

# Reports come at a steady rate with nothing else to do, and leaving is prompt.
times = []
with Clerk(print, print, lambda: times.append(time.monotonic()), every=0.1):
    time.sleep(1.05)
assert 8 <= len(times) <= 10, len(times)
began = time.monotonic()
with Clerk(print, print, print, every=3600):
    pass
assert time.monotonic() - began < 5

# It stops with orders left over.
done = []
with Clerk(lambda item: (time.sleep(0.02), done.append(item)), print, print, 3600) as c:
    for item in range(1000):
        c.order(item)
    time.sleep(0.1)
assert 1 <= len(done) < 500
count = len(done)
time.sleep(0.1)
assert len(done) == count
print("pass")
```
