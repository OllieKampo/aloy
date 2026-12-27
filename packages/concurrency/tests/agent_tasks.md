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
