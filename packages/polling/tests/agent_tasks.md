# First-use tasks: aloy-polling

Problems for the `first-use-tester` agent, which solves them with only the
installed package to read. A task states a problem and never names the type
that solves it, so finding the right tool is part of the test.

For each task, write the solution as `solution.py` in an empty folder, save
the task's check beside it as `check.py`, and run `python check.py` there.
It prints `pass`, or stops at the first assertion that fails. Every task
uses aloy-polling, and starts no thread of its own; the check looks for that.

## 1. A robot's status page

Write `StatusPage(reads, every)`, a context manager. `reads` is a dict from a
name to a function that asks a robot for one value. Such a function takes no
arguments, and can be slow, raise or never return.

While the `with` block runs, each function is called every `every` seconds,
the first time at once. One that never returns must not hold up the others,
or the end of the block.

`page.show()` can be called at any time, in or after the block, and never
waits for a robot. It returns a dict from each name to a tuple of:

- the last value that the function returned, or `None` if it has returned
  nothing yet;
- how many seconds ago that value arrived, or `None` if none has;
- the exception that the latest call raised, or `None` if it raised none. A
  call that has taken longer than `every` seconds counts as one that raised
  a `TimeoutError`.

```python
import threading
import time
from pathlib import Path

from solution import StatusPage

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source

levels = iter(range(1000))
fault = OSError("no route")
stuck = threading.Event()
answers = [1.5]


def pose():
    if answers:
        return answers.pop()
    raise fault


reads = {"battery": lambda: next(levels), "pose": pose, "arm": stuck.wait}
page = StatusPage(reads, every=0.05)
assert page.show() == dict.fromkeys(reads, (None, None, None))
with page:
    time.sleep(1.0)
    began = time.perf_counter()
    shown = page.show()
    leaving = time.perf_counter()
    assert leaving - began < 0.05
assert time.perf_counter() - leaving < 0.5
value, age, error = shown["battery"]
assert 5 <= value <= 21 and 0 <= age < 0.5 and error is None
value, age, error = shown["pose"]
assert value == 1.5 and 0.5 < age < 1.5 and error is fault
value, age, error = shown["arm"]
assert value is None and age is None and isinstance(error, TimeoutError)

time.sleep(0.3)
value, age, error = page.show()["battery"]
assert next(levels) <= value + 2 and age > 0.25, "it stops with the block"
stuck.set()
print("pass")
```
