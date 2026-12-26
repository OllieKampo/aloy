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

## 2. A gripper that is told to close

Write `Gripper(ask, send)`, a context manager. `ask()` asks a robot's gripper
for its state, a dict such as `{"width": 40.0, "moving": False}`. It takes
about 20 ms, and the gripper answers one such question at a time.
`send(command)` sends it a command, and returns before it has begun to act.

While the `with` block runs, the state is asked for ten times a second. In
the block, any thread can call:

- `gripper.state(max_age)`: a state that is at most `max_age` seconds old. If
  many threads call it at once, that costs one question at most.
- `gripper.close(limit)`: send `"close"`, wait until the gripper has
  stopped moving, and return its width. A state from before the command does
  not count. Raise `TimeoutError` if it is still moving after `limit`
  seconds. If `ask()` fails after the command, raise what it raised or a
  `TimeoutError`.

```python
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from solution import Gripper

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source


class Robot:
    """Closes at 100 mm/s, from the moment that it is told to."""

    def __init__(self, jammed=False):
        self.jammed, self.began, self.asked = jammed, None, 0
        self.lost = False
        self.asking = threading.Lock()

    def ask(self):
        assert self.asking.acquire(blocking=False), "one question at a time"
        self.asked += 1
        width, moving = 40.0, False
        if self.began is not None:
            gone = time.perf_counter() - self.began
            width = max(5.0, 40.0 - 100.0 * gone)
            moving = self.jammed or width > 5.0
        time.sleep(0.02)
        self.asking.release()
        if self.lost and self.began is not None:
            raise ConnectionError("no route to the robot")
        return {"width": width, "moving": moving}

    def send(self, command):
        assert command == "close"
        self.began = time.perf_counter()


robot = Robot()
with Gripper(robot.ask, robot.send) as gripper, ThreadPoolExecutor(50) as pool:
    assert gripper.state(1.0) == {"width": 40.0, "moving": False}
    time.sleep(0.25)
    before = robot.asked
    states = [pool.submit(gripper.state, 0.0) for _ in range(50)]
    assert all(state.result()["width"] == 40.0 for state in states)
    assert robot.asked - before <= 5
    began = time.perf_counter()
    assert gripper.close(5.0) == 5.0
    assert 0.35 <= time.perf_counter() - began < 0.8
asked = robot.asked
time.sleep(0.3)
assert robot.asked == asked, "it stops with the block"

robot = Robot(jammed=True)
with Gripper(robot.ask, robot.send) as gripper:
    assert gripper.state(1.0)["width"] == 40.0
    began = time.perf_counter()
    try:
        gripper.close(0.5)
    except TimeoutError:
        assert 0.45 < time.perf_counter() - began < 0.8
    else:
        raise AssertionError("it was still moving")

robot = Robot()
robot.lost = True
with Gripper(robot.ask, robot.send) as gripper:
    assert gripper.state(1.0)["width"] == 40.0
    try:
        width = gripper.close(0.5)
    except (ConnectionError, TimeoutError):
        pass
    else:
        raise AssertionError(f"nothing has told it that the width is {width}")
print("pass")
```
