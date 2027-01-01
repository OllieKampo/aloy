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

## 3. A weather station that calls in

A weather station sends its temperature whenever it likes, and a client
library calls your function with each value, on threads of its own. Write
`Station(quiet_after, saved=None)`, a context manager, with:

- `station.receive(value)`: what the library calls. It returns at once.
- `station.log`: a list of `(value, at)`, one for each value received, in
  order, where `at` is when it was received, as a `datetime` in UTC. None is
  missing once the block has ended.
- `station.events`: a list of strings. `"quiet"` is added when nothing has
  been received for `quiet_after` seconds, once, and `"back"` when a value
  comes after that.
- `station.now()`: the latest value and its age in seconds.

`saved` is a `(value, at)` pair from the log of the last run. It is what
`now()` gives, with its true age, until a value is received. It is not
logged again.

```python
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

from solution import Station

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source

hour = timedelta(hours=1)
with Station(0.2, saved=(18.5, datetime.now(UTC) - hour)) as station:
    value, age = station.now()
    assert value == 18.5 and 3600 <= age < 3610
    station.receive(20.0)
    time.sleep(0.6)
    assert station.events in (["quiet"], ["back", "quiet"], ["quiet", "back", "quiet"])
    station.events.clear()
    value, age = station.now()
    assert value == 20.0 and 0.5 < age < 5
    station.receive(20.0)
    time.sleep(0.1)
    assert station.events == ["back"]
    began = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        for number in range(400):
            pool.submit(station.receive, float(number))
    assert time.perf_counter() - began < 1
values = [value for value, _ in station.log]
assert values[:2] == [20.0, 20.0] and sorted(values[2:]) == list(range(400))
times = [at for _, at in station.log]
assert times == sorted(times) and all(at.utcoffset() == timedelta(0) for at in times)
assert datetime.now(UTC) - times[0] < timedelta(seconds=30)
print("pass")
```

## 4. A live page of a queue

Write `Feed(read, every)`, an async context manager. `read` is an async
function that asks a server how long its queue is. It can be slow, or raise.
While the block runs, it is called every `every` seconds.

`feed.watch()` is an async iterator, one for each client that has the page
open. It gives a `(length, up)` tuple as soon as there is one, and then
another each time that one of the two is different. `length` is the last that
is known, or `None`. `up` is whether the latest call worked. A client that is
slow to come back for the next gets the one that is true by then, and not
those that it missed. The iterator ends when the block does.

```python
import asyncio
from pathlib import Path

from solution import Feed

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source


async def main():
    server = {"length": 3, "up": True, "asked": 0}

    async def read():
        server["asked"] += 1
        if not server["up"]:
            raise ConnectionError("no route")
        return server["length"]

    seen, slow = [], []

    async def watch(into, pause):
        async for state in feed.watch():
            into.append(state)
            await asyncio.sleep(pause)

    async with Feed(read, every=0.02) as feed:
        clients = [
            asyncio.create_task(watch(seen, 0)),
            asyncio.create_task(watch(slow, 0.45)),
        ]
        await asyncio.sleep(0.2)
        assert seen == [(3, True)]
        for length in range(4, 9):
            server["length"] = length
            await asyncio.sleep(0.1)
        server["up"] = False
        await asyncio.sleep(0.2)
    await asyncio.wait_for(asyncio.gather(*clients), 2)
    assert seen == [(length, True) for length in range(3, 9)] + [(8, False)]
    assert slow[0] == (3, True) and slow[-1] == (8, False) and len(slow) <= 4
    asked = server["asked"]
    await asyncio.sleep(0.1)
    assert asked == server["asked"], "it stops with the block"

    server["up"] = False
    async with Feed(read, every=0.02) as feed:
        async for state in feed.watch():
            assert state == (None, False)
            break


asyncio.run(asyncio.wait_for(main(), 20))
print("pass")
```

## 5. Robots that come and go

Write `Fleet(every, quiet)`, a context manager for a program on threads. While
its `with` block runs, any thread can call:

- `fleet.join(name, read)`, as a robot connects. `read` asks it for its battery
  level. It takes no arguments, and can be slow, raise or never return.
- `fleet.leave(name)`, as it disconnects. It returns at once.
- `fleet.level(name)`, which returns at once with the last level that is known,
  or `None` if there is none or no such robot is there.

A robot is asked for its level as it joins, and from then on every `every`
seconds for as long as somebody wants to know it. Once `level` has not been
called for a robot for `quiet` seconds, the robot is left alone, until the
next call. One robot must not hold up another, whatever it does.

```python
import threading
import time
from pathlib import Path

from solution import Fleet

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source

asked = {"a": 0, "b": 0}


def reads(name):
    def read():
        asked[name] += 1
        return asked[name]

    return read


def until(ready):
    end = time.monotonic() + 5
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.005)


with Fleet(every=0.05, quiet=0.3) as fleet:
    assert fleet.level("a") is None
    fleet.join("stuck", threading.Event().wait)
    fleet.join("a", reads("a"))
    fleet.join("b", reads("b"))
    until(lambda: fleet.level("a") == 1)
    until(lambda: fleet.level("a") > 8)
    # Nobody has wanted to know the other's for longer than it takes.
    assert 1 <= asked["b"] <= 8
    before = asked["b"]
    until(lambda: fleet.level("a") > 12)
    assert asked["b"] == before
    assert fleet.level("b") == before
    until(lambda: fleet.level("b") > before + 2)

    began = time.monotonic()
    fleet.leave("stuck")
    fleet.leave("a")
    assert time.monotonic() - began < 0.1
    before = asked["a"]
    assert fleet.level("a") is fleet.level("stuck") is None
    time.sleep(0.2)
    assert asked["a"] <= before + 1
    threading.Thread(target=fleet.join, args=("a", reads("a"))).start()
    until(lambda: (fleet.level("a") or 0) > before)
total = sum(asked.values())
time.sleep(0.2)
assert sum(asked.values()) <= total + 1, "it stops with the block"
print("pass")
```

## 6. Keys that clients ask about

A service checks the signatures of its clients against keys that another
server publishes. That server changes them now and then. Write
`Keys(fetch, every, spare, trust)`, a context manager. `fetch` takes no
arguments and returns the keys, as a dict from an id to a secret. It can be
slow or raise. It is called every `every` seconds, the first time at once.

`keys.secret(key_id, wait)` returns the secret for an id, or `None` if there
is none. Any number of threads call it at once, with whatever ids their
clients send:

- An id that is known is answered at once.
- One that is not may be new, so the server is asked again before the answer
  is `None`. That takes at most `wait` seconds, and a call which can tell that
  the server will not be asked in that time does not wait at all.
- However many calls there are, and whatever they ask for, `fetch` is never
  called within `spare` seconds of when it was last called.
- Keys that the server has not confirmed for `trust` seconds are not to be
  used: every answer is then `None`, until it gives some again.

```python
import threading
import time
from pathlib import Path

from solution import Keys

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source

published = {"a": "secret-a"}
asked: list[float] = []
answered: list[float] = []
down = False


def fetch():
    asked.append(time.monotonic())
    if down:
        raise ConnectionError("no route")
    answered.append(asked[-1])
    return dict(published)


def until(ready):
    end = time.monotonic() + 5
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.005)


with Keys(fetch, every=0.6, spare=0.3, trust=1.5) as keys:
    until(lambda: keys.secret("a", wait=0.0) == "secret-a")
    began = time.monotonic()
    while time.monotonic() < asked[0] + 0.15:
        assert keys.secret("made up", wait=0.05) is None
    assert time.monotonic() - began < 0.25
    assert len(asked) == 1

    # A key that is new is found, by all who ask for it.
    published["b"] = "secret-b"
    found = []
    clients = [
        threading.Thread(target=lambda: found.append(keys.secret("b", wait=5.0)))
        for _ in range(8)
    ]
    for client in clients:
        client.start()
    for client in clients:
        client.join(5)
    assert found == ["secret-b"] * 8

    # A flood of ids that are made up costs the server little.
    end = time.monotonic() + 1.0
    calls = 0
    while time.monotonic() < end:
        assert keys.secret(f"made up {calls}", wait=0.01) is None
        calls += 1
    assert calls > 100
    assert all(b - a > 0.29 for a, b in zip(asked, asked[1:]))

    down = True
    until(lambda: keys.secret("a", wait=0.0) is None)
    assert 1.4 < time.monotonic() - answered[-1] < 2.5
    down = False
    until(lambda: keys.secret("a", wait=5.0) == "secret-a")
total = len(asked)
time.sleep(0.4)
assert len(asked) == total, "it stops with the block"
print("pass")
```

## 7. A service that says how its upstreams are

A service depends on several other servers, and whoever runs it must see
which of them works. Write `Watch(upstreams, every, count)`, a context
manager. `upstreams` is a dict from a name to a function with no arguments,
which returns that server's latest value and can raise or never return. Each
is called every `every` seconds, and one that takes longer than that has
failed.

- `watch.value(name)` returns the latest value at once, or `None`.
- `watch.ready()` says whether every server has given a value so far, for the
  load balancer. A server that fails after that changes nothing.
- `watch.down(limit)` returns the set of names of those that have failed
  `limit` times in a row or more, up to now. One that never returns fails
  again each time that it should have been called.
- `watch.page()` returns a JSON text for a status page: an object from each
  name to an object with `works`, `true` or `false`, and `error`, the message
  of the latest failure or `null` if there was none.
- `count(name, seconds, worked)` is called for each call of a server that has
  ended, or has run out of time, for the service's metrics. If it raises, all
  else goes on.

An outage puts one line in the log for a server, and not one for each call.

```python
import json
import logging
import threading
import time
from pathlib import Path

from solution import Watch

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source

lines: list[str] = []


class Handler(logging.Handler):
    def emit(self, record):
        if record.levelno >= logging.WARNING and "battery" in record.getMessage():
            lines.append(record.getMessage())


logging.getLogger().addHandler(Handler())
down, hung, hangs = False, threading.Event(), False
counted: list[tuple[str, float, bool]] = []
calls = 0


def battery():
    global calls
    calls += 1
    if down:
        raise ConnectionError("no route")
    return 81.5


def pose():
    if hangs:
        hung.wait()
    time.sleep(0.02)
    return (1.0, 2.0)


def count(name, seconds, worked):
    counted.append((name, seconds, worked))
    if name == "pose":
        raise ValueError("no such metric")


def until(ready):
    end = time.monotonic() + 5
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.005)


with Watch({"battery": battery, "pose": pose}, every=0.1, count=count) as watch:
    until(watch.ready)
    assert watch.value("battery") == 81.5
    assert watch.value("pose") == (1.0, 2.0)
    assert watch.down(1) == set()
    page = json.loads(watch.page())
    assert page["battery"] == {"works": True, "error": None}
    time.sleep(0.5)

    down = True
    until(lambda: watch.down(5) == {"battery"})
    assert watch.ready() and watch.value("battery") == 81.5
    page = json.loads(watch.page())
    assert page["battery"]["works"] is False
    assert "no route" in page["battery"]["error"]
    assert page["pose"] == {"works": True, "error": None}
    assert len(lines) == 1

    down, hangs = False, True
    until(lambda: watch.down(1) == {"pose"})
    until(lambda: watch.down(5) == {"pose"})
    assert json.loads(watch.page())["battery"]["works"] is True
    hung.set()
    hangs = False
    until(lambda: watch.down(1) == set())
    assert len(lines) == 1

seen = {name: [each for each in counted if each[0] == name] for name in page}
assert abs(len(seen["battery"]) - calls) <= 1
assert sum(not worked for _, _, worked in seen["battery"]) >= 5
timed_out = [seconds for _, seconds, worked in seen["pose"] if not worked]
assert 1 <= len(timed_out) <= 2
assert all(0.09 < seconds < 0.5 for seconds in timed_out)
assert all(0.015 < seconds < 0.1 for _, seconds, worked in seen["pose"] if worked)
print("pass")
```

## 8. A screen that shows another service's data

A service shows a value that another service measures. The value can be old
by the time it gets here, and whoever looks at it must see how old. Write
`Mirror(ask, every, limit)`, a context manager. `ask()` asks the other
service. It takes a while, and returns a dict with `value` and with `age`, how
many seconds before its answer that value was measured. It can raise. It is
called every `every` seconds.

- `mirror.hear(text)` takes a message that the other service sends as the
  value changes: the same dict, as JSON.
- `mirror.show()` returns at once a dict with `value`, with `age`, the seconds
  since the value was measured, and with `current`, which is `False` once that
  is `limit` or more. It returns `None` as long as there is no value.

A mirror can ask another mirror, and must then show the right age too. The
other service runs on several machines, and some are far behind: an answer
measured long before what is shown changes nothing.

```python
import json
import time
from pathlib import Path

from solution import Mirror

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source

measured, value, down = time.monotonic() - 2.0, "docked", False


def service():
    if down:
        raise ConnectionError("no route")
    time.sleep(0.03)
    answer = {"value": value, "age": time.monotonic() - measured}
    time.sleep(0.03)
    return answer


def until(ready):
    end = time.monotonic() + 5
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.005)


def check(mirror, value, slack=0.2):
    shown = mirror.show()
    assert shown["value"] == value
    age = time.monotonic() - measured
    assert age - 0.01 < shown["age"] < age + slack, (shown, age)
    assert shown["current"] is (shown["age"] < 3.0)


with Mirror(service, every=0.1, limit=3.0) as near:
    assert near.show() is None or near.show()["value"] == "docked"
    until(near.show)
    with Mirror(near.show, every=0.1, limit=3.0) as far:
        until(far.show)
        check(near, "docked")
        check(far, "docked")

        # One of its machines is behind.
        now, value, measured = measured, "left the dock", measured - 30.0
        time.sleep(0.3)
        value, measured = "docked", now
        check(near, "docked")

        # It can be reached no more, and what it said last grows old.
        down = True
        time.sleep(1.0)
        for mirror in (near, far):
            check(mirror, "docked")
            assert mirror.show()["current"] is False

        # Two messages that were held up on their way, and came together.
        value, measured = "docking", time.monotonic() - 0.02
        near.hear(json.dumps({"value": "moving", "age": 0.0}))
        near.hear(json.dumps({"value": "docking", "age": 0.02}))
        check(near, "docking")
        until(lambda: far.show()["value"] == "docking")
        check(far, "docking")
        assert far.show()["current"] is True
        near.hear(json.dumps({"value": "docking", "age": 3.5}))
        assert near.show()["current"] is False
print("pass")
```

## 9. A cockpit that shows parts of one message

A robot answers one request with a message of several values, and a weather
station says how strong the wind is. Write `Cockpit(ask_robot, ask_wind,
every)`, a context manager. `ask_robot()` returns a dict with `charge` and
`speed`, and `ask_wind()` a number. Both can take a while, and raise. Each is
called every `every` seconds, and no more often, whatever is shown.

- `cockpit.show(name)` returns at once what there is to say of `"charge"`,
  `"speed"` or `"range"`, which is `100 * charge / (1 + wind)`. That is a dict
  with `value`, with `age`, the seconds since the oldest number that went into
  the value got here, and with `problem`, which is `None`, or the exception if
  one of the requests that it needs has failed since. If there is no value,
  `value` and `age` are `None`.
- `cockpit.watch(name, callback)` calls `callback(value)` with the value there is,
  and then each time that it is another.

A message can lack one of its values. The others are to be shown as ever, and
for the one that it lacks there is no value.

```python
import threading
import time
from pathlib import Path

from solution import Cockpit

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source

state, wind = {"charge": 0.8, "speed": 1.5}, 1.0
calls = {"robot": 0, "wind": 0}


def ask_robot():
    calls["robot"] += 1
    if isinstance(state, Exception):
        raise state
    return dict(state)


def ask_wind():
    calls["wind"] += 1
    if isinstance(wind, Exception):
        raise wind
    return wind


def until(ready):
    end = time.monotonic() + 5
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.005)


with Cockpit(ask_robot, ask_wind, every=0.1) as cockpit:
    until(lambda: cockpit.show("range")["value"] == 40.0)
    seen, threads = [], set()

    def note(value):
        seen.append(value)
        threads.add(threading.current_thread())

    cockpit.watch("range", note)
    until(lambda: seen == [40.0])

    # However much is shown, each is asked ten times a second.
    before, begun = dict(calls), time.monotonic()
    while time.monotonic() - begun < 1.0:
        for name in ("charge", "speed", "range"):
            shown = cockpit.show(name)
            assert shown["problem"] is None and 0 <= shown["age"] < 0.3, shown
    for name, count in calls.items():
        assert 7 <= count - before[name] <= 12, (name, count - before[name])
    assert seen == [40.0]

    # Only the range needs the wind, and says so.
    wind = ConnectionError("no answer")
    until(lambda: cockpit.show("range")["problem"] is wind)
    time.sleep(0.5)
    shown = cockpit.show("range")
    assert shown["value"] == 40.0 and 0.5 < shown["age"] < 0.9, shown
    shown = cockpit.show("charge")
    assert shown["problem"] is None and shown["age"] < 0.3, shown

    # It goes on with the next number, from either.
    wind = 3.0
    until(lambda: cockpit.show("range")["value"] == 20.0)
    state = {"charge": 0.4, "speed": 1.0}
    until(lambda: cockpit.show("range")["value"] == 10.0)
    until(lambda: seen == [40.0, 20.0, 10.0])

    # A message that lacks a value.
    state = {"charge": 0.4}
    until(lambda: cockpit.show("speed")["value"] is None)
    assert cockpit.show("speed")["age"] is None
    assert cockpit.show("charge")["value"] == 0.4
    assert cockpit.show("range")["value"] == 10.0
    assert len(threads) == 1 and threading.main_thread() not in threads
print("pass")
```

## 10. A greenhouse that keeps its past

A greenhouse has two sensors. `ask_warmth()` and `ask_damp()` each return a
number, can take a while, and raise when the sensor does not answer. Write
`Greenhouse(ask_warmth, ask_damp, every, span)`, a context manager. Each sensor
is asked every `every` seconds.

- `house.report(within)` returns a dict with `warmth`, `damp` and `apart`, the
  seconds between the moments at which the two got here. Each was got at most
  `within` seconds ago: a sensor whose number is older is asked now, both at the
  same time. If one of them cannot be had, `report` raises `LookupError`, or
  any kind of it.
- `house.recent()` returns the warmths got in the last `span` seconds, oldest
  first, each time the sensor gave one.
- `house.batch()` returns what to store: a `(time, warmth)` tuple for each time
  the sensor gave a warmth, `time` being a `datetime` in UTC. None is in two
  batches and none is left out, unless over 1,000 wait, when the oldest go.

```python
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from solution import Greenhouse

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source

warmth, damp, wait = 20.0, 60.0, 0.0
calls = {"warmth": 0, "damp": 0}


def answer(name, value):
    calls[name] += 1
    time.sleep(wait)
    if isinstance(value, Exception):
        raise value
    return value


def until(ready):
    end = time.monotonic() + 5
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.005)


def house_of(every, span):
    return Greenhouse(
        lambda: answer("warmth", warmth), lambda: answer("damp", damp), every, span
    )


# Seldom asked, so a report has to ask.
with house_of(every=60.0, span=60.0) as house:
    until(lambda: calls == {"warmth": 1, "damp": 1} and len(house.recent()) == 1)
    time.sleep(0.3)
    report = house.report(within=30.0)
    assert (report["warmth"], report["damp"]) == (20.0, 60.0), report
    assert 0 <= report["apart"] < 0.2, report
    assert calls == {"warmth": 1, "damp": 1}, "there was no need to ask"
    warmth, damp, wait = 21.0, 61.0, 0.4
    begun = time.monotonic()
    report = house.report(within=0.2)
    assert time.monotonic() - begun < 0.75, "both are asked at the same time"
    assert (report["warmth"], report["damp"]) == (21.0, 61.0), report
    assert calls == {"warmth": 2, "damp": 2}
    assert house.recent() == [20.0, 21.0], "it is there at once"
    wait = 0.0

# One sensor has yet to answer.
damp = ConnectionError("no answer")
with house_of(every=0.05, span=0.6) as house:
    until(lambda: len(house.recent()) >= 3)
    try:
        house.report(within=10.0)
        raise AssertionError("there is no damp to report")
    except LookupError:
        pass
    damp = 62.0
    until(lambda: house.report(within=1.0)["damp"] == 62.0)

    # What failed is no warmth, and what is old is not recent.
    warmth = ConnectionError("no answer")
    time.sleep(0.3)
    assert 1 <= len(house.recent()) <= 8 and set(house.recent()) == {21.0}
    time.sleep(0.6)
    assert house.recent() == []

    stored = house.batch()
    assert len(stored) >= 3 and {value for _, value in stored} == {21.0}
    assert house.batch() == []
    for value in (22.0, 22.0, 23.0):
        before = calls["warmth"]
        warmth = value
        until(lambda: calls["warmth"] >= before + 4)
    warmth = ConnectionError("no answer")
    time.sleep(0.2)
    more = house.batch()
    assert {value for _, value in more} == {22.0, 23.0} and len(more) >= 8, more
    times = [at for at, _ in stored + more]
    assert times == sorted(set(times)), "each is there once, in order"
    assert all(at.utcoffset() == timedelta(0) for at in times)
    assert timedelta(0) <= datetime.now(UTC) - times[-1] < timedelta(seconds=1)
print("pass")
```

## 11. A depot of chargers

A depot has chargers that are all of one kind. `connect(address)` returns a
client for one of them. `client.read_status()` returns a dict with its `power`,
in watts, and its `volts`, and `client.read_meter()` a number of kilowatt hours.
Both can take a while, and raise when the charger does not answer. A charger also
says by itself whether a car is there: `client.on_car` is to be set to a function,
which the client calls with `True` or `False` from a thread of its own.

Write `Charger(address, connect)`, which connects as it is made and holds all
that is known of one charger. Its status is read every 0.1 s, and its meter every
0.5 s. Write `Depot()`, a context manager that reads any number of them:

- `depot.plug_in(charger)` begins to read one, and `depot.unplug(charger)` stops.
- `depot.show(charger)` returns a dict with its `amps`, which are its power by its
  volts, its `meter`, and its `car`. Each is the last that is known, or `None`. It
  never waits. The status is read once for the power and the volts.
- `depot.working()` returns a dict from a name for each thing that is read or
  told, such as `bay-1.meter` for the meter of the charger at `bay-1`, to whether
  its last read worked. What is told has worked once something was.

The meter of some chargers is broken. Write `NoMeter`, a kind of `Charger` whose
meter is never read, and is set with `charger.meter.push(...)` by hand.

```python
import threading
import time
from pathlib import Path

from solution import Charger, Depot, NoMeter

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source


class Client:
    def __init__(self, address):
        self.address, self.on_car = address, None
        self.power, self.meter = 2300.0, 10.0
        self.reads = {"status": 0, "meter": 0}

    def read_status(self):
        self.reads["status"] += 1
        if self.power is None:
            raise ConnectionError("no answer")
        return {"power": self.power, "volts": 230.0}

    def read_meter(self):
        self.reads["meter"] += 1
        return self.meter

    def tell(self, there):
        thread = threading.Thread(target=self.on_car, args=(there,))
        thread.start()
        thread.join()


def connect(address):
    clients[address] = Client(address)
    return clients[address]


def until(ready):
    end = time.monotonic() + 5
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.005)


clients = {}
one, two = Charger("bay-1", connect), Charger("bay-2", connect)
with Depot() as depot:
    nothing = {"amps": None, "meter": None, "car": None}
    assert depot.show(one) == nothing
    depot.plug_in(one)
    depot.plug_in(two)
    clients["bay-2"].power = 460.0
    until(lambda: depot.show(one) == {"amps": 10.0, "meter": 10.0, "car": None})
    until(lambda: depot.show(two) == {"amps": 2.0, "meter": 10.0, "car": None})
    clients["bay-2"].tell(True)
    assert depot.show(two)["car"] is True and depot.show(one)["car"] is None
    assert depot.working() == {
        "bay-1.status": True,
        "bay-1.meter": True,
        "bay-1.car": False,
        "bay-2.status": True,
        "bay-2.meter": True,
        "bay-2.car": True,
    }, depot.working()

    # One that stops answering keeps its last values, and the other its rate.
    clients["bay-1"].power = None
    until(lambda: not depot.working()["bay-1.status"])
    assert depot.show(one)["amps"] == 10.0
    before = dict(clients["bay-2"].reads)
    time.sleep(1.0)
    made = {name: clients["bay-2"].reads[name] - before[name] for name in before}
    assert 7 <= made["status"] <= 11 and 1 <= made["meter"] <= 3, made

    depot.unplug(one)
    assert set(depot.working()) == {"bay-2.status", "bay-2.meter", "bay-2.car"}
    before = dict(clients["bay-1"].reads)
    by_hand = NoMeter("bay-3", connect)
    depot.plug_in(by_hand)
    by_hand.meter.push(7.5)
    until(lambda: depot.show(by_hand)["amps"] == 10.0)
    assert depot.show(by_hand)["meter"] == 7.5
    time.sleep(0.6)
    assert clients["bay-3"].reads["meter"] == 0
    assert clients["bay-1"].reads == before, "it was unplugged"
    assert isinstance(by_hand, Charger)
print("pass")
```

## 12. Weather stations that are not always there

Weather stations answer over a radio link. `connect(address)` returns a client for
one, or raises `OSError` if the station does not answer. Both can take a while.
`client.read_wind()` returns the wind in metres per second, and
`client.disconnect()` frees the station for others, which it must be once the
program is done with it. A client breaks if it is disconnected during a read.

Write `Network(addresses, connect)`, a context manager that reads the wind at each
station every 0.1 s.

- To enter the block takes no time, even if a station does not answer. That one is
  tried again by itself, and less often the longer it takes, so as not to flood
  the link.
- `network.wind(address)` returns the last wind known, or `None`. It never waits.
- `network.trouble()` returns a dict from the address of each station whose last
  read, or last connection, failed to the exception that it raised.
- `network.retry(address)` tries to connect to a station now if it is not
  connected, waits for a new wind, and returns that, or `None` if it does not
  answer.
- As the block ends, each client is disconnected, once, and not during a read.

```python
import threading
import time
from pathlib import Path

from solution import Network

source = Path("solution.py").read_text()
assert "aloy.polling" in source and "Thread" not in source


class Client:
    def __init__(self, address):
        self.address, self.reading, self.gone = address, False, 0
        self.takes = 0.01

    def read_wind(self):
        assert not self.gone, "read after it was disconnected"
        self.reading = True
        time.sleep(self.takes)
        self.reading = False
        if self.address == "ridge" and broken:
            raise ValueError("garbled")
        return winds[self.address]

    def disconnect(self):
        assert not self.reading, "disconnected during a read"
        self.gone += 1


def connect(address):
    tries.append((address, time.monotonic()))
    if address in silent:
        time.sleep(0.3)
        raise OSError(f"{address} does not answer")
    clients.append(Client(address))
    return clients[-1]


def until(ready):
    end = time.monotonic() + 5
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.005)


winds = {"ridge": 9.0, "valley": 2.0, "coast": 12.0}
silent, broken, tries, clients = {"coast", "valley"}, False, [], []
network = Network(list(winds), connect)
assert not tries, "nothing is connected before the block"
begun = time.monotonic()
with network:
    assert time.monotonic() - begun < 0.2
    until(lambda: network.wind("ridge") == 9.0)
    assert network.wind("coast") is None
    until(lambda: set(network.trouble()) == {"coast", "valley"})
    assert isinstance(network.trouble()["coast"], OSError)

    # It is tried again, and not all the time.
    time.sleep(2.0)
    count = sum(address == "coast" for address, _ in tries)
    assert 2 <= count <= 4, count
    assert network.retry("coast") is None
    silent.discard("coast")
    assert network.retry("coast") == 12.0
    until(lambda: set(network.trouble()) == {"valley"})
    silent.discard("valley")
    until(lambda: network.wind("valley") == 2.0)

    # A read that fails is no reason to connect again.
    broken = True
    until(lambda: set(network.trouble()) == {"ridge"})
    assert isinstance(network.trouble()["ridge"], ValueError)
    assert network.wind("ridge") == 9.0
    broken = False
    until(lambda: not network.trouble())
    assert len(clients) == 3
    for client in clients:
        client.takes = 0.4
    time.sleep(0.2)
assert [client.gone for client in clients] == [1, 1, 1]
assert not any(thread.name.startswith("aloy") for thread in threading.enumerate())
print("pass")
```
