# aloy-polling

A fresh local copy of remote state, with its age and status.

> **Status: in development.** `Source`, `Reading`, `Poller` and
> `ManualClock` work, but for `subscribe` and the idle timeout. `derive`,
> `snapshot`, `SourceGroup` and `Collector` are planned for 0.1 too.

## Use it when

- You fetch the same thing again and again from a robot, a sensor, an IoT
  device or another service, and want the latest value on hand: a `Poller`
  keeps each `Source` fetched.
- Every value must say how old it is and whether the last fetch worked: a
  `Reading` does.
- Some callers cannot use an old value: `get(max_age=...)` and `refresh()`
  fetch now, once for all who ask, and `wait_for(...)` waits for a value.
- Values also arrive unasked, over MQTT or a stream: `push` stores each.
- Something must follow each change: iterate over `updates()`.
- You want to test such code without waiting: move a `ManualClock` by hand.
- A service has to answer its clients quickly from data it polls elsewhere.
- You need this from threads, from asyncio, or from both at once.

## Not when

- You want to cache the result of a function call by its arguments: use
  cachebox or advanced-caching.
- A job must run at a time of day or on a calendar: use a job scheduler.
- Readings must be shared between processes: use an external store.

## Install

```sh
pip install aloy-polling
```

Python 3.12 or later, including free-threaded builds. No dependencies.

## Example

```python
from aloy.polling import Poller, Source


def read_battery() -> float:
    return 81.5  # ask the robot, which can be slow or fail


battery = Source(read_battery, interval=10.0, timeout=2.0)
with Poller(battery) as poller:  # or `async with`, on asyncio
    poller.wait_until_ready(timeout=5.0)
    ...  # serve requests, each of which reads the battery without waiting:
    reading = battery.latest()
    if reading.status != "empty":
        print(reading.value, reading.age, reading.status)  # 81.5 4.2 fresh
```

[Why it is designed this way](../../docs/polling.md), with worked examples
for FastAPI and gRPC. Every public name is listed in [`API.txt`](API.txt).
Changes are in the [changelog](CHANGELOG.md).
