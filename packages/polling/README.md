# aloy-polling

A fresh local copy of remote state, with its age and status.

> **Status: in development.** All that is named below works. Not released yet.

## Use it when

- You fetch the same thing again and again from a robot, a sensor, an IoT
  device or another service, and want the latest value on hand: a `Poller`
  keeps each `Source` fetched.
- Every value must say how old it is and whether the last fetch worked: a
  `Reading` does, also of a value that other services passed on (`Fetched`) or
  that is computed from several (`derive`). `snapshot` reads several together.
- Some callers need a new value: `get(max_age=...)` and `refresh()` fetch now,
  once for all who ask, and `wait_for(...)` waits for one.
- Values also arrive unasked, over MQTT or a stream: `push`. Or code must act on
  each change, or needs past values: `subscribe`, `updates()` or a `Collector`.
- You have several devices of a kind: a `SourceGroup` class declares the sources
  of each. They come and go with `poller.add` and `remove`, or are polled only when
  someone looks, with `idle_timeout`. In tests, a `ManualClock` moves by hand.
- A service, on threads or asyncio, answers from data it polls. Its clients
  cannot flood the upstream, with `cooldown`, nor get data too old to trust, with
  `expires_after`. `poller.health()` answers probes, and `on_fetch` feeds metrics.

## Not when

- You want to cache calls by their arguments: use cachebox or advanced-caching.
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

[Why it is designed this way](../../docs/polling.md), with FastAPI and gRPC
examples. All public names: [`API.txt`](API.txt). [Changelog](CHANGELOG.md).
