# aloy-polling

A fresh local copy of remote state, with its age and status.

> **Status: skeleton.** No public API yet. `Source`, `Reading`, `Poller`,
> `derive`, `snapshot`, `SourceGroup`, `Collector` and `ManualClock` are
> planned for 0.1.

## Use it when

- You fetch the same thing again and again from a robot, a sensor, an IoT
  device or another service, and want the latest value on hand.
- Every value must say how old it is and whether the last fetch worked.
- A service has to answer its own clients quickly from data it polls
  elsewhere.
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
import aloy.polling

print(aloy.polling.__version__)
```

[Why it is designed this way](../../docs/polling.md), with worked examples
for FastAPI and gRPC. Every public name is listed in [`API.txt`](API.txt).
Changes are in the [changelog](CHANGELOG.md).
