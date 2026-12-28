# aloy-concurrency

Channels with `select`, atomics and locks, for threads and asyncio.

> **Status: in development.** All but `RWLock` and `ConcurrentMap` works.

## Use it when

- Threads hand each other work, one by one or in batches, and must stop
  cleanly once it is done: `close()` a `Channel` and every loop over it ends.
- A slow consumer needs only the newest values: a `Channel` can drop its oldest.
- A thread must wait on several queues, a timer and a stop signal: use `select`.
- Threads and asyncio tasks share a queue: await `receive_async`, and so on.
- Many workers must stop on one signal, or share one deadline: a `CancelToken`.
- Threads share a counter, or an object that is read often and replaced now and
  then: `AtomicInt` and `AtomicRef` change in one atomic step.
- A dictionary must change in one atomic step on free-threaded Python, or many
  readers share it with an occasional writer.

## Not when

- Threads pass a few values, and speed does not matter: use `queue.Queue`.
- Values must pass between processes: use `multiprocessing.Queue`.
- You need a rate limiter or a publish and subscribe hub: neither is here. For
  jobs on a timer, with retries and health, use `aloy-polling`.

## Install

```sh
pip install aloy-concurrency
```

Python 3.12 or later, including free-threaded builds. No dependencies.

## Example

```python
import threading

from aloy.concurrency import Channel

jobs: Channel[int] = Channel(capacity=100)
results: Channel[int] = Channel()


def worker() -> None:
    for job in jobs:  # ends once jobs is closed and empty
        results.send(job * job)


threading.Thread(target=worker).start()
jobs.send(2)  # waits while 100 are waiting
jobs.close()
print(results.receive())  # 4
```

With no limit, on Linux with Python 3.14, `Channel` is 6x as fast as `queue.Queue`
between threads, and at least 3.5x as fast as janus and culsans from a thread to a
task. With the GIL `queue.SimpleQueue` is faster still, but has no limit or `close`
([figures](benches/README.md)). See [the design](../../docs/concurrency.md),
[every public name](API.txt) and [every change](CHANGELOG.md).
