# aloy-concurrency

Channels with `select`, atomics and locks, for threads and asyncio.

> **Status: in development.** `Channel` works between threads. `select`,
> `tick`, `CancelToken`, `AtomicInt`, `AtomicRef`, `RWLock`,
> `ConcurrentMap` and the calls for asyncio are planned for 0.1.

## Use it when

- Threads hand each other work, one by one or in batches, and must stop
  cleanly once it is done: `close()` a `Channel` and every loop over it ends.
- A slow consumer needs only the newest values: a `Channel` can drop its oldest.
- A thread must wait for whichever of several queues has something first.
- A thread and an asyncio task need to pass values through one queue.
- Many threads and tasks must stop on one signal, or share one deadline.
- You are on free-threaded Python and need a counter, a reference or a
  dictionary update to happen in one atomic step.
- Many readers and an occasional writer share one structure.

## Not when

- One producer and one consumer on threads is all you have, and speed does not
  matter: `queue.Queue` already does that.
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

## Speed

On Linux with Python 3.14, passing values one way with no limit or a limit
of 100, `Channel` is 3.0x to 6.2x as fast as `queue.Queue` with the GIL and
7.0x to 11x as fast without it ([figures](benches/README.md)). With the GIL,
`queue.SimpleQueue` is faster still one way, but has no limit and no
`close`. When two threads answer each other, `Channel` is the fastest.

[Why it is designed this way](../../docs/concurrency.md). Every public name is
in [`API.txt`](API.txt), and changes are in the [changelog](CHANGELOG.md).
