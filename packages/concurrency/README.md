# aloy-concurrency

Channels with `select`, atomics and locks, for threads and asyncio.

> **Status: skeleton.** No public API yet. `Channel`, `select`, `tick`,
> `CancelToken`, `AtomicInt`, `AtomicRef`, `RWLock` and `ConcurrentMap`
> are planned for 0.1.

## Use it when

- A thread must wait for whichever of several queues has something first.
- A thread and an asyncio task need to pass values through one queue.
- Many threads and tasks must stop on one signal, or share one deadline.
- You are on free-threaded Python and need a counter, a reference or a
  dictionary update to happen in one atomic step.
- Many readers and an occasional writer share one structure.

## Not when

- One producer and one consumer on threads is all you have:
  `queue.Queue` already does that.
- You need a rate limiter or a publish and subscribe hub: neither is here.
- You need a job on a timer with retries and health: use `aloy-polling`.

## Install

```sh
pip install aloy-concurrency
```

Python 3.12 or later, including free-threaded builds. No dependencies.

## Example

```python
import aloy.concurrency

print(aloy.concurrency.__version__)
```

[Why it is designed this way](../../docs/concurrency.md). Every public name
is listed in [`API.txt`](API.txt). Changes are in the
[changelog](CHANGELOG.md).
