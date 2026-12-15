# aloy-concurrency: design

The agreed design of `aloy-concurrency`, with the reasoning behind it. It is the reference for building the package. [`design.md`](design.md) holds the rules every package shares.

`aloy-concurrency` passes work between threads and tasks, waits on several sources at once, and guards shared state on free-threaded Python.

## What it holds

| Name | What it is |
| --- | --- |
| `Channel` | A queue that passes values between threads and asyncio tasks. It is bounded or unbounded, and it can be closed |
| `select`, `select_async` | Wait on several channels and receive from whichever is ready first |
| `tick`, `after` | Channels that receive on a timer, repeatedly or once |
| `AtomicInt`, `AtomicRef` | A counter and a reference that change in one atomic step |
| `RWLock` | A lock that admits many readers or one writer |
| `ConcurrentMap` | A dictionary whose read-change-write operations are atomic |
| `synchronized` | A decorator that runs a function or method under a lock |
| `ChannelClosed` | The error a closed channel raises, a subclass of RuntimeError |

## In use

```python
from aloy.concurrency import Channel, select, tick

commands = Channel()
stop = Channel()
heartbeat = tick(1.0)                          # receives once a second

while True:
    source, value = select(commands, heartbeat, stop)
    if source is stop:
        break
    if source is commands:
        handle(value)
    else:
        send_heartbeat()
```

```python
jobs = Channel(capacity=100)
results = Channel()

def worker():
    for job in jobs:                           # ends when jobs is closed and drained
        results.send(process(job))

for item in items:
    jobs.send(item)                            # blocks while 100 are waiting
jobs.close()
```

```python
frames = Channel(capacity=10)

def camera_thread():                           # a blocking producer
    while running:
        frames.send(grab_frame())

async def publisher():                         # an async consumer of the same channel
    async for frame in frames:
        await publish(frame)
```

```python
from aloy.concurrency import AtomicInt, ConcurrentMap, RWLock

served = AtomicInt()
served.add(1)                                        # one atomic step
served.value

hits = ConcurrentMap()
hits.update("home", lambda n: n + 1, default=0)      # read, change and write as one step
session = hits.get_or_insert(user_id, make_session)

routes = RWLock()
with routes.read():                                  # many readers at once
    ...
with routes.write():                                 # one writer, alone
    ...
```

## Why it is designed this way

- **Channels are the centrepiece.** Python's threading cannot wait on two queues at once, and no queue in the standard library serves a thread and an asyncio task together. Nothing maintained fills either gap for threads.
- **A channel is unbounded unless given a capacity.** A capacity gives back-pressure: a sender waits while the channel is full.
- **`close()` ends a channel cleanly.** Sending to a closed channel raises `ChannelClosed`. Receivers get what is left, and then iteration ends.
- **`select` receives from whichever channel is ready first.** It returns the channel and the value, raises `TimeoutError` when a timeout passes, skips closed channels, raises `ChannelClosed` once every channel is closed, and never starves one channel in favour of another. Waiting to send on several channels is a later candidate.
- **Every blocking call has an async twin on the same object.** `send_async`, `receive_async`, `select_async` and `async for` follow the pattern `aloy-polling` uses.
- **Timers are channels.** `tick(interval)` and `after(delay)` make "wait for a message or for time to pass" an ordinary `select`.
- **Atomics replace a lock around one number.** On free-threaded Python `count += 1` is not safe, and a lock around it is slow. `AtomicInt` holds a 64-bit integer. `AtomicRef` holds any object and offers compare-and-set.
- **`RWLock` prefers writers.** A waiting writer holds back new readers, so a stream of readers cannot starve it. The lock is not reentrant, and both sides take a timeout.
- **`ConcurrentMap` exists for compound steps.** A plain dict is already safe for single operations. This map adds `update` and `get_or_insert`, which read, change and write a value as one step. The function passed in must not touch the map itself.
- **`synchronized` is plain Python.** It is a convenience and needs no Rust.
- **Rust has a real job here.** Waiting on several channels correctly is hard to build from Python's locks, and a mature Rust library already does it.

The rivals were checked on 13 December 2026. ft_utils is at 0.2.0, released on 22 September 2026, and cereggii at 1.0.1, released on 21 August 2026. Each has about 70 stars. Neither has a channel type or a way to wait on several queues. [pygolang](https://pypi.org/project/pygolang/0.0.0.dev4), which has channels and `select` for threads, last released in January 2022. Since Python 3.13 the standard `queue.Queue` can be shut down cleanly, so closing is not a gap by itself. One check remains before this package is built: whether any maintained library that bridges a queue between threads and asyncio also offers `select`.
