# aloy-concurrency: design

The agreed design of `aloy-concurrency`, with the reasoning behind it. It is the reference for building the package. [`design.md`](design.md) holds the rules every package shares.

`aloy-concurrency` passes work between threads and tasks, waits on several sources at once, and guards shared state on free-threaded Python.

## What it holds

| Name | What it is |
| --- | --- |
| `Channel` | A queue that passes values between threads and asyncio tasks. It is bounded or unbounded, and it can be closed |
| `select`, `select_async` | Wait on several channels and tokens, and receive from whichever is ready first |
| `tick` | A channel that receives on a timer, at a fixed rate |
| `CancelToken` | A flag that is set once, by a call or by a timeout, and wakes every thread and task waiting on it |
| `AtomicInt`, `AtomicRef` | A counter and a reference that change in one atomic step |
| `RWLock` | A lock that admits many readers or one writer |
| `ConcurrentMap` | A dictionary whose read-change-write operations are atomic |
| `ChannelClosed` | The error a closed channel raises, a subclass of `RuntimeError` |

## In use

```python
from aloy.concurrency import CancelToken, Channel, select, tick

commands = Channel()
stop = CancelToken()
heartbeat = tick(1.0)                          # receives once a second

while True:
    source, value = select(commands, heartbeat, stop)
    if source is stop:                         # stop.cancel() was called, on any thread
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
frames = Channel(capacity=1, overflow="drop_oldest")

def camera_thread():                           # a blocking producer, never held up
    while running:
        frames.send(grab_frame())

async def publisher():                         # an async consumer of the same channel
    async for frame in frames:                 # always the newest frame
        await publish(frame)
```

```python
from aloy.concurrency import AtomicInt, AtomicRef, ConcurrentMap, RWLock

served = AtomicInt()
served.add(1)                                        # one atomic step
served.value

config = AtomicRef(load_config())
config.value                                         # readers take no lock
config.update(lambda old: replace(old, debug=True))  # swap in a changed copy

hits = ConcurrentMap()
hits.update_value("home", lambda n: n + 1, default=0)   # read, change and write as one step
session = hits.get_or_insert(user_id, make_session)

index = RWLock()
with index.read():                                   # many readers at once
    ...
with index.write():                                  # one writer, alone
    ...
```

## Channels

| Call | What it does |
| --- | --- |
| `Channel(capacity=None, *, overflow="wait")` | Makes a channel. With no capacity it is unbounded |
| `send(value)`, `send_async(value)` | Adds a value, waiting while the channel is full |
| `receive()`, `receive_async()` | Takes the oldest value, waiting while the channel is empty |
| `receive_many(limit)`, `receive_many_async(limit)` | Waits for one value, then takes whatever else is there, up to `limit`, as a list |
| `for value in channel`, `async for value in channel` | Receives until the channel is closed and empty |
| `close()`, `closed` | Ends the channel, and says whether it has ended |
| `len(channel)` | How many values are waiting |

- **A channel is unbounded unless given a capacity.** A capacity gives back-pressure: a sender waits while the channel is full.
- **A full channel can drop instead.** `overflow="drop_oldest"` makes room by dropping the value that has waited longest, so the sender is never held up. With a capacity of 1 the channel holds the newest value alone, which suits camera frames and sensor readings. To drop the new value instead, send with `timeout=0` and catch the `TimeoutError`. `send` does not say when it has dropped a value, and dropping without a capacity raises `ValueError`, since such a channel is never full.
- **A capacity is at least 1.** `Channel(capacity=0)` raises `ValueError`. Zero means unbounded to `queue.Queue` and a direct hand-over to Go, so neither guess is taken.
- **Each value goes to one receiver.** Values leave in the order they were sent. Which of several waiting receivers takes the next one is not promised.
- **`close()` ends a channel cleanly.** Sending to a closed channel raises `ChannelClosed`, and so does a send that was already waiting for room. Receivers get what is left, and then iteration ends and `receive` raises `ChannelClosed`. Closing twice does no harm.
- **`receive_many` is for batches.** A database insert or a model call takes many values at once, and this collects them without waiting for a full batch. There is no `send_many`, against the usual rule on bulk forms: a timeout halfway through could not say what had been sent.
- **A channel is always true.** An empty one has a length of 0, but `if channel:` asks only whether there is a channel.
- **A channel stays in its process.** It cannot be copied or pickled.

## Waiting on several at once

`select` waits on any number of channels and tokens, and returns `(source, value)`. For a token the value is `None`. `select_async` is its twin for tasks, and the two share the order of choices described below.

- **A set token always comes first.** A worker told to stop does so before it takes another job, however many are waiting.
- **No channel is starved.** Among the channels that are ready, `select` takes from the one it has gone longest without choosing. A quiet channel is served within as many calls as there are channels, whatever the backlog beside it, and a test sees the same order every time. Each channel remembers when it was last chosen, so threads that select on the same channels share the order.
- **Closed channels are skipped.** `select` goes on with the rest, as a program that merges the output of several workers needs. It raises `ChannelClosed` once every channel is closed and empty. Ticks and tokens do not count towards that, or a loop with a heartbeat would never end.
- **With no channel but ticks it waits on.** `select(heartbeat, stop)` is a loop on a timer that stops at once when told to. It raises `ChannelClosed` only if every tick is closed and there is no token.
- **A stop signal is a token, not a closed channel.** In Go a closed channel is always ready, which is how a stop reaches everyone. Here `CancelToken` does that job, and closing means only that no more values will come.
- **The value has a type when every channel shares it.** Otherwise a type checker sees `Any`. A union of the types would make `if source is commands: handle(value)` an error in both mypy and pyright, since neither can tell the value's type from its source.

Waiting to send on several channels is a later candidate.

## Stopping and time limits

A `CancelToken` carries one fact to any number of threads and tasks: stop. A value sent to a channel reaches one receiver, so stopping ten workers through a channel takes ten sends.

```python
token = CancelToken(timeout=5.0)               # sets itself after 5 s

token.cancel()                                 # or set it now. Calling it again does no harm
token.cancelled                                # True once it is set
token.remaining                                # seconds left, for an outbound call's timeout

while not token.wait(1.0):                     # a loop that stops promptly
    refresh()

source, value = select(results, token)         # one limit over many receives
```

- **A token is set once and stays set.** There is no way to clear it, so nobody can miss it.
- **A timeout makes it a deadline.** `remaining` counts down to 0.0. It is 0.0 once the token is set, however that came about, and `None` while a token with no timeout is not. One token passed down through a request gives every step the time that is left.
- **`wait` answers rather than raises.** `wait(timeout)` returns whether the token is set, as `threading.Event` does. `wait_async` is its twin.
- **There is no `after`.** `CancelToken(timeout=...)` does its job, and unlike a channel that receives once, it can be waited on again.

## Ticks

`tick(interval)` returns a `Channel` that receives at a fixed rate. Each value is the time the tick was due, by `time.monotonic()`.

- **The rate does not drift.** Each tick is due one interval after the last was due, and the first is due one interval after the call.
- **Missed ticks are not saved up.** A receiver that falls behind gets one tick, not a backlog, and the next is due on schedule. The one it gets is the latest to fall due, not the first it missed, so its time is never older than one interval.
- **Nothing runs behind it.** Whoever waits on a tick works out when it is due, so there is no thread to stop, and a tick that is no longer wanted is simply dropped. A tick cannot be sent to: `send` raises `TypeError`. `close()` ends it, and with it a loop over it on another thread.
- **A tick wakes its receiver on time.** Windows ends most waits up to 16 ms late, and macOS 70 ms or more, to save power. A wait for a tick uses a finer timer on both, and so does a `select` that has one among its sources. A `timeout` and a token's deadline do not, since a limit that is a little late does no harm.
- **On a task, a tick is as late as asyncio's own timers.** In 99% of cases that was at most 4 ms on Linux, 5 on an Intel Mac and 16 to 19 on Windows, much as for `asyncio.sleep`. A finer wait would take a hidden thread behind every event loop, which a heartbeat does not need.
- **A test passes its own channel.** Code that takes its heartbeat as an argument is given an ordinary `Channel` in a test, which sends when it likes. No fake clock is needed.
- **A tick is a signal, not a job.** Work that needs a timeout, retries or health on a schedule belongs to `aloy-polling`.

## What it guarantees

- **Nothing is lost when a wait ends early.** A receive that times out, is cancelled or is interrupted has taken nothing, and its value is there for the next receiver. A send that ends early has not sent, with one exception: to wake a task runs Python code of asyncio's, and if Ctrl-C comes just then, the error follows a value that has been sent. The same holds for `select`. A waiter that is woken takes the value itself, and none is handed to it, so a waiter that has gone holds nothing to lose. A task whose event loop has stopped is passed over for the next in line. If the loop stops for good after the task is woken and before it runs, the next in line sleeps on until that task is thrown away. `asyncio.run` leaves no such task, since it cancels those that are left before it closes its loop.
- **Every blocking call has an async twin on the same object.** The names end in `_async`, as in `aloy-polling`. One channel serves threads and tasks at once, and tasks on several event loops. asyncio is the one event loop supported, and uvloop counts.
- **A blocking call on a running event loop is an error.** It raises `RuntimeError` and names the async twin, since it would freeze the loop. It raises even when a value is ready, so a test finds the mistake. A call that can never wait is allowed: a send to a channel that is unbounded or drops, and any call with `timeout=0`. The cells of a notebook run on an event loop, so there too a call is awaited, and the error says so.
- **A task that never has to wait still gives way.** A thread can send faster than a task receives, and each receive then ends at once. A task that loops over the channel would never let another run: in a trial, a timer beside it stood still for as long as the thread kept sending. So once the tasks of an event loop have gone on for some 10 ms without a wait, the next call lets the others have a turn first. If its values suddenly take longer to handle, that is up to eight values late. A call with `timeout=0` never does.
- **One rule for `timeout`.** Every call that waits for a channel, a token or an `RWLock` takes one, in seconds, and raises `TimeoutError` at the limit. With none it waits for as long as it takes, and with 0 it does not wait. A negative one raises `ValueError`, as in `aloy-polling`. `CancelToken.wait` is the exception, since its return value says what happened.
- **Ctrl-C ends a wait.** A call that blocks the main thread raises `KeyboardInterrupt` promptly, on every system.
- **Ctrl-C leaves no `RWLock` held.** If a signal's handler raises in the very moment that a lock is taken, Python 3.14 can skip the end of the `with` statement, and any version that of an `async with`. A `threading.Lock` or an `asyncio.Lock` then stays held. An `RWLock` is let go once the object that took it is thrown away, which is at the latest when the error and its traceback are. A `ConcurrentMap` has no lock, and a key that a function was at work on is free again, whenever the error comes.

## Shared state

| Call | What it does |
| --- | --- |
| `AtomicInt(value=0)`, `AtomicRef(value)` | Holds a 64-bit integer, or a reference to one object |
| `value` | What it holds, to read only |
| `add(delta)` | Adds to an `AtomicInt`, and returns the new value. `delta` goes by position |
| `set(value)` | Replaces the value, and returns the one it replaced |
| `compare_and_set(expected, new)` | Replaces the value if it is `expected`, and returns whether it was |
| `update(fn)` | Replaces the value with `fn(value)`, and returns the new one |
| `RWLock()` | Makes a lock that nobody holds |
| `with lock.read():`, `async with lock.read_async():` | Holds it beside other readers |
| `with lock.write():`, `async with lock.write_async():` | Holds it alone |
| `ConcurrentMap(items=(), **kwargs)` | Makes a map, as `dict` does. It has every call of a dict |
| `update_value(key, fn, *, default=...)` | Replaces a value with `fn(value)`, and returns the new one |
| `get_or_insert(key, make)` | Returns the value, which a missing key gets from `make()` |
| `map.copy()` | Returns a plain dict of what the map holds at one moment |

- **Atomics replace a lock around one value.** `count += 1` is not safe between threads, and a lock around it takes two to four times as long. `add` raises `OverflowError` and changes nothing if the sum does not fit in 64 bits.
- **Every change returns a value of its own.** No other thread can come between the change and what it returns. So `add` hands out numbers, and `set(0)` reads a counter and resets it in one step.
- **`value` is read-only.** `count.value += 1` would read and write in two steps and lose counts, so it raises an error that points to `add`.
- **An `AtomicInt` is not a number.** `count += 1`, `count > 5` and `count == 5` raise `TypeError` and name the right call. An atomic equals only itself, as any object that changes should, so the last would always be false and hide a mistake.
- **`AtomicRef` compares by identity.** `compare_and_set` expects the very object that was read, not one that equals it. `update` refuses an `async def` function, as the map does, since every reader would get a coroutine and not the settings.
- **`update` may run `fn` more than once.** It runs it again if another thread got in first, so `fn` must have no side effects. If `fn` raises, nothing changes.
- **Settings that are read often belong in an `AtomicRef`.** Readers take no lock, and a writer swaps in a changed copy. The object is in a slot of a Python class, so to read it costs as much as any attribute. `RWLock` is for a structure too large to copy.
- **Readers and writers take turns.** A waiting writer holds back new readers, so a stream of readers cannot starve it. Once a writer has finished, the readers that wait by then go before the next writer, so a stream of writers cannot starve them either. In a trial of 1.2 s beside four busy writers, a reader got in twice with readerwriterlock's writer-first lock, and 1,868 times with this one.
- **A lock is taken once.** A thread or task that asks for a lock it holds gets a `RuntimeError`, even to read twice. A second read would work until a writer came in between, and then wait for itself for ever. There is no way to turn a read lock into a write lock for the same reason: two readers who both tried would wait for each other.
- **A plain `Lock` is often faster.** An `RWLock` takes about twice as long to take and give back, so it pays only when reads would hold each other up. With the GIL, that is when they wait, as for a file. Reads that only run Python take turns anyway. On a free-threaded build it is also when each takes more than about 1 µs: there, four threads whose reads took 4 µs got through them three to five times as fast as with a `Lock`. Where reads are shorter, or writes are common, it depends on the machine: with reads of 0.1 µs, a `Lock` took from a third as long to six times as long there.
- **None of them leaves its process.** A copy would no longer be shared, so to copy or pickle one raises `TypeError`.
- **`ConcurrentMap` exists for compound steps.** A plain dict is already safe for single operations. This map has a dict's calls and adds two, which are easy to get wrong by hand. `update_value(key, fn, default=...)` replaces a value with `fn(value)`, and raises `KeyError` for a missing key with no default. `get_or_insert(key, make)` returns the value, and calls `make` for a missing key once, however many threads ask. Every other call that changes one key is atomic as well.
- **A slow function holds up its own key alone.** While `fn` or `make` runs, other changes to that key wait, and changes to other keys and all reads go on. If the function raises, the map is unchanged, and a thread that waited for `make` calls its own.
- **A function may read its map and not change it.** A change raises `RuntimeError`, whatever the key. At its own key the function would wait for itself, and at another key two functions could wait for each other. That would show up only now and then, so the rule is the same for every key. The same goes for a signal's handler or a `__del__` that runs on its thread meanwhile. Without the GIL, Python may run a `__del__` on the thread that made the object, whatever that thread is at. A handler or a `__del__` that runs in the midst of a change such as `map[key] = value` may make another, and gets a `RuntimeError` only if another thread is at work on that key, since it would have to wait for it. It may change another map. If a function there changes this one, two threads can wait for each other for ever, and no error says so.
- **An `async def` function raises `TypeError`.** The map would keep a coroutine, which only one caller could await. A function that returns a task is fine, and lets many tasks await one result: `pages.get_or_insert(url, lambda: asyncio.create_task(fetch(url)))`. The map then holds the task and not its result, which has three consequences. A task that failed stays in the map, and raises its error again for everyone who awaits it, until it is removed. A caller that is cancelled while it awaits the task cancels it for all, unless it awaits `asyncio.shield(task)`. And a task belongs to one event loop, so such a map is not for several of them.
- **A loop reads a snapshot.** So do `items()`, `values()` and `==`. A loop over a plain dict fails if another thread adds a key meanwhile. `copy()` and `map | other` return a plain dict, since what they give is no longer shared. `dict(map)` looks up one key after another, and raises `KeyError` if one goes meanwhile.
- **`update`, `|=` and `clear` go key by key.** Each key waits only for a function of its own. One step for all of them would have to wait for every function in the map, and hold up every thread until then.
- **The map has no lock of its own.** A call marks its key as busy in one atomic step of a dict, and only calls for that key wait. So threads at different keys never queue for each other, and Ctrl-C leaves nothing held. A thread that waits looks at the key for a millisecond and then sleeps in line for it. The first in line goes before every other, so a thread that keeps changing a key shares it with those that wait. If it leaves a free key for 50 ms, as it does while it runs a signal's handler, it loses its place, and never holds the key up for long. The price is one blurred edge: `popitem()` can take the last key but one, if another thread adds a key in that very moment.
- **The map has no async twins and no timeouts.** It waits only for functions on the same key, its own turn included, so the functions should be short, and a task may use it as it uses a dict.
- **`ConcurrentMap` is plain Python.** It is there for convenience, and for functions that take a while. Where they are as short as `n + 1`, a dict with a lock around each change takes about a third of the time. Without the GIL it takes far less than that if many more threads than processors do nothing but change one key. Where four threads each took 1 ms at a key of their own, the map was four times as fast as one lock. A Rust prototype ran at 1.1 to 1.5 times the speed of a dict with a lock when four threads shared it without the GIL, short of the twofold gain that Rust has to show.

## On free-threaded Python

Without the GIL, threads run Python at the same time. They hold each other up only where they touch one object at the same moment. CI runs every test there on 3.14t and 3.15t, among them one for each type with eight threads or more that checks that nothing is lost.

This is how each type does as threads are added, up to 16. The figures are the middle ones of ten machines with Linux, Windows or macOS, and single machines differ by half or twice as much. The [benchmarks](../packages/concurrency/benches/README.md) have more of them.

| Type | As threads are added |
| --- | --- |
| `Channel` | With eight senders and eight receivers, a value takes 1.4 times as long as with one of each, and eight to ten times as long in `queue.Queue`. On no machine did the queue take less than three times as long |
| `AtomicInt` | Reads go side by side. To add takes 1.5 to 2 times as long as on one thread, and three to five times as long again under a lock |
| `AtomicRef` | Threads that read one object slow each other down, since each counts a reference to it. That goes for a plain attribute as well, which is about as fast. Under a lock a read takes about 2.5 times as long |
| `RWLock` | Readers go side by side, which pays from about 1 µs a read |
| `ConcurrentMap` | Functions at different keys run side by side: 16 threads got through work of 1 ms twelve times as fast as under one lock. Reads and short changes do not gain from more threads |

- **A lock is better for a reference that many threads replace.** `update` calls `fn` again whenever another thread got in first. From two threads on that do nothing else, a `Lock` mostly takes a fifth to a half as long. An `AtomicRef` is for an object that is read often and replaced now and then.
- **A lock is better for short changes to one key.** To add 1 to a value under a lock takes at most 0.7 times as long as with `update_value`, and 0.2 or less with 16 threads.
- **Share less.** A counter that every thread adds to is one place that they all have to reach, whatever guards it. A thread that counts in a variable of its own, and adds that to the `AtomicInt` now and then, holds nobody up.
- **Keep what a loop shares in a local variable.** To read an attribute or a global that holds a shared object counts a reference to it, and threads get in each other's way there. So `receive = server.jobs.receive` before a loop is worth a line. An `AtomicInt` needs it less: once threads fight over one, Python leaves that count alone, and `server.served.add(1)` is then nearly as fast as a kept `add`. The price is that such a counter is freed at a garbage collection, and not as soon as nothing refers to it. In a program that calls `gc.disable()` it is never freed.

## Why it is designed this way

- **Channels are the centrepiece.** Python's threading cannot wait on two queues at once, and no established library fills that gap. Libraries that pass values between a thread and an asyncio task do exist, and none of them has `select`.
- **Rust has a real job here.** Waiting on several channels correctly is hard to build from Python's locks. The core is the package's own, because the channels of [crossbeam](https://docs.rs/crossbeam-channel), the mature Rust library, cannot wake an asyncio task.
- **The parts were tried before they were agreed.** A throwaway prototype on Linux, with CPython 3.14, passed values one way 2.6 to 10 times as fast as `queue.Queue` when unbounded or holding 100, and at least 2.4 times as fast as janus and culsans between a thread and a task. The closest rival is aiologic's `SimpleQueue`, which has no capacity: the prototype was 1.3 to 4 times as fast. It was slower one way than `queue.SimpleQueue`, which is written in C and has no capacity and no `close`. Each of 100 runs that cut receives short delivered every value once.
- **A waiting thread spins for a moment before it sleeps.** Without the GIL, the first prototype was slower than `queue.Queue` wherever each value woke a sleeping thread: at a capacity of 1, and when two threads answered each other. A spin of up to 40 yields put it at least 5 times ahead of both `queue.Queue` and `SimpleQueue` from aiologic when two threads answered each other, and of `queue.Queue` at a capacity of 1, and slowed nothing sent one way. Measured in the build, it takes under 1% of the processor time of busy threads beside it, with a value each millisecond. The [benchmarks](../packages/concurrency/benches/README.md) have the figures.
- **Without the GIL, a channel holds a value as another thread would.** Free-threaded Python counts the references of the thread that made an object apart from everyone else's. A receiver that drops one of the maker's has to hand it back, under a lock that both threads then fight over, and on AMD processors that took a value from 0.2 µs to 0.8. So the channel's own reference is counted with everyone else's. That takes an `unsafe` block, and a wheel built for that very Python: 3.14t has one, and 3.15t has one for this package alone. The shared wheel for 3.15 and later sees nothing of how Python counts, so there a channel works the plain way.
- **`AtomicInt.add` is called by hand.** PyO3, which connects Rust to Python, takes longer to unpack one argument than the sum takes. So a function of the package's own takes the argument as Python gives it, which is the second of the three uses of `unsafe` in the repository. It does nothing but add one `int`. Whatever else a call may hold goes to the method that PyO3 makes, which also raises the errors.
- **Without the GIL, Python stops counting the references to a counter that threads fight over.** Each `self.count.add(1)` also adds to the count of references to the counter and takes it away again, and threads hold each other up over that count more than over the number. Python has a call that makes it leave the count alone, as it does for the functions that threads share. That is the third use of `unsafe`, and it works in the wheels built for 3.14t and 3.15t alone. The price is that such an object is freed at a garbage collection, and no longer as soon as nothing refers to it. So `add` makes the call only once another thread has changed the number in the midst of its own sum. The same call made a channel between two threads twice as fast in a trial. It is not there, since a program may make a channel for every job, and expect each to be freed at once.
- **A waiting task sleeps on an object of the package's own.** An `asyncio.Future` takes two turns of the event loop to wake a task from another thread, one to set its result and one to run the task, and beside a busy thread each turn can wait 5 ms for the GIL. The package's object has what asyncio asks of a future and runs the task on the first turn. In a trial beside a busy thread, that took half the time: 5 ms and not 10. A call that finds a value makes no such object, so it costs little more than a coroutine.
- **Some things are left out.** `synchronized` is, since [wrapt](https://pypi.org/project/wrapt/) has one that is widely used. Broadcasting to many subscribers is a short loop over channels that drop, and waits with the publish and subscribe hub.

The rivals were checked on 23 December 2026.

| Rival | What it offers | What it lacks |
| --- | --- | --- |
| `queue.Queue` | Threads, a capacity, and a clean shutdown since Python 3.13 | `select`, asyncio |
| [janus](https://pypi.org/project/janus/) 2.1.1, [culsans](https://pypi.org/project/culsans/) 0.11.0 | One queue for threads and asyncio | `select`. culsans has a required dependency |
| [aiologic](https://pypi.org/project/aiologic/) 0.17.1, which culsans is built on | Queues, locks and semaphores for threads and asyncio | `select`. It has two required dependencies |
| [pygolang](https://pypi.org/project/pygolang/) 0.1 | Channels and `select` for threads | A release since January 2022, and wheels |
| [pygoroutine](https://pypi.org/project/pygoroutine/) 0.1.11 | Channels, and a `select` that threads can call | Speed, since every call goes through a hidden event loop, and use: its seven releases fell within three days in 2025 |
| [frequenz-channels](https://pypi.org/project/frequenz-channels/) 2.0.1 | Channels, `select` and timers for asyncio | Threads. It has three required dependencies |
| [cereggii](https://pypi.org/project/cereggii/) 1.0.1 | Atomics and a concurrent dictionary, with free-threaded wheels | Channels, asyncio |
| [ft_utils](https://pypi.org/project/ft-utils/) 0.2.0 | Atomics, a concurrent dictionary and a reader-writer lock | Free-threaded wheels, channels, asyncio |
| [readerwriterlock](https://pypi.org/project/readerwriterlock/) 1.0.10 | Reader-writer locks | Speed: a read cost at least 5 times as much as in the prototype |
