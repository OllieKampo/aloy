# Changelog: aloy-concurrency

What a user of this package can now do, must change, or no longer hits.
One line per entry, under Added, Changed, Deprecated, Removed or Fixed.

## Unreleased

## 0.1.0 - 2027-01-01

### Added

- `Channel`, a queue that passes values between threads and asyncio tasks. It holds any number of values or up to a capacity, and then has the sender wait or drops its oldest value. `receive_many` takes whatever is there as one batch, and `close` ends every loop over the channel. A closed one raises `ChannelClosed`. In an asyncio task, `send_async`, `receive_async`, `receive_many_async` and `async for` do the same on the same channel, so a thread can feed a task or be fed by one. A call that would block an event loop raises `RuntimeError` instead.
- `select`, which waits on any number of channels, ticks and tokens, and receives from whichever is ready first. A stop signal comes before any value, and no channel is starved by a busier one. `select_async` does the same in an asyncio task.
- `tick(interval)`, a channel that receives at a fixed rate, for a heartbeat or a loop on a timer. The rate does not drift, and a receiver that falls behind gets the latest tick alone. An asyncio task receives it with `receive_async` or `async for`.
- `CancelToken`, a stop signal that wakes every thread and asyncio task waiting on it. It is set once, by `cancel()` or by its `timeout`, and `remaining` says how long is left.
- `AtomicInt`, an integer that threads can change at the same time and lose nothing. `add`, `set` and `update` return a value that belongs to that very change, so a counter can hand out numbers or be read and reset in one step.
- `AtomicRef`, a reference to one object, such as a program's settings. Readers take the whole of the old object or the new, and `update(fn)` swaps in a changed copy in one atomic step.
- `RWLock`, a lock that many can hold to read, or one alone to write, with `with lock.read():` and `with lock.write():`. The two sides take turns, so neither can starve the other. In an asyncio task, `async with lock.read_async():` and `async with lock.write_async():` do the same on the same lock. Taking a lock that the thread or task holds already raises `RuntimeError`, where it could wait for itself.
- `ConcurrentMap`, a dict for threads to share that can change a value in one step. `update_value(key, fn)` replaces a value with `fn(value)` and loses no change, and `get_or_insert(key, make)` makes a missing value once, however many threads ask. A slow function holds up changes to its own key alone. Loops read a snapshot, so the map may change meanwhile, and `copy()` returns a plain dict.
