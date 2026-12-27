# Changelog: aloy-concurrency

What a user of this package can now do, must change, or no longer hits.
One line per entry, under Added, Changed, Deprecated, Removed or Fixed.

## Unreleased

### Added

- `Channel`, a queue that passes values between threads. It holds any number of values or up to a capacity, and then has the sender wait or drops its oldest value. `receive_many` takes whatever is there as one batch, and `close` ends every loop over the channel. A closed one raises `ChannelClosed`.
- `select`, which waits on any number of channels, ticks and tokens, and receives from whichever is ready first. A stop signal comes before any value, and no channel is starved by a busier one.
- `tick(interval)`, a channel that receives at a fixed rate, for a heartbeat or a loop on a timer. The rate does not drift, and a receiver that falls behind gets the latest tick alone.
- `CancelToken`, a stop signal that wakes every thread waiting on it. It is set once, by `cancel()` or by its `timeout`, and `remaining` says how long is left.
