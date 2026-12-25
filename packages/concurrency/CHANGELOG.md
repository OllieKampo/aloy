# Changelog: aloy-concurrency

What a user of this package can now do, must change, or no longer hits.
One line per entry, under Added, Changed, Deprecated, Removed or Fixed.

## Unreleased

### Added

- `Channel`, a queue that passes values between threads. It holds any number of values or up to a capacity, and then has the sender wait or drops its oldest value. `receive_many` takes whatever is there as one batch, and `close` ends every loop over the channel. A closed one raises `ChannelClosed`.
