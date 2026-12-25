# Changelog: aloy-polling

What a user of this package can now do, must change, or no longer hits.
One line per entry, under Added, Changed, Deprecated, Removed or Fixed.

## Unreleased

### Added

- `Poller`, which keeps any number of `Source` objects fetched, each at its own rate with its own timeout. It runs on threads or on an asyncio event loop, and takes `def` and `async def` fetches together.
- `ManualClock`, on which a test runs hours of polls, timeouts included, with no real wait.
- `Reading`, a value with its age, the time it arrived, its status and the error of the latest fetch. An empty one raises `EmptyReadingError`.
