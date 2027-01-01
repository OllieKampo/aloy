# Changelog: aloy-polling

What a user of this package can now do, must change, or no longer hits.
One line per entry, under Added, Changed, Deprecated, Removed or Fixed.

## Unreleased

### Added

- `Poller`, which keeps any number of `Source` objects fetched, each at its own rate with its own timeout. It runs on threads or on an asyncio event loop, and takes `def` and `async def` fetches together.
- `Source.get` and `Source.refresh`, which fetch now for a caller that needs a new value, and their async twins. Any number of callers share one fetch, and each says how long it will wait.
- `Source.wait_for`, which waits for the first value that satisfies a predicate, and its async twin.
- `Source.push`, which stores a value that arrives unasked, such as a sensor's message or a value saved by the last run. A source with no fetch function holds only such values. One that says when it was obtained does not replace a newer one.
- `Fetched`, which a fetch returns with a value that was already some seconds old, such as one from another service. The reading then says how old the value really is, also at the end of a chain of services, and a value from a copy of the service that is behind does not replace a newer one.
- `Source.push(age=...)`, for a stream from another machine, which sends how old its value is and not a time by its own clock.
- `derive`, which makes a source whose value a function computes from the values of others, such as the parts of one message. Its readings are as old as the oldest value that went into them, stale if any was, and carry the error of an input that fails.
- `snapshot`, which reads several sources together and says how old the oldest value is and how far apart they are. Given a `max_age`, it fetches what is older, all at once, and `snapshot_async` is its async twin. Parts of one message in it never mix with those of the next.
- `Collector`, which keeps a window of a source's past values, limited by count, by age or by both, for a chart or an average. `drain` empties it in batches for a database, with no value taken twice.
- `SourceGroup`, a base class whose methods declare the sources of one device or service. `polled` turns a method into a source that it fetches, `derived` into one that it computes from others, and `pushed` declares one whose values are pushed. Each instance has sources of its own, and a `Poller` runs any number of instances, beside other sources. Type checkers know the type of each source.
- `open` and `close` methods of a `SourceGroup`, which begin and end its connection as a poller starts and stops. Nothing of the group is fetched before `open` has returned or while `close` runs. A device that is down holds up no other: its sources read as failed with the error, and it is tried again until it opens. `open_timeout` and `close_timeout` limit both.
- `Source.updates`, an async iterator over a source's readings as they come, failures and values that turn stale included. A slow consumer gets the newest, and `changed=True` leaves out what says nothing new.
- `Source.subscribe`, which calls back with every reading in order, on the poller's own thread or event loop.
- `Poller.add` and `Poller.remove`, which change what a poller runs, also while it runs. One poller can so serve devices that connect and disconnect.
- `Source(cooldown=...)`, which keeps any two fetches of a source at least that far apart, however many callers ask for one. A call that cannot be served within its `timeout` returns at once.
- `Source(expires_after=...)`, which drops a value once it is that old, so that no caller is served one that it must not trust any more. The source then reads as empty, with the error that says why nothing newer came, and subscribers and `updates()` hear of it.
- `Source(idle_timeout=...)`, which stops polling a source that nothing has read for that long, and starts again at the next read. An open subscription or a call that waits keeps it polled.
- `Source.health` and `Poller.health`, which say whether each source works, since when, and how many of its fetches have failed in a row. `Health.as_dict` gives plain values for a service's health endpoint. Asking is no read, so monitoring keeps no source awake.
- `Poller(on_fetch=...)`, which is called with a `FetchEvent` for each fetch that finishes: its source, when it started, how long it took and its error. It feeds any metrics library.
- One warning on the `aloy.polling` logger when a source starts to fail, and one line when it recovers, however many fetches fail in between.
- `Poller.wait_until_ready`, which waits until every source has a value, and its async twin.
- `ManualClock`, on which a test runs hours of polls, timeouts included, with no real wait.
- `Reading`, a value with its age, the time it arrived, its status and the error of the latest fetch. An empty one raises `EmptyReadingError`.
