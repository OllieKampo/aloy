# aloy-polling: design

The agreed design of `aloy-polling`, with the reasoning behind it. It is the reference for building the package. [`design.md`](design.md) holds the rules every package shares.

`aloy-polling` keeps a fresh local copy of something remote: a robot's state, a sensor, another service, an IoT device. It fetches on a schedule or on demand, and every value it hands out says how old it is and whether the last fetch worked.

## What it holds

| Name | What it is |
| --- | --- |
| `Source` | A fetch function, `def` or `async def`, plus its policy: interval and jitter, timeout, the wait before a retry, how long a value stays fresh, an optional idle timeout, an optional cooldown and expiry, and an optional name used in health reports. A source with no fetch function holds pushed values |
| `Reading` | An immutable result, fixed when it is handed out: the value, when it was obtained, its age, whether it is fresh, stale or empty, and the error from the latest fetch if that fetch failed |
| `EmptyReadingError` | The `LookupError` raised by asking an empty reading for its value, its age or its time, or a snapshot that holds one for `oldest_age` or `skew` |
| `Fetched` | What a fetch returns when its value was already some seconds old, as one from another service is |
| `Poller` | Runs many sources, each at its own rate, on threads or on an event loop. A context manager that starts and stops them cleanly |
| `SourceHealth`, `Health` | The state of one source, and of every source a poller runs, as fixed records |
| `FetchEvent` | What a poller's `on_fetch` hook receives for each finished fetch |
| `derive` | A source computed from other sources, for its next read once the value of any has changed |
| `snapshot`, `snapshot_async`, `Snapshot` | Several sources read together, with the age of the oldest and the spread between them. Each reading is looked up by its source. Given a `max_age`, `snapshot` fetches as `get` does |
| `SourceGroup` | A base class whose methods declare the sources of one device or service. A poller runs any number of groups |
| `polled`, `derived` | Decorators that turn a method of a group into a source or a derived source |
| `pushed` | Declares a push-only source on a group, as a class attribute |
| `Collector` | A window of a source's past values, each as a reading, limited by count, by age or by both |
| `ManualClock` | A clock for tests, on which time moves only when the test advances it |

The poller does the polling. A source describes what to fetch and holds its most recent reading, and does no work by itself. A running poller calls each source's fetch function on that source's schedule and stores the result in the source, which is where consumers read it. A source with no running poller is never refreshed.

A source is read in several ways. `latest()` returns the stored reading and never blocks. `get(max_age=...)` returns a reading that is fresh enough, fetching one if needed, and its `timeout` bounds the wait. With no `max_age`, any fresh reading will do. `subscribe(callback)` is for side effects such as logging, and returns a handle whose `close()` ends the subscription. `snapshot(a, b)` reads the stored readings of several sources together and never waits, and `snapshot(a, b, max_age=...)` does the same as `get` across them at once: it fetches those that are too old and waits once, for the last to end. The others grow older meanwhile, which `oldest_age` says. Each call that can wait has an async twin, such as `get_async` and `snapshot_async`.

A snapshot's `oldest_age` and `skew` describe all of its readings, so both raise `EmptyReadingError` while any reading is empty, with a message that names the empty sources. Leaving those out would make the snapshot look complete when it is not. The readings that hold a value are still there to use.

All ages in a snapshot are of one moment, and `skew` is the oldest of them less the newest. What the sources hold is looked at once, so the parts of one message never mix with those of the next: in a trial that called `latest()` on two parts in turn, up to 14% of the pairs did. A snapshot waits only when given a `max_age`, so a `timeout` with none raises `TypeError`, and `snapshot_async` requires a `max_age`.

`updates()` is the async form of `subscribe`: an async iterator that yields each new reading. Both start with the stored reading when the source has one, so a watcher never has to pair `latest()` with the stream and cannot miss a change between the two. A source that has only failed so far starts with its error. A slow consumer of `updates()` skips to the newest reading and never builds a backlog, while a callback hears every reading, as a history needs. It is also an async context manager, and a service uses it as one, so the subscription closes at a known point. An open subscription counts as demand for the idle timeout.

Three further calls cover common needs. `wait_for(predicate, timeout=...)` returns the first reading whose value satisfies the predicate, and raises `TimeoutError` if none arrives in time. The stored reading counts only while it is fresh, so an old value from a device that has gone quiet does not end the wait. `refresh()` fetches now and returns a reading whose fetch started after the call, which is what a caller needs after sending a command: a fetch already in flight started before the command, so it is not reused. If that fetch fails, the reading still holds the value from before the command, with the error beside it, so the caller checks `error` before going on to `wait_for`. A source with a [cooldown](#limits-on-fetching-and-on-old-values) makes `refresh()` wait its turn. `subscribe` and `updates` take `changed=True` to report only a reading whose value, error or status differs from the one before.

```python
from aloy.polling import Poller, Source, derive, snapshot

battery = Source(read_battery, name="battery", interval=10.0, timeout=2.0)   # a blocking def
pose = Source(read_pose, name="pose", interval=0.05)                         # an async def
range_left = derive(estimate_range, battery, pose)

with Poller(battery, pose) as poller:
    ready = poller.wait_until_ready(timeout=5.0)    # True once every source has a reading
    print(battery.latest().value)                   # never blocks
    reading = pose.get(max_age=0.1, timeout=0.02)   # may fetch; waits 20 ms at most
    snap = snapshot(pose, battery)                  # snap[pose], snap.oldest_age, snap.skew
```

## What a reading holds

| Member | What it is |
| --- | --- |
| `value` | The value from the latest fetch that succeeded, or the latest push |
| `at` | When that value was obtained, as a UTC `datetime` |
| `age` | Seconds since then, as they stood when the reading was handed out |
| `status` | `"fresh"`, `"stale"` or `"empty"`, as it stood at the same moment |
| `error` | The exception from the latest fetch if it failed, otherwise `None` |
| `value_or(default)` | The value, or `default` when the reading is empty |

```python
reading = battery.latest()
if reading.status != "empty":               # empty: nothing fetched yet, or the value expired
    store(reading.at, reading.value)        # the time to store beside the value

level = battery.latest().value_or(0.0)      # for a caller with a fallback
level = battery.latest().value              # raises EmptyReadingError while empty
```

- **A reading is a photograph.** Its age and status are fixed when it is handed out, so two looks at one reading never disagree. Each call to `latest()` returns a new reading with the age at that moment. A reading that is kept says how things stood when it was taken, and the source is read again to learn how they stand now.
- **`at` is for records.** A history and a database row need the time a value was obtained, which an age cannot give once the reading is stored. `at` is read from the wall clock. Age and freshness are still measured on the monotonic clock.
- **An empty reading holds no value.** It has a status and the error from the latest fetch, and nothing else. Asking it for `value`, `age` or `at` raises `EmptyReadingError`, a `LookupError` whose message says to check `status` first, or to wait until the source is ready. `value_or(default)` serves a caller that has a fallback.
- **Empty is not `None`.** A fetch may return `None` as its value, so `None` cannot also mean that there is no value. The type of `value` stays `T`, so a checker asks for no narrowing. A forgotten check fails loudly at the line that forgot it, where a `None` would be served to a client as `null`.
- **Status is a plain string.** `status` is typed as a `Literal` of its three values, and a health `state` as one of its five. A checker can catch a misspelt value, the string goes into JSON or a protobuf field as it is, and there is no enum to import.
- **A reading is a plain value.** It holds no clock and no link to its source, so it pickles and copies whenever its value and its error do, as a tuple does. Two readings are equal when their members are, and their errors are compared by type and arguments, so a reading that has been pickled and loaded equals the one it came from.

## The schedule

A source's settings are in seconds, except `jitter`, which is a fraction of the interval.

| Setting | Default | What it sets |
| --- | --- | --- |
| `interval` | No default | How often the source is polled |
| `jitter` | None | The most a poll is delayed at random, as a fraction of the interval |
| `timeout` | The interval | How long one fetch may take |
| `retry_after` | 1 s | The wait before the first retry of a failed fetch |
| `fresh_for` | Twice the interval | How long a reading stays fresh |
| `idle_timeout` | None | How long after the last read polling stops |
| `cooldown` | None | The least time between two fetches |
| `expires_after` | None | How old a value may grow before it is dropped |

- **Polls keep a fixed rate.** Each poll is due one interval after the last was due, not after it finished. A slow fetch pushes nothing back, so the rate does not drift.
- **A poll that would overlap is skipped.** If a poll falls due while the source's fetch is still running, that poll does not happen, and the next is due on schedule. Fetches never queue behind a slow upstream.
- **A fetch on demand restarts the count.** A fetch started by `get`, by `refresh()` or by a wake-up counts as a poll, and the next is due one interval after it started. A refresh is then not followed a moment later by a poll that learns nothing.
- **Jitter is a fraction of the interval.** `jitter=0.1` delays each poll by a random amount of up to 10% of the interval, counted from when the poll was due. It spreads sources apart without changing their rate. There is none by default, since a control loop wants its samples evenly spaced.
- **A failed fetch is retried before the next poll.** The source tries again `retry_after` seconds after a failure, 1 s by default, and doubles the wait after each further failure: 1 s, 2 s, 4 s. Once the wait reaches the interval, the normal schedule takes over. A source polled every second or faster therefore keeps its schedule, and one polled every five minutes does not wait five minutes to recover.
- **A failing source never polls slower than its interval.** An upstream in trouble sees the usual load and a few early retries, no more. Slowing down further while it fails belongs with rates that adapt, which are a candidate for later.
- **Every fetch has a timeout.** `timeout` defaults to the interval, so a fetch that hangs is recorded as a failure by the time the next poll is due, and cannot stall its source for good. A fetch that needs longer than the interval says so with its own `timeout`.
- **A reading is fresh for two intervals.** `fresh_for` defaults to twice the interval, so a reading turns stale once a poll has been missed. A push-only source has no interval, so its readings never turn stale unless it sets `fresh_for`.
- **Age counts from arrival.** A reading's `at` and `age` are measured from when its value arrived: when its fetch finished, or when it was pushed. A value that was already old by then [comes with its age](#values-that-come-with-an-age). Which of two readings is newer is still decided by when their fetches started.

## Sources declared on a class

A `SourceGroup` subclass declares its sources as methods. `@polled` turns a method into a source whose fetch is that method, so a fetch reaches its client, channel or configuration through `self`. `@derived` does the same for a computed source.

```python
from aloy.polling import Poller, SourceGroup, derived, polled, snapshot


class Robot(SourceGroup):
    def __init__(self, client: RobotClient) -> None:
        super().__init__(name=client.robot_id)
        self.client = client

    @polled(interval=10.0, timeout=2.0)
    def battery(self) -> float:                      # a blocking fetch
        return self.client.read_battery()

    @polled(interval=0.05)
    async def pose(self) -> Pose:                    # an async fetch
        return await self.client.read_pose()

    @derived(battery, pose)
    def range_left(self, battery: float, pose: Pose) -> float:
        return estimate_range(battery, pose)


with Robot(client) as robot:                         # one device
    level = robot.battery.get().value                # waits for the first fetch
    reading = robot.pose.get(max_age=0.1, timeout=0.02)
    snap = snapshot(robot.pose, robot.battery)

robots = {rid: Robot(connect(rid)) for rid in robot_ids}
with Poller(*robots.values()):                       # many devices, one poller
    robots["spot-3"].battery.latest()
```

| Expression | What it is |
| --- | --- |
| `@polled(...)` | Turns the method into a descriptor that holds the fetch function and its policy |
| `Robot.battery` | The declaration, for documentation and inspection |
| `robot.battery` | A `Source[float]` that belongs to that instance, with the usual `latest`, `get`, `subscribe` and `updates` |
| `Robot(...)` | Creates one source per decorated method, named from the group and the method, such as `spot-3.battery` |

- **The attribute is the source, not the value.** A bare value would drop its age and status. Returning the source keeps them, and keeps `get`, `subscribe` and `updates` in reach, at the cost of one call: `robot.battery.latest().value`.
- **A poller runs a group; a group is not a poller.** Many instances share one `Poller`, alongside loose sources, so 200 devices need one scheduler. `with robot:` is a shortcut that runs one group on a private poller.
- **A group is run whole.** `Poller(robot.battery)` raises `TypeError` and says to pass the group. Alone, the source would be fetched with the group's connection still closed, and outside the group's limit on traffic.
- **Each instance has its own sources.** One class describes a kind of device and one instance a device, so a fleet is a dictionary of instances.
- **Names and types come from the method.** Health reports use the method names, and the return annotation types the source, which helps type checkers and agents alike. A group that is given no `name` has that of its class.
- **A subclass can replace a source.** It declares another under the same name, and what is derived from that source follows. So a fake device for a test is a subclass with `battery = pushed()`.
- **A source takes values by `push`.** `robot.battery = 80.0` raises `AttributeError` and says so. It would put a number where every reader expects a source.
- **A group can open and close its connection.** Optional `open` and `close` methods run when polling starts and stops. An `async def` runs on the event loop, where a `grpc.aio` channel has to be created, and a `def` on a thread, so that a slow one holds up no loop. [When they run](#a-groups-connection) has the rules.
- **A method can be tested alone.** `Robot.battery.fetch(robot)` calls the raw method with no poller, and `Robot.range_left.function(robot, 80.0, pose)` does so for a derived one. A subclass that adds to what it replaces calls them too, in place of `super()`.
- **A mistake is found as the class is made.** A setting that a `Source` would refuse, a derived method whose parameters do not match its sources, and a `Source` on the class itself, which every instance would share, each raise there.
- **A group can limit its own traffic.** `SourceGroup(max_concurrent=1)` lets one of its fetches run at a time, which a bus such as Modbus, serial or I2C requires. A higher number caps the load on a shared upstream.

### A group's connection

```python
class Robot(SourceGroup):
    def __init__(self, host: str) -> None:
        super().__init__(name=host, open_timeout=5.0)
        self.host = host

    def open(self) -> None:
        self.client = RobotClient.connect(self.host)

    def close(self) -> None:
        self.client.disconnect()
```

- **Nothing is fetched until `open` has worked.** Each of the group's sources is then fetched at once.
- **Starting does not wait for it.** `with Poller(...)` returns at once, and `wait_until_ready` waits for the first values. So one device that is down delays no other.
- **A failed `open` is a reading, not a crash.** Every source of the group, a pushed one too, reads as failed with what `open` raised. It is tried again after 1 s, then 2, 4 and so on up to 30 s, or at once when a call asks for a fetch. The log has one line for the group, and one when it opens.
- **`close` runs once for each `open` that worked,** before the block ends, or after `poller.remove(robot)`, which waits for neither. An `open` that raises has to clean up after itself, as a context manager's `__enter__` does. What `close` raises is logged.
- **`close` never runs beside a fetch.** A `sqlite3` connection that is closed during a query crashes the program, and a blocked socket stays blocked. So async fetches are cancelled, and a blocking one is waited for. One that outlasts the limit is left to end, a warning says so, and `close` follows it. A call that an async fetch makes with `asyncio.to_thread` goes on after the fetch is cancelled, and is not waited for. So one that uses such a client belongs in a `def`.
- **Both have a limit.** `SourceGroup(open_timeout=10.0, close_timeout=5.0)` are the defaults. An async `open` that takes longer is cancelled. A blocking one is left to end, and counts if it works after all. `close_timeout` is how long the end of the block may take for a group, its last fetches included.
- **A group that starts again opens again,** once the last `close` has ended.
- **A fetch that fails does not open the group again.** Most clients connect again by themselves, and the fetch is where the others can be told to.

## Keyed sources: fetches that take arguments

A polled method with parameters is a family of sources, one for each distinct set of arguments. Calling the attribute picks the source, which is an ordinary `Source`, so every read call, `snapshot` and `updates()` work on it unchanged. A method with no parameters is the source itself, as above.

```python
class Upstreams(SourceGroup):
    @polled(interval=2.0, timeout=1.0, idle_timeout=30.0, max_keys=100)
    async def queue(self, name: str) -> jobs_pb2.Queue:
        return await self._jobs.GetQueue(jobs_pb2.QueueRequest(name=name))


# In a handler:
reading = await self.up.queue(request.name).get_async(max_age=5.0, timeout=0.2)
```

An argument is one of three kinds, and only the second makes a keyed source.

| Kind of argument | Example | How it is handled |
| --- | --- | --- |
| Fixed when the source is made | Which robot, which endpoint | It lives on the group instance, or is bound with `functools.partial` for a loose source |
| Chosen at read time, and part of what is asked for | Which queue, which camera, which joint | Each distinct set of arguments is its own source |
| Per-call context that is not part of the data | An auth token, a trace ID, a deadline | It comes from the group. A scheduled poll has no caller to supply it |

- **Arguments are the key.** They must be hashable, and `queue("urgent")` and `queue(name="urgent")` are the same source.
- **A source is created on first use and starts awake.** It fetches at once, then polls at its interval.
- **An idle timeout is required.** Without one, every key ever asked for would be polled for good, so declaring a keyed source with no idle timeout is an error.
- **`max_keys` caps the family.** Past the cap, the least recently read source is dropped. A key that comes from a client could otherwise make the service poll an upstream for any number of keys.
- **Names carry the key.** Health reports show `upstreams.queue[urgent]`.
- **Every new key is a cold start.** Its first read has no stored value, so it waits for the fetch or gets an empty reading.
- **Group methods only, at first.** Loose sources bind their arguments with `functools.partial`, and `@derived` over keyed sources is left for later.

## Pushed values

A source also accepts values that arrive unasked, from an MQTT subscription, a WebSocket or a streaming call. `source.push(value)` stores a new reading from any thread or task, and readers see it through the same calls. A source made with no fetch function is push-only.

```python
temperature = Source(name="temperature", fresh_for=5.0)       # no fetch: push only


def on_message(client, userdata, message):                    # an MQTT client's callback
    temperature.push(float(message.payload))


with Poller(temperature):
    reading = temperature.wait_for(lambda t: t > 30.0, timeout=60.0)
```

- **Silence shows as staleness.** A pushed reading goes stale when nothing arrives within the source's freshness window, which detects a device that has stopped reporting.
- **A push is an ordinary reading.** It wakes waiters, reaches subscribers and changes derived sources as a fetched reading does.
- **Polled sources take pushes too.** An upstream that both pushes and answers requests uses one source, and a pushed value counts as newer than a fetch that started before it. Whatever comes of that fetch, a value or an error, is dropped. Its polls keep their rate, and a push does not end a `refresh`, which was asked for a fetch.
- **A push-only source needs no poller to be read.** Its values arrive whether or not one runs, so `latest`, `wait_for` and `updates()` work without one. Callbacks run on the poller, so they wait until it starts, and then hear each reading that came since they subscribed.
- **A group declares one with `pushed`.** `pushed(...)` as a class attribute gives each instance a push-only source, named from the group and the attribute as a polled source is. The annotation gives its value type, since there is no method to take it from.

```python
class Greenhouse(SourceGroup):
    temperature: Source[float] = pushed(fresh_for=5.0)

    def on_message(self, client, userdata, message):          # an MQTT client's callback
        self.temperature.push(float(message.payload))
```

### Starting from a saved value

A service that restarts while its upstream is down has nothing to serve. Pushing the last known good value before the poller starts seeds the source. It needs no call of its own.

```python
flags = Source(fetch_flags, name="flags", interval=30.0)

saved = load_saved_flags()                      # None on a first run
if saved is not None:
    flags.push(saved.value, at=saved.at)        # as old as the file says

with Poller(flags) as poller:
    poller.wait_until_ready(timeout=5.0)        # True at once when seeded
```

- **`push` works before the poller starts.** The source holds the value from that moment, so it is ready as soon as the poller runs.
- **`at` says when the value was obtained.** The reading's age is counted from that time, so a value saved an hour ago reads as an hour old, and as stale if that is past its freshness window. Without `at`, or with one that is still to come, a pushed value is new. One whose `at` is older than the reading the source holds is dropped. For a value from another machine, pass its `age` instead.
- **The first fetch replaces it.** A source starts awake and fetches at once. A seed never replaces a newer reading, since newer never loses to older.
- **Saving is a few lines.** A subscriber writes each good reading's value and `at` to a file. The package ships no storage.

## Values that come with an age

A service that polls another service gets a value that was already some seconds old. Counted from its arrival, that value would look new, and the promise that a reading says how old its value is would end at the first service. A fetch that knows the age returns it with the value.

```python
async def fetch_fleet() -> Fetched[dict]:
    reply = await client.get("http://fleet.internal/status")
    reply.raise_for_status()
    body = reply.json()                                       # what that service's reading held
    return Fetched(body["value"], age=body["age"])


fleet = Source(fetch_fleet, name="fleet", interval=1.0, fresh_for=5.0)
```

Three sources in a chain show the difference. A polls a device, B polls A and C polls B. The device stops answering, and A goes on serving its last good value, as it should. This is what each says 2.15 s later:

| Source | Without the age | With it |
| --- | --- | --- |
| A | 2.15 s old, stale | 2.15 s old, stale |
| B | 0.002 s old, fresh | 2.15 s old, stale |
| C | 0.001 s old, fresh | 2.15 s old, stale |

- **An age is sent, not a time.** It stays right when the clocks of the two machines disagree. HTTP's `Age` header is in seconds too.
- **The age counts from the start of the fetch.** The time the reply took is added to it, as HTTP does, so a slow reply never makes a value look newer than it is.
- **Such a source sets its own `fresh_for`.** The default, twice its own interval, leaves no room for the age that the value arrives with. A source polled every 0.1 s, over one polled every 0.4 s, was stale half the time by default.
- **`push` takes an age too.** `push(value, age=2.1)` is for a stream from another service. `at` is for a time that this machine recorded, such as that of a saved value, and giving both raises `TypeError`.
- **An age is 0 or more seconds.** Any other raises `ValueError`, and in a fetch that makes the fetch a failed one. It has no default, and a fetch that returns `Fetched` does so each time, with `age=0.0` for a value that is new, or a type checker cannot tell what the source holds.
- **A fetched value that is older replaces nothing.** Replicas behind a load balancer hold values of different ages, so the next reply can be older than the last. The source keeps the newer value, and the fetch counts as a success. In a simulation of three replicas that each fetch every 10 s, polled in turn, 46% of polls went back in time without this, by up to 9.5 s. With it 9% did, by a second at most.
- **It has to be older by over a second, however long its reply took.** An age is as exact as its reply was quick, and many services send whole seconds, as HTTP's `Age` header does. A source that compared ages to the last digit could hold a wrong value for good: after one that happened to look new, it turned the true one away at every poll. A replica less than a second behind can still take the source back, and the next poll puts that right.
- **Pushes with an age keep the order they come in.** Nobody knows how long a message took to arrive, and two that were held up arrive together. Going by their ages, a door's "shut" could lose to the "open" before it. So such a push is ignored only if it is older than a value that was fetched, or pushed without an age, and so is what is fetched after it.
- **A value can come too old to use.** One that is past `expires_after` is ignored, as a push is, and its fetch still counts as a success. `wait_for` passes over one that comes stale, whichever way it came.
- **`push` takes the value itself.** `push(Fetched(value, age=2.1))` raises `TypeError`, and says to write `push(value, age=2.1)`.
- **Everything that uses an age uses this one.** That covers `at`, `status`, `max_age`, `expires_after` and the ages of derived readings.

## Values computed from others

`derive(function, *sources)` gives a source whose value is computed from the values of others. Its reading is as old as the oldest of them, stale when any is, and carries an error when any does.

```python
state = Source(read_state, interval=0.5)                      # one message with many values
battery = derive(lambda message: message["battery"], state, name="battery")
pose = derive(lambda message: message["pose"], state, name="pose")
range_left = derive(estimate_range, battery, pose)

with Poller(state):                                           # which runs the source that is fetched
    range_left.get(max_age=1.0).value
```

- **The value is computed when it is read.** The first read after the value of an input has changed calls the function, on the thread or task that reads, and later reads share what came of it. So a read is never behind the inputs, and a part that nobody reads costs nothing. In a trial that computed it on the poller instead, a value was missing in over half of the reads just after `wait_until_ready`, and was the old one just after every push. With twenty parts of a message that was polled 50 times a second, the program also took 3 to 6 times the CPU.
- **For a callback, it is computed on the poller.** `subscribe` calls back for each change of an input, and the function runs just before the callback, as part of its turn. One empty reading after another with the same error is told once, or none would be quiet while the inputs get their first values one by one.
- **The function gets values, in the order of the sources.** It has to be quick and use only what it is given, since nothing else causes it to be called again. Two threads that read at the same moment can both call it. An `async def` is refused, since a read has nothing to await it.
- **No value without all inputs.** While any input is empty the reading is empty, and the function is not called.
- **A function that raises gives an empty reading with the exception.** A source that fails to fetch keeps its last value. A derived one does not, because which value came last would depend on who had read it, and when. The `aloy.polling` logger has one line as it starts to fail, and one as it recovers.
- **One error of several is shown.** That is the error of an input with no value, or else of the first input that has one.
- **A call that fetches does so for every input.** `get` fetches those that are too old, `refresh` all of them, and both wait once, until the last has ended. Reading a derived source counts as reading its inputs, for their idle timeout too.
- **It runs while its inputs do.** `updates()` ends, and `wait_for` gives up, once the poller stops or removes any of them.
- **Parts of one message stay together.** What the inputs hold is looked at once, and everything is computed from that. So a source derived from two parts of a message never has one part from that message and the other from the next.
- **It has no settings but a `name`.** What is fresh and what has expired is set on each input. `health()` is that of the input doing worst, since a derived source fetches nothing that could fail.
- **Nothing is pushed to it, and no poller is given it.** Both raise a `TypeError` that names the inputs, which are what is pushed to and polled.

## Collecting a history

`Collector` keeps a window of a source's past values, limited by count, by age or by both. It adds nothing to the scheduler and costs nothing when unused.

```python
with Collector(robot.battery, max_len=1000, max_age=600.0) as history:
    ...
    window = history.readings()       # the window, in the order the values came
    batch = history.drain()           # return the window and clear it
```

- **It keeps one reading for each value,** as it was when the value came. A fetch that fails, or a value that turns stale, adds none. In a trial that kept every reading, an outage of 1,000 polls filled a window of 1,000 with copies of the last value. `subscribe` and `on_fetch` are there for what failed.
- **A value is in the window as soon as it is in the source,** with or without a poller. In a trial that collected with a `subscribe` callback, the newest value was missing just after every push on a standard interpreter, and a collector with no poller stayed empty.
- **`max_age` is the age of the value,** as it is for `get`, and holds each time the window is looked at. So the window of a source that has gone quiet empties, and a value that came with an age leaves it sooner.
- **It needs a limit.** With neither `max_len` nor `max_age` it would take ever more memory, so that raises `TypeError`.
- **A collector is standing demand.** Its source stays awake until the collector is closed. The window stays after that, so it can be drained a last time.
- **`changed=True` records changes only.** It leaves out a value equal to the one before it.
- **The program's code holds up no source.** The value of a derived source is computed, and with `changed=True` each value is compared, on the poller in turn with its callbacks, or by whoever looks at the window first. With no poller, 1,000 values can wait for that, or all that the limits allow if those are more.
- **`drain` is the route to storage.** Writing to a database is a short loop: drain a batch, insert it. No value is in two batches, and none is missing but those that a limit dropped before the batch was taken. Each reading carries `at`, the time for its row. The package ships no database adapters, since each would be a dependency to track and the set would never be complete.

## Testing without waiting

Code built on polling is otherwise tested with real sleeps, which is slow and flaky. A poller given a `ManualClock` moves time only when the test says so.

```python
clock = ManualClock()
with Poller(robot, clock=clock):
    clock.advance(10.0)                           # runs every poll due in those 10 s, in order
    assert robot.battery.latest().age == 0.0      # fetched at t = 10
    robot.pose.push(Pose(1.0, 2.0, 0.0))          # set a reading directly

async with Poller(robot, clock=clock):
    await clock.advance_async(10.0)               # the same, on an event loop
```

- **`advance` returns when the polls have finished, and the callbacks they led to.** The next line can assert on the result. After a `push`, `advance(0)` waits for its callbacks. A fetch that is asleep on the clock when the time is up stays asleep until a later call.
- **Nothing is fetched until the first `advance`.** Each source's first poll is due when the poller starts, and `advance(0)` runs it.
- **On an event loop, `advance_async` is awaited.** The polls it runs need the loop, so the blocking `advance` called inside a running loop raises an error that points to `advance_async`, as `get` does to `get_async`.
- **A fake fetch can take time.** `clock.sleep(5.0)` in a blocking fetch, or `await clock.sleep_async(5.0)` in an async one, lasts 5 seconds of the clock's time and none of the test's. That is how a test covers a slow fetch, a timeout or a skipped poll. Both raise an error anywhere but in a fetch, since a test moves time with `advance`.
- **A fetch on demand needs no `advance`.** `get` and `refresh` start their fetch at once, and return as soon as it has ended. The exception is a source in its `cooldown`, which passes only as the clock advances. Their `timeout`, as that of every read call, runs on the manual clock too. So a test of a slow fetch, a cooldown or a timeout makes the call in a task or a thread, and advances the clock meanwhile.
- **`push` sets a reading directly.** A test of a consumer needs no fake upstream.
- **The package's own scheduling tests run on it.** That keeps them fast and repeatable.

## What it guarantees

- **Freshness travels with the value.** Ages come from the monotonic clock, so a wall-clock change cannot make data look newer. A [derived](#values-computed-from-others) reading is as old as its oldest input, stale when any input is, and carries an error when any input does.
- **A failure is a reading, not a crash.** A timeout or exception is never raised in a background thread. The status describes the value, so the reading keeps the last good value with its true age, and carries the exception as `reading.error` until a fetch succeeds. The source retries, as [the schedule](#the-schedule) describes. The last good value is kept without limit unless the source sets an [expiry](#limits-on-fetching-and-on-old-values).
- **One fetch in flight per source.** A scheduled poll and any number of `get` callers share one request, and a slow fetch never overlaps its next. That holds for a blocking fetch that is left running when its poller stops or its source is removed: the source is not fetched again until it has ended, whichever poller runs it by then.
- **A caller that stops waiting cancels nothing.** The poller owns the shared fetch. A caller whose timeout passes, whose task is cancelled or whose client disconnects stops waiting, and the fetch runs on for everyone else and stores its result. Only the source's own `timeout`, or stopping the poller, ends a fetch early.
- **A subscription closes with its handle.** `subscribe` and `updates` each return a handle. Closing it, or leaving its `with` or `async with` block, ends the subscription and its demand on the source at that point. A bare `async for` over `updates()` still works, and its subscription closes when the iterator is dropped.
- **Stopping the poller releases everyone.** Each open `updates()` iterator ends, so its loop exits normally, as does one opened on a polled source that no poller runs, once it has given the stored reading, and each call waiting in `get` or `refresh` returns the stored reading as it stands. No value will come after that, so `wait_for` raises its `TimeoutError` and `wait_until_ready` returns `False` without waiting out their time, and both do the same when no poller is running.
- **A change of status is an update.** A stored value that turns stale, or expires, is delivered to subscribers as a reading with its new status, though nothing was fetched. That is how a watcher sees a device go quiet.
- **Callbacks run on the poller, in order.** A `subscribe` callback and the `on_fetch` hook run on the poller's own thread, or on its event loop, one at a time and in the order the readings arrived. A callback is given the reading as it was on arrival, however late it is called. Each must return quickly, because the next waits for it. A callback that falls 1,000 readings behind loses the oldest, and a warning is logged. Leaving the block first runs the callbacks for readings that had arrived. A callback or hook that raises is logged on `aloy.polling` and skipped, and the poller carries on.
- **One rule for every `timeout`.** On a read, `timeout` is the longest the call waits, in seconds, and the return type says what happens at the limit. A call that returns a reading returns the stored one, since a reading always says how good it is. `wait_until_ready` returns `False`. `wait_for` promises a reading that satisfies its predicate, so it raises `TimeoutError`. A source's own `timeout` is a different setting: the longest one fetch may take.
- **No wait is endless by accident.** `get`, `refresh` and `snapshot(max_age=...)` need no `timeout`. Without one, they wait for the fetch they need, after any cooldown, and the source's own `timeout` ends that fetch. Where no fetch can come, a call with no `timeout` returns the stored reading at once, and so does one already waiting when that becomes the case. That is so for a push-only source, for a source whose timed-out blocking fetch still holds its thread, and for one whose group has every `max_concurrent` place held by such fetches. Nothing limits `wait_for` and `wait_until_ready` in this way, so each must be given a `timeout`, and `timeout=None` asks to wait for as long as it takes.
- **A poll is never early, and it can be late.** In an idle program on Linux or Windows one starts within about a millisecond of when it is due, and later when hundreds fall due at once. A thread of the program that never rests delays every poll by 5 ms or more on a standard interpreter, and polls due every 20 ms are then often skipped on Windows and macOS. A free-threaded interpreter has no such delay. macOS is the weakest: beside such a thread, an event loop there skips more of those polls than one that kept time with asyncio's own timers.
- **Newer never loses to older.** Readings are ordered by when their fetch started, so a late result cannot replace a fresher one. Nor can a value that comes with its age, if it is over a second older than one that was fetched, or pushed without an age.
- **One poller per source.** Any number of consumers read a source, but only one poller drives it. Attaching it to a second is an error that says what to do instead.
- **Threads and asyncio alike.** `with` runs on threads and `async with` on the running event loop. A blocking fetch in an asyncio program runs on a thread of the poller's own pool, not of the pool asyncio shares with the application, and an async fetch in a threaded program runs on a private loop. asyncio is the one event loop supported, and uvloop counts, since it is an asyncio loop. An async fetch must be written as an async def: a plain function that returns an awaitable, such as a lambda around a gRPC stub call, raises an error that says to wrap it. Calling the blocking `get()` inside a running loop raises an error that points to `get_async()`.
- **Timeouts are stated honestly.** An async fetch is cancelled. A thread cannot be killed, so a blocking fetch that times out is recorded as an error and its late result is ignored. It keeps its thread until it returns, and its place under a group's `max_concurrent`, since the bus or upstream may still be serving it. Its source starts no other fetch until then, so a dead upstream costs one thread for each source and not one for each poll.
- **Values are shared, not copied.** Every reader of a source receives the same value object, so a value is treated as read-only. A consumer that needs to change one copies it first.
- **Logs record transitions, not polls.** One standard logger, `aloy.polling`, records a source starting to fail, recovering or being dropped. A successful poll logs nothing.

## Starting, stopping and changing a poller

- **A source with no running poller still answers.** `latest()` returns what the source holds. `get` and `refresh` return the stored reading at once, since no fetch can come, and nothing raises. Asking an empty reading for its value then raises `EmptyReadingError` with a message that says no poller is running the source, which is the usual mistake.
- **Stopping does not wait for a blocking fetch.** Async fetches are cancelled, and the block ends once they have. A thread cannot be killed, so a blocking fetch that is still running is left to end by itself, and its result is ignored. A hung upstream therefore never holds up Ctrl-C or the end of the program. The exception is a call that an async fetch makes with `asyncio.to_thread`: the block ends without it, but Python waits for it as the program ends, so a call that may hang belongs in a `def` fetch. A connection that a blocking fetch uses may still be in use for a moment after the block. A [group with a `close`](#a-groups-connection) is the exception: the block waits for its fetches to end, for a limited time, and closes it.
- **A stopped poller starts again.** `with poller:` can be entered again after it has exited, on threads or on whichever event loop is running by then. Its sources keep their readings in between, and the readings go on ageing. Each is polled at once, unless a blocking fetch from before is still running. A test that starts an application several times needs this.
- **Sources come and go while it runs.** `poller.add(robot)` starts polling a source or a group at once, and `poller.remove(robot)` stops it. Any thread or task can call either, a callback or a fetch too, and when the poller is not running they change what it will run. Adding a source that it has already does nothing, and removing one that it does not have raises `KeyError`.
- **Removing a source does not wait.** It releases the calls that wait for the source and ends its `updates()`, as stopping the poller does. A fetch that is running is cancelled or left to end, and what comes of it is ignored. Subscriptions stay with the source: a callback still hears what had arrived, and then what comes once a poller runs the source again.
- **A fleet needs one poller.** A group's `open` and `close` run as they do when the poller starts and stops. So devices that connect and disconnect are added and removed, with no new poller for each change.

## Behind a low-latency service

A service that answers many clients from polled data reads with `latest()`, so its response time never depends on an upstream. Polling runs off the request path, concurrent callers of `get` share one fetch, and an outage leaves handlers serving the last good value with its age. Five features exist for this case.

| Need | What the package provides |
| --- | --- |
| Cold start | A reading has the status empty until the first fetch finishes. `poller.wait_until_ready(timeout)` blocks until every source has a value or the timeout passes, and returns whether every source is ready. It serves startup and readiness probes |
| Bounded waits | `get(max_age=..., timeout=...)` waits no longer than the timeout, then returns the stored reading as it stands, and the caller checks its age |
| Health and metrics | `source.health()` gives a source's named state, how long it has held it, its run of failures and its latest fetch duration. `poller.health()` holds every source's record by name and says whether all are ready. `Poller(on_fetch=...)` feeds a metrics library |
| An upstream to protect | A source's `cooldown` spaces its fetches however many callers ask, and its `expires_after` stops a value being served once it is too old to trust |
| Many sources, one upstream | Intervals take jitter so sources do not fire together, and a group's max_concurrent setting caps how many of its fetches run at once |

## Limits on fetching and on old values

Two settings bound what a source does when callers or outages push it. Both are off unless set.

```python
keys = Source(
    fetch_key_set, name="keys", interval=300.0, timeout=5.0,
    cooldown=30.0,              # no two fetches start within 30 s, whoever asks
    expires_after=86400.0,      # a key set a day old is not served at all
)


async def signing_key(key_id: str) -> Key | None:
    key = keys.latest().value_or({}).get(key_id)
    if key is None:
        # An unknown id may mean the keys have rotated, so look again.
        # While the cooldown has longer to run than this timeout, the call
        # returns at once, so a flood of made-up ids costs the upstream
        # one fetch every 30 s.
        reading = await keys.refresh_async(timeout=2.0)
        key = reading.value_or({}).get(key_id)
    return key
```

- **A cooldown spaces every fetch.** No fetch of the source starts within `cooldown` seconds of the last one starting, whether a poll, a `get`, a `refresh()` or a wake-up asks for it. Without one, a caller who can trigger `refresh()`, such as a client sending tokens signed by unknown keys, makes the service fetch from its upstream as fast as the upstream answers.
- **A call inside the cooldown waits its turn.** `refresh()` and `get()` wait for the next fetch the cooldown allows, up to their own `timeout`, then return the stored reading as it stands. When the cooldown will outlast the timeout, the wait cannot succeed, so the call returns at once. The fetch still runs when the cooldown ends, and one fetch serves every caller that asked during it.
- **A cooldown is at most the interval.** A longer one raises `ValueError`, since the polls could not keep their rate. One as long as the interval lets the rate slip by as much as each poll is late.
- **It stays with the source.** A source whose poller starts again, or that moves to another poller, still waits for the cooldown from its last fetch, so its first poll there can be late.
- **There is no cooldown by default.** A `refresh()` after a command to a robot must fetch now, so the limit is set by the services that need it.
- **An expiry stops a stale value being served for ever.** Once the stored value is older than `expires_after`, the source drops it and reads as empty again, with the error from its latest fetch. Without one, a revoked key or a withdrawn permission would be honoured for as long as the upstream stayed unreachable.
- **Expired is empty, not a fourth status.** One check for `"empty"` covers a cold start and an expiry alike, and the dropped value is freed when the source is next read, fetched or pushed to, or as its subscribers are told. A source whose value has expired is no longer ready, so `wait_until_ready` and `health().ready` report it.
- **It can be shorter than `fresh_for`.** A value is then fresh until it expires, and is never stale. One that is shorter than the interval leaves the source empty before each poll, which suits a source that is mostly pushed to or asked for.
- **A pushed value can be too old already.** One whose `at` is further back than `expires_after` is ignored, and so is a saved value that a service starts from. What comes of a fetch that began before a push is still ignored once the pushed value has expired: it is older news, and could undo what the push said.
- **There is no expiry by default.** A robot's last known pose stays available, with its age, for as long as the program runs.
- **The names avoid `max_age`.** `max_age` is the oldest reading one call will accept. `expires_after` is the oldest value the source will hold for anyone.

## Health and metrics

Every source reports a named state, and a poller reports them together. Reading health never counts as a read, so monitoring cannot keep a source awake.

```python
health = robot.battery.health()     # a SourceHealth, fixed when it is handed out
health.state                        # "starting", "ok", "failing", "idle" or "stopped"
health.since                        # when the source entered that state, as a UTC datetime
health.consecutive_failures         # 0 while fetches succeed
health.last_error                   # the latest fetch error, or None if none has failed
health.last_duration                # how long the latest fetch took, in seconds

overall = poller.health()           # a Health
overall.ready                       # True when every source has a value
overall.ok                          # True when no source is failing
overall.sources["spot-3.battery"]   # each source's SourceHealth, by name
overall.as_dict()                   # plain JSON types, for a health endpoint
```

| State | The source |
| --- | --- |
| `starting` | Is awake, and its first fetch has not finished, or it has none and nothing was pushed yet |
| `ok` | Succeeded at its latest fetch. A pushed value counts as a success |
| `failing` | Failed at its latest fetch, and is retrying |
| `idle` | Is asleep under its idle timeout |
| `stopped` | Has no running poller |

- **Health is a fixed record, as a reading is.** It is a snapshot of the moment it was asked for, and it pickles and compares.
- **`ready` is for a readiness probe.** It asks whether every source has a value to serve. A source that is failing while it still holds a value stays ready, so one upstream outage does not take the service out of rotation. A source that is empty, at a cold start or after an expiry, is not ready.
- **`ok` is for a dashboard or an alert.** It turns false on the first failed fetch of any source.
- **There are no streak thresholds.** A caller who wants to ignore a single failure compares `consecutive_failures` with its own limit.
- **A fetch that hangs goes on counting.** A blocking fetch that timed out and still runs holds up the source's later polls. Each poll missed counts in `consecutive_failures`, or a dead upstream would show one failure for ever.
- **Counts outlast the poller.** A source keeps them when its poller starts again. If it had succeeded it is then `ok` at once, and not `starting`.
- **A fetch that a push overtook is no failure.** Its error is dropped, as the reading's is, so the source stays `ok`. It is still the latest fetch, so `last_error`, `last_duration` and `on_fetch` have it.
- **Names are made unique.** A second source of the same name is `"name (2)"` in `sources`.
- **`as_dict()` is safe to serialise.** It holds strings, numbers, booleans and `None`, with no `nan` or `inf`, and each error as its type and message.

A poller's `on_fetch` hook is the route to metrics. It is called once for each fetch that finishes, whether it worked or not.

```python
def record(event: FetchEvent) -> None:
    FETCH_SECONDS.labels(event.source.name).observe(event.duration)
    if event.error is not None:
        FETCH_FAILURES.labels(event.source.name).inc()


poller = Poller(fleet, jobs, summary, on_fetch=record)
```

| Member | What it is |
| --- | --- |
| `source` | The source that was fetched |
| `started` | When the fetch started, as a UTC `datetime` |
| `duration` | How long it took, in seconds |
| `error` | The exception if it failed, otherwise `None` |

- **One hook serves any metrics library.** A Prometheus histogram and an OpenTelemetry span are each a few lines in a recipe, and the package depends on neither.
- **A timeout is told as it happens, and once.** What becomes of the fetch later is not told, and neither is a fetch that was cut short because the poller stopped or removed its source: that says nothing about the upstream.
- **It runs as a callback does.** The poller calls it on the thread, or the event loop, that calls back its subscribers, one call at a time and in order. What it raises is logged. It must be a plain function, and it loses the oldest event when 1,000 wait for it.
- **There is no callback for transitions.** `subscribe(callback, changed=True)` already reports a source that starts to fail or recovers, and the `aloy.polling` logger records the same transitions: one `WARNING` with the error, and no traceback, as a source starts to fail, and one `INFO` as it recovers.

## Polling only while the data is wanted

A source with an `idle_timeout` polls at its interval while something is reading it, and stops once nothing has read it for that long. It suits data that is slow to fetch and wanted at irregular times: polling keeps it fresh through a burst of requests, and the upstream is left alone between bursts. The default is no idle timeout, so a source polls for as long as its poller runs.

```python
report = Source(fetch_report, interval=5.0, idle_timeout=10.0)
```

| Time | Event | Result |
| --- | --- | --- |
| 0 s | A client reads `report` | The source wakes and fetches at once |
| 0–10 s | More reads arrive | It polls every 5 s, and each read resets the 10 s countdown |
| 12 s | Last read | The countdown now ends at 22 s |
| 22 s | Nothing has read it for 10 s | Polling stops. The last reading stays stored and ages |
| 60 s | A client reads it | It wakes and fetches at once |

- **Any read counts as access.** `latest`, `get` and `snapshot` each reset the countdown, and reading a derived source counts for its inputs. `health()` does not count, so monitoring cannot keep a source awake.
- **A subscription is standing demand,** and so is a collector. A source with an open one stays awake until it is closed. The countdown starts then.
- **So is a call that waits.** A source is awake for as long as `get`, `refresh`, `wait_for` or `wait_until_ready` waits for it, or a wait longer than the idle timeout would never end.
- **A push is not a read,** and neither is a fetch that looks at its own source's last value. Either would keep a source awake that nobody uses. `wait_until_ready` reads only the sources that have no value yet, so a readiness probe that calls it does not keep the rest awake.
- **A read wakes a sleeping source.** `latest()` returns the stored reading with its true age and starts a fetch without blocking. `get(max_age=..., timeout=...)` waits for that fetch, up to its timeout.
- **Waking never polls faster than the interval.** A source sleeps from the first poll that it misses. One that is read after its countdown has ended and before that poll was due keeps its rate, as if it had been awake all along.
- **A source starts awake.** Starting the poller, or adding the source to one that runs, counts as an access, so `wait_until_ready` works and the first client has data.
- **The first read after a quiet period cannot be fresh.** The idle timeout should be longer than the usual gap between bursts of requests, and a source that must always be fresh takes no idle timeout.
- **Freshness and the idle timeout are separate clocks.** Freshness says when a reading counts as stale. The idle timeout says when polling stops.

## Example: a FastAPI service over three upstreams

This service answers its clients from three polled services: a fleet service that is always wanted, a job queue wanted in bursts, and an analytics summary that takes several seconds to fetch and is wanted irregularly. It is a sketch of the intended API, since the package is not yet built.

```python
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Response

from aloy.polling import Poller, Reading, Source, snapshot

log = logging.getLogger(__name__)
client = httpx.AsyncClient()


def fetcher(url: str):
    async def fetch() -> dict:
        response = await client.get(url)
        response.raise_for_status()
        return response.json()
    return fetch


# Fast and always wanted: polled for as long as the service runs.
fleet = Source(
    fetcher("http://fleet.internal/status"),
    name="fleet", interval=1.0, timeout=0.5, jitter=0.1,
)

# Wanted in bursts: polled every 2 s, but only while clients are reading it.
jobs = Source(
    fetcher("http://jobs.internal/queue"),
    name="jobs", interval=2.0, timeout=1.0, idle_timeout=30.0,
)

# Slow to fetch and wanted irregularly: kept warm for 2 minutes after
# the last read, then left alone.
summary = Source(
    fetcher("http://analytics.internal/summary"),
    name="summary", interval=15.0, timeout=10.0, idle_timeout=120.0,
)

poller = Poller(fleet, jobs, summary)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with poller:                       # every source starts awake
        if not await poller.wait_until_ready_async(timeout=15.0):
            log.warning("serving before every source has a first reading")
        yield
    await client.aclose()


app = FastAPI(lifespan=lifespan)


def part(reading: Reading) -> dict:
    if reading.status == "empty":            # not yet read: it has no value or age
        return {"status": "empty"}
    return {"data": reading.value, "age": reading.age, "status": reading.status}


@app.get("/overview")
async def overview() -> dict:
    # Stored readings only, so no I/O. Reading jobs and summary here
    # also resets their idle countdowns and wakes them if asleep.
    snap = snapshot(fleet, jobs, summary)
    return {
        "fleet": part(snap[fleet]),
        "jobs": part(snap[jobs]),
        "summary": part(snap[summary]),
    }


@app.get("/summary")
async def usage_summary(response: Response) -> dict:
    # Awake: the stored reading is under 15 s old and returns at once.
    # Asleep: this wakes the source, waits 200 ms, then serves the old
    # reading as it stands while the slow fetch finishes in the background.
    reading = await summary.get_async(max_age=30.0, timeout=0.2)
    if reading.status == "empty":
        raise HTTPException(503, "summary not yet read")
    response.headers["Age"] = str(int(reading.age))
    return part(reading)


@app.get("/ready")
async def ready(response: Response) -> dict:
    health = poller.health()                 # does not count as a read
    if not health.ready:                     # some source has no value yet
        response.status_code = 503
    return health.as_dict()                  # each source's state, by name
```

| Source | When it is fetched |
| --- | --- |
| `fleet` | Once a second for as long as the service runs, whether or not anyone calls the API |
| `jobs` | Every 2 seconds while clients are reading it. It stops 30 seconds after the last read |
| `summary` | Every 15 seconds while it is in use, and not at all when it is not. The first caller after a quiet period gets the old value, with its age, and callers a few seconds later get a fresh one |

- **No handler waits on an upstream.** `/overview` reads three stored values, and `/summary` waits 200 ms at most.
- **A combined endpoint keeps its sources awake.** `/overview` reads all three, so a dashboard that refreshes it every 10 seconds means `jobs` and `summary` never sleep. An idle timeout only saves load on a source read less often than its timeout.
- **A part that is not yet read says so.** The service starts serving before every source has a first reading, and an empty reading has no value or age to return, so `part` checks for it. `/summary` answers 503 instead.
- **Readiness follows the data, not the upstreams.** `/ready` fails only while some source has nothing to serve. An upstream that goes down later leaves its source failing but ready, with its last good value.

## Example: a gRPC service over the same upstreams

The same service on `grpc.aio`, with its three upstreams also reached over gRPC and declared as one `SourceGroup`. The intervals, the snapshot read and the idle timeouts are unchanged from the FastAPI example. It adds a streaming call, `WatchFleet`, which sends a message for each new fleet reading.

```proto
service Site {
  rpc GetOverview(google.protobuf.Empty) returns (Overview);
  rpc GetUsageSummary(google.protobuf.Empty) returns (UsageSummary);
  rpc WatchFleet(google.protobuf.Empty) returns (stream fleet.Status);
}

message Overview {
  fleet.Status fleet = 1;
  jobs.Queue jobs = 2;
  analytics.Summary summary = 3;
  double oldest_age_seconds = 4;
}

message UsageSummary {
  analytics.Summary summary = 1;
  double age_seconds = 2;
  string status = 3;
}
```

```python
import asyncio

import grpc
from google.protobuf.empty_pb2 import Empty

from aloy.polling import Poller, SourceGroup, polled, snapshot

import analytics_pb2, analytics_pb2_grpc     # upstream services
import fleet_pb2, fleet_pb2_grpc
import jobs_pb2, jobs_pb2_grpc
import site_pb2, site_pb2_grpc               # this service


class Upstreams(SourceGroup):
    """The three services this one reads from."""

    async def open(self) -> None:
        # Runs on the event loop when polling starts.
        self._channels = [
            grpc.aio.insecure_channel("fleet.internal:50051"),
            grpc.aio.insecure_channel("jobs.internal:50051"),
            grpc.aio.insecure_channel("analytics.internal:50051"),
        ]
        fleet_channel, jobs_channel, analytics_channel = self._channels
        self._fleet = fleet_pb2_grpc.FleetStub(fleet_channel)
        self._jobs = jobs_pb2_grpc.JobsStub(jobs_channel)
        self._analytics = analytics_pb2_grpc.AnalyticsStub(analytics_channel)

    async def close(self) -> None:
        # Runs when polling stops.
        for channel in self._channels:
            await channel.close()

    # Fast and always wanted: polled for as long as the service runs.
    @polled(interval=1.0, timeout=0.5, jitter=0.1)
    async def fleet(self) -> fleet_pb2.Status:
        return await self._fleet.GetStatus(Empty())

    # Wanted in bursts: polled only while clients are reading it.
    @polled(interval=2.0, timeout=1.0, idle_timeout=30.0)
    async def jobs(self) -> jobs_pb2.Queue:
        return await self._jobs.GetQueue(Empty())

    # Slow to fetch and wanted irregularly: kept warm for 2 minutes.
    @polled(interval=15.0, timeout=10.0, idle_timeout=120.0)
    async def summary(self) -> analytics_pb2.Summary:
        return await self._analytics.GetSummary(Empty())


class SiteService(site_pb2_grpc.SiteServicer):
    def __init__(self, upstreams: Upstreams) -> None:
        self.up = upstreams

    async def GetOverview(self, request, context):
        up = self.up
        snap = snapshot(up.fleet, up.jobs, up.summary)          # no I/O
        fleet, jobs, summary = snap[up.fleet], snap[up.jobs], snap[up.summary]
        if "empty" in (fleet.status, jobs.status, summary.status):
            await context.abort(grpc.StatusCode.UNAVAILABLE, "upstreams not yet read")
        return site_pb2.Overview(
            fleet=fleet.value, jobs=jobs.value, summary=summary.value,
            oldest_age_seconds=snap.oldest_age,
        )

    async def GetUsageSummary(self, request, context):
        # Awake: the stored reading is under 15 s old and returns at once.
        # Asleep: this wakes the source, waits 200 ms, then serves the old
        # reading as it stands while the slow fetch finishes in the background.
        reading = await self.up.summary.get_async(max_age=30.0, timeout=0.2)
        if reading.status == "empty":
            await context.abort(grpc.StatusCode.UNAVAILABLE, "summary not yet read")
        return site_pb2.UsageSummary(
            summary=reading.value, age_seconds=reading.age, status=reading.status,
        )

    async def WatchFleet(self, request, context):
        # One message per new reading. Leaving the block closes the
        # subscription, however the call ends.
        async with self.up.fleet.updates() as readings:
            async for reading in readings:
                if reading.status == "fresh":
                    yield reading.value


async def main() -> None:
    upstreams = Upstreams(name="upstreams")

    server = grpc.aio.server()
    site_pb2_grpc.add_SiteServicer_to_server(SiteService(upstreams), server)
    server.add_insecure_port("[::]:50051")

    async with Poller(upstreams) as poller:      # opens the group, then polls it
        await poller.wait_until_ready_async(timeout=15.0)
        await server.start()
        await server.wait_for_termination()


asyncio.run(main())
```

- **The group owns its connections.** `open` creates the three channels and their stubs on the event loop when polling starts, and `close` shuts the channels when it stops.
- **Each fetch is a method.** A stub method is a callable object, not a coroutine function, so each source is an `async def` method that awaits one stub call and reaches its stub through `self`.
- **A timeout cancels the call.** A source's `timeout` cancels its async fetch, which cancels the RPC the fetch is waiting on.
- **A watcher keeps its source awake.** An open `updates()` subscription counts as demand, so `fleet` would stay awake for a connected client even if it had an idle timeout.
- **A watcher that leaves is let go at once.** The `async with` closes the subscription when the handler exits, whether the client disconnects, the call is cancelled or its deadline passes, so a finished call cannot keep a source polling.
- **Stopping the poller ends every watch.** Each open `updates()` iterator ends when the poller stops, so `WatchFleet` returns and its stream closes cleanly.
- **Messages are shared between readers.** Protobuf messages are mutable. Building `Overview` and `UsageSummary` copies them, so no handler changes the stored value.
- **A threaded server works the same way.** The classic `grpc.server` runs handlers on a thread pool. There the methods are plain `def`s around blocking stub calls, the poller is started with `with`, and handlers call `latest()` or `snapshot`.
- **An upstream stream is the pushed case.** A fleet service with its own streaming call would feed a pushed source: a task reads the stream and calls push for each message.

## Patterns the package documentation shows

Six common needs are met by the existing API, and the package documentation gives each a worked example.

- **One fetch, many values.** A device's state message often holds several values, such as battery, pose and faults. It is polled as one source and its parts are exposed with `@derived`, so there is one upstream call and each part carries the right age.
- **An auth token.** A token that expires is itself a polled source. Other fetches in the group read it through `self.token.latest().value`.
- **Storing readings.** A `Collector` is drained in batches into a database. Recipes cover SQLite, PostgreSQL and a time-series store.
- **A job on a timer.** A function to run every so often, such as one that clears expired sessions, is a source whose value nobody reads: `Source(clear_sessions, interval=30.0)`. The poller starts and stops it with everything else, its health says whether the last run worked and how long it took, and `refresh()` runs it now. Each process that runs a poller runs the job, so a server with four worker processes runs it four times.
- **An answer that has not changed.** An upstream that can say so, such as with HTTP's 304, is taken at its word: `if reply.status_code == 304: return flags.latest().value`. The value is kept and its age starts again. Reading the source inside its own fetch does not wait for anything.
- **A limit on what a client is sent.** `updates()` skips to the newest reading, so `await asyncio.sleep(0.5)` at the end of the loop sends at most two readings a second, each the newest there is, and still sends the first change after a quiet spell at once. Sending only what has changed enough is an `if` in the same loop, against the last value sent.

## What it does not cover

- **Keys that are read once.** A keyed source suits a key that is read repeatedly, such as a client watching one queue. A one-off lookup from an open-ended space, such as any user ID, would be polled after nobody wants it. That is a keyed cache with expiry and belongs to a caching library.
- **State shared across processes.** Each process that starts a poller polls independently, which multiplies upstream load and lets workers briefly disagree. One free-threaded process with many threads avoids both. Sharing readings between processes needs an external store.
- **Carrying messages between services.** HTTP, gRPC or a message broker does that, and finds the other service. A source fetches or is pushed what they bring.

## Candidates for later

- **A name for a periodic job.** A call such as `every(30.0, clear_sessions)` would say what a job on a timer is more plainly than a source does. It is added only if the recipe for a job as a source reads badly.
- **Rates that adapt.** A source that polls faster or slower as conditions change. It is hard to define well, and it would only be added in a form whose behaviour is fully visible: the current rate and the reason for it would have to be readable at any time.
- **Sending only what changed.** A service that polls another could name the version it holds and be sent only the keys of a mapping that changed since. It is the first candidate for 0.2, as [described below](#sending-only-what-changed).
- **Long-term schedules.** Schedules tied to the wall clock, such as every day at 09:00. They would be a separate tool, and would have to offer something that job schedulers such as APScheduler do not.
- **A `Recorder`.** A tool that batches readings and hands them to a write function the caller supplies, with a bounded buffer and retries. It is added only if the `Collector` recipes prove fiddly.

### Sending only what changed

The candidate is three names in plain Python that never open a connection. `Feed(source)` answers what has changed in the source's value since a version. `Changes` is one such answer, and carries the value's age. `Replica` applies each answer in turn, and gives a `Fetched` of the whole mapping, ready for a fetch to return.

```python
feed = Feed(fleet)                                  # in the service that has the data
changes = feed.since(cursor)                        # the keys set and removed since then

replica = Replica()                                 # in the service that wants it
fetched = replica.apply(changes)                    # the whole mapping, with its age
```

- **The receiver asks by version.** A lost answer costs nothing, since the next request names the version the receiver really has. A receiver with no version, one too old, or one from before the sender restarted gets the whole mapping.
- **It pays off for large collections that change in part.** In a prototype, 200 robots took 32 kB as JSON, 6.1 kB with gzip and 0.4 kB when only the 1% that had changed was sent. A small value, or one that changes throughout, gains nothing.
- **Plain requests to a load-balanced service gain nothing either.** Each copy of the sender counts its own versions, so with three taking turns every answer was a whole one. A stream stays with one copy and is not affected. A design has to settle whether a version can be made from the content instead.
- **It stays small.** Changes inside a value, and edits made in two places, are left out.

## Why it is designed this way

- **The problem recurs and is usually hand-rolled.** Integrating a robot, a sensor or a service tends to end in the same code: a thread, a loop, a lock and a timestamp, with failure handling added after the first outage.
- **Existing libraries treat it as caching.** [advanced-caching](https://pypi.org/project/advanced-caching/), the closest, offers TTL, stale-while-revalidate and background refresh for function results, and hands back the bare value. For device data the age and the failure state are the point, so here they are part of every reading.
- **Derived values replace shared structures.** A callback that updates a structure read elsewhere needs its own locking and loses track of how old its inputs are. `derive` gives the same result with neither problem.
- **Its scheduler is Rust, and the rest is Python.** The work is waiting on I/O and calling Python functions, which Rust cannot speed up. Knowing when to wake is another matter: a Rust thread waits without the interpreter, so a busy program cannot hold it up, and it can use the most exact timer each system has. A [race](../packages/polling/benches/README.md) on Linux, macOS and Windows settled this before anything else was built. The scheduler is private, so it can change with no change to the API.
- **The contract is settled before the build.** What a reading holds, what a waiting caller can and cannot do, and what health reports are the package's value, so each is decided here and tested, not left to the branch that builds it.
- **A known set of sources is the main case.** A kind of device is a `SourceGroup` class, and a fleet is a dictionary of its instances. A keyed source covers a set that is not fixed, within a cap.
