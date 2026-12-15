# aloy-polling: design

The agreed design of `aloy-polling`, with the reasoning behind it. It is the reference for building the package. [`design.md`](design.md) holds the rules every package shares.

`aloy-polling` keeps a fresh local copy of something remote: a robot's state, a sensor, another service, an IoT device. It fetches on a schedule or on demand, and every value it hands out says how old it is and whether the last fetch worked.

## What it holds

| Name | What it is |
| --- | --- |
| `Source` | A fetch function, `def` or `async def`, plus its policy: interval and jitter, timeout, retry and backoff, how long a value stays fresh, an optional idle timeout, and an optional name used in health reports. A source with no fetch function holds pushed values |
| `Reading` | An immutable result: the value, when it was obtained, its age, whether it is fresh, stale or empty, and the error from the latest fetch if that fetch failed |
| `Poller` | Runs many sources, each at its own rate, on threads or on an event loop. A context manager that starts and stops them cleanly |
| `derive` | A source computed from other sources, recomputed when any input updates |
| `snapshot`, `Snapshot` | Several sources read together, with the age of the oldest and the spread between them. Each reading is looked up by its source |
| `SourceGroup` | A base class whose methods declare the sources of one device or service. A poller runs any number of groups |
| `polled`, `derived` | Decorators that turn a method of a group into a source or a derived source |
| `Collector` | A window of a source's past readings, limited by count and by age |
| `ManualClock` | A clock for tests, on which time moves only when the test advances it |

The poller does the polling. A source describes what to fetch and holds its most recent reading, and does no work by itself. A running poller calls each source's fetch function on that source's schedule and stores the result in the source, which is where consumers read it. A source with no running poller is never refreshed.

A source is read in several ways. `latest()` returns the stored reading and never blocks. `get(max_age=...)` returns a reading that is fresh enough, fetching one if needed, and its `timeout` bounds the wait. `subscribe(callback)` is for side effects such as logging. `get_many(..., max_age=...)` does the same as `get` across several sources at once and returns a `Snapshot`. Each call that can wait has an async twin, such as `get_async`.

`updates()` is the async form of `subscribe`: an async iterator that yields each new reading. A slow consumer skips to the newest reading and never builds a backlog. The subscription ends when the loop exits, and an open iterator counts as demand for the idle timeout.

Three further calls cover common needs. `wait_for(predicate, timeout=...)` returns the first reading whose value satisfies the predicate, and raises `TimeoutError` if none arrives in time. `refresh()` fetches now and returns a reading whose fetch started after the call, which is what a caller needs after sending a command: a fetch already in flight started before the command, so it is not reused. `subscribe` and `updates` take `changed=True` to report only a reading whose value or error differs from the one before.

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
    level = robot.battery.latest().value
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
- **Each instance has its own sources.** One class describes a kind of device and one instance a device, so a fleet is a dictionary of instances.
- **Names and types come from the method.** Health reports use the method names, and the return annotation types the source, which helps type checkers and agents alike.
- **A group can open and close its connection.** Optional `open` and `close` methods, `def` or `async def`, run when polling starts and stops. In asyncio they run on the event loop, where a `grpc.aio` channel has to be created.
- **A fetch can be tested alone.** `Robot.battery.fetch(robot)` calls the raw method with no poller.
- **A group can limit its own traffic.** `SourceGroup(max_concurrent=1)` lets one of its fetches run at a time, which a bus such as Modbus, serial or I2C requires. A higher number caps the load on a shared upstream.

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
- **A push is an ordinary reading.** It wakes waiters, reaches subscribers and recomputes derived sources as a fetched reading does.
- **Polled sources take pushes too.** An upstream that both pushes and answers requests uses one source, and a pushed value counts as newer than a fetch that started before it.
- **The group form is not yet settled.** How a push-only source is declared on a `SourceGroup` is an open detail.

## Collecting a history

`Collector` keeps a window of a source's readings, limited by count, by age or by both. It is built on `subscribe`, so it adds nothing to the scheduler and costs nothing when unused.

```python
with Collector(robot.battery, max_len=1000, max_age=600.0) as history:
    ...
    window = history.readings()       # the window, oldest first
    batch = history.drain()           # return the window and clear it
```

- **A collector is standing demand.** Its source stays awake until the collector is closed.
- **`changed=True` records changes only.** It is the same option that `updates` takes.
- **`drain` is the route to storage.** Writing to a database is a short loop: drain a batch, insert it. The package ships no database adapters, since each would be a dependency to track and the set would never be complete.

## Testing without waiting

Code built on polling is otherwise tested with real sleeps, which is slow and flaky. A poller given a `ManualClock` moves time only when the test says so.

```python
clock = ManualClock()
with Poller(robot, clock=clock):
    clock.advance(10.0)                           # runs every poll due in those 10 s, in order
    assert robot.battery.latest().age == 0.0      # fetched at t = 10
    robot.pose.push(Pose(1.0, 2.0, 0.0))          # set a reading directly
```

- **`advance` returns when the polls have finished.** The next line can assert on the result.
- **`push` sets a reading directly.** A test of a consumer needs no fake upstream.
- **The package's own scheduling tests run on it.** That keeps them fast and repeatable.

## What it guarantees

- **Freshness travels with the value.** Ages come from the monotonic clock, so a wall-clock change cannot make data look newer. A derived reading is as old as its oldest input, stale when any input is, and carries an error when any input does.
- **A failure is a reading, not a crash.** A timeout or exception is never raised in a background thread. The status describes the value, so the reading keeps the last good value with its true age, and carries the exception as `reading.error` until a fetch succeeds. The source retries with backoff.
- **One fetch in flight per source.** A scheduled poll and any number of `get` callers share one request, and a slow fetch never overlaps its next.
- **Newer never loses to older.** Readings are ordered by when their fetch started, so a late result cannot replace a fresher one.
- **One poller per source.** Any number of consumers read a source, but only one poller drives it. Attaching it to a second is an error that says what to do instead.
- **Threads and asyncio alike.** `with` runs on threads and `async with` on the running event loop. A blocking fetch in an asyncio program runs on a worker thread, and an async fetch in a threaded program runs on a private loop. An async fetch must be written as an async def: a plain function that returns an awaitable, such as a lambda around a gRPC stub call, raises an error that says to wrap it. Calling the blocking `get()` inside a running loop raises an error that points to `get_async()`.
- **Timeouts are stated honestly.** An async fetch is cancelled. A thread cannot be killed, so a blocking fetch that times out is recorded as an error and its late result is ignored.
- **Values are shared, not copied.** Every reader of a source receives the same value object, so a value is treated as read-only. A consumer that needs to change one copies it first.
- **Logs record transitions, not polls.** One standard logger, `aloy.polling`, records a source starting to fail, recovering or being dropped. A successful poll logs nothing.

## Behind a low-latency service

A service that answers many clients from polled data reads with `latest()`, so its response time never depends on an upstream. Polling runs off the request path, concurrent callers of `get` share one fetch, and an outage leaves handlers serving the last good value with its age. Four features exist for this case.

| Need | What the package provides |
| --- | --- |
| Cold start | A reading has the status empty until the first fetch finishes. `poller.wait_until_ready(timeout)` blocks until every source has a value or the timeout passes, and returns whether every source is ready. It serves startup and readiness probes |
| Bounded waits | `get(max_age=..., timeout=...)` waits no longer than the timeout, then returns the stored reading as it stands, and the caller checks its age |
| Health and metrics | Each source reports its update rate, last fetch duration and failure count. `poller.health()` summarises every source by name in one call |
| Many sources, one upstream | Intervals take jitter so sources do not fire together, and a group's max_concurrent setting caps how many of its fetches run at once |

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

- **Any read counts as access.** `latest`, `get`, `snapshot` and `get_many` each reset the countdown, and reading a derived source counts for its inputs. `health()` does not count, so monitoring cannot keep a source awake.
- **A subscription is standing demand.** A source with an active subscriber stays awake until the subscription is removed.
- **A read wakes a sleeping source.** `latest()` returns the stored reading with its true age and starts a fetch without blocking. `get(max_age=..., timeout=...)` waits for that fetch, up to its timeout.
- **A source starts awake.** Starting the poller counts as an access, so `wait_until_ready` works and the first client has data.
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
        "oldest_age": snap.oldest_age,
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
    if not health.ready:
        response.status_code = 503
    return health.as_dict()
```

| Source | When it is fetched |
| --- | --- |
| `fleet` | Once a second for as long as the service runs, whether or not anyone calls the API |
| `jobs` | Every 2 seconds while clients are reading it. It stops 30 seconds after the last read |
| `summary` | Every 15 seconds while it is in use, and not at all when it is not. The first caller after a quiet period gets the old value, with its age, and callers a few seconds later get a fresh one |

- **No handler waits on an upstream.** `/overview` reads three stored values, and `/summary` waits 200 ms at most.
- **A combined endpoint keeps its sources awake.** `/overview` reads all three, so a dashboard that refreshes it every 10 seconds means `jobs` and `summary` never sleep. An idle timeout only saves load on a source read less often than its timeout.
- **The health object is not yet settled.** `health.ready` and `health.as_dict()` stand in for whatever shape it takes.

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
        # One message per new reading, until the client disconnects.
        async for reading in self.up.fleet.updates():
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
- **A watcher keeps its source awake.** An open `updates()` iterator counts as demand, so `fleet` would stay awake for a connected client even if it had an idle timeout.
- **Messages are shared between readers.** Protobuf messages are mutable. Building `Overview` and `UsageSummary` copies them, so no handler changes the stored value.
- **A threaded server works the same way.** The classic `grpc.server` runs handlers on a thread pool. There the methods are plain `def`s around blocking stub calls, the poller is started with `with`, and handlers call `latest()` or `snapshot`.
- **An upstream stream is the pushed case.** A fleet service with its own streaming call would feed a pushed source: a task reads the stream and calls push for each message.

## Patterns the package documentation shows

Three common needs are met by the existing API, and the package documentation gives each a worked example.

- **One fetch, many values.** A device's state message often holds several values, such as battery, pose and faults. It is polled as one source and its parts are exposed with `@derived`, so there is one upstream call and each part carries the right age.
- **An auth token.** A token that expires is itself a polled source. Other fetches in the group read it through `self.token.latest().value`.
- **Storing readings.** A `Collector` is drained in batches into a database. Recipes cover SQLite, PostgreSQL and a time-series store.

## What it does not cover

- **Keys that are read once.** A keyed source suits a key that is read repeatedly, such as a client watching one queue. A one-off lookup from an open-ended space, such as any user ID, would be polled after nobody wants it. That is a keyed cache with expiry and belongs to a caching library.
- **State shared across processes.** Each process that starts a poller polls independently, which multiplies upstream load and lets workers briefly disagree. One free-threaded process with many threads avoids both. Sharing readings between processes needs an external store.

## Candidates for later

- **Rates that adapt.** A source that polls faster or slower as conditions change. It is hard to define well, and it would only be added in a form whose behaviour is fully visible: the current rate and the reason for it would have to be readable at any time.
- **Conditional fetches.** A fetch that can answer "unchanged", such as an HTTP request that returns 304, and so renews a reading's age without sending the value again.
- **Long-term schedules.** Schedules tied to the wall clock, such as every day at 09:00. They would be a separate tool, and would have to offer something that job schedulers such as APScheduler do not.
- **A `Recorder`.** A tool that batches readings and hands them to a write function the caller supplies, with a bounded buffer and retries. It is added only if the `Collector` recipes prove fiddly.

## Why it is designed this way

- **The problem recurs and is usually hand-rolled.** Integrating a robot, a sensor or a service tends to end in the same code: a thread, a loop, a lock and a timestamp, with failure handling added after the first outage.
- **Existing libraries treat it as caching.** [advanced-caching](https://pypi.org/project/advanced-caching/), the closest, offers TTL, stale-while-revalidate and background refresh for function results, and hands back the bare value. For device data the age and the failure state are the point, so here they are part of every reading.
- **Derived values replace shared structures.** A callback that updates a structure read elsewhere needs its own locking and loses track of how old its inputs are. `derive` gives the same result with neither problem.
- **It is pure Python on purpose.** The work is waiting on I/O and calling Python functions, which Rust cannot speed up. The package keeps the standard shape, so a Rust scheduler can replace the Python one, with no change to the API, if a tick-jitter benchmark shows it keeps better time.
- **A known set of sources is the main case.** A kind of device is a `SourceGroup` class, and a fleet is a dictionary of its instances. A keyed source covers a set that is not fixed, within a cap.
