# Decisions

Choices that constrain later work, newest first. Each is a date, the
choice and the reason. To change one, add a new entry that says what it
replaces and why; do not edit or argue an old one.

2027-01-01 · In polling, a group's `open` and `close` run as its fetches do: an `async def` on the event loop, and a `def` on a thread. This replaces the design's rule that in asyncio both run on the loop. Starting a poller does not wait for `open`. One that fails raises nothing: the group's sources read as failed with its error, and it is tried again after 1, 2, 4, up to 30 s, or once a call asks for a fetch. `close` runs once for each `open` that worked, before the block ends, and never beside a fetch. `SourceGroup(open_timeout=10.0, close_timeout=5.0)` limits both.
  Why: a `def` that connects would hold up every request of a service. One device that is down must not keep a fleet from starting. Closing a `sqlite3` connection during a query crashed the program in 10 of 10 tries, and a call that was blocked on a socket stayed so after its close. A `close` left to a thread was lost in 20 of 20 programs that ended just after the block, and a robot would keep its lease.

2027-01-01 · In polling, a poller runs all the sources of a `SourceGroup` or none, and one given a single source of a group raises `TypeError`. A subclass can declare another source under the same name, and what is derived from it follows. Assigning to such an attribute raises `AttributeError`. A group with no `name` has that of its class. A `polled` method with parameters raises `TypeError` until keyed sources are built.
  Why: a source alone would be fetched with its group's connection closed and its limit on traffic ignored. A test needs a fake device that differs in one source. `robot.battery = 80.0` is easily written for a push, and would leave a number where every reader expects a source.

2027-01-01 · In concurrency, free-threaded Python no longer counts the references to an `AtomicInt` once `add` finds that another thread changed it at the same moment. This is the third use of `unsafe` in the repository, one call to Python, and it stays denied everywhere else, for channels and references too. Such a counter is freed at a garbage collection, and no longer as soon as nothing refers to it.
  Why: with several threads, most of the time of `self.count.add(1)` went on the count of references, and on some processors it took as long as a lock around an `int`. It now takes 0.5 to 0.9 times as long as it did. A counter that one thread uses, or that threads use in turn, is freed as before.

2027-01-01 · In polling, a `Collector` keeps one reading for each value that its source gets, and none for a fetch that fails or a value that turns stale. The source puts it in the window itself, with or without a poller, which replaces the design's rule that a collector is built on `subscribe`. `max_age` is the age of the value, as in `get`, and holds each time the window is looked at. With neither `max_len` nor `max_age`, it raises `TypeError`.
  Why: an outage of 1,000 polls filled a window of 1,000 with copies of the last value. Filled by a callback, the newest value was missing just after 1,500 of 1,500 pushes, and 458 on a free-threaded build, and each took five times the CPU. A window with no limit takes ever more memory.

2027-01-01 · In polling, a snapshot's `skew` is the oldest age in it less the newest. All its ages are of one moment, and what its sources hold is looked at once. A `timeout` with no `max_age` raises `TypeError`, and `snapshot_async` requires a `max_age`.
  Why: `at` is a time by the system's clock, which can be changed. Two parts of one message, each read with `latest()`, were from different messages in 14% of tries on a free-threaded build. With no `max_age` nothing is waited for, so a `timeout`, or an `await`, would only look as if something were.

2027-01-01 · In concurrency, a function that a `ConcurrentMap` runs may read the map, and gets a `RuntimeError` if it changes it, at any key. An `async def` function raises `TypeError`. Loops, `items()`, `values()` and `==` read a snapshot, and `copy()` and `|` return a plain dict. `update`, `|=` and `clear` go key by key. The map has no lock: a call marks its key as busy with `dict.setdefault`, which looks and marks in one step. Threads that wait for a key get it in turn, and one that leaves a free key for 50 ms loses its turn.
  Why: two functions that each change the other's key would wait for each other, and only now and then, so a rule by key would hide it. A coroutine can be awaited once, so the second caller would get an error. A loop over a plain dict fails when another thread adds a key. A bulk change in one step would have to wait for every function that runs, and hold up every thread meanwhile. With one lock inside, threads at different keys queued for it, which made short changes up to twenty times slower on Python 3.12 and 3.13, and Ctrl-C could leave it held. Without turns, a thread that kept changing a key let no other have it. A thread whose turn it is may be at a signal's handler, which can itself wait for another change to the key.

2027-01-01 · In polling, the value of a derived source is computed by the first read after the value of an input has changed, on the thread that reads, and for a callback on the poller. A function that raises gives an empty reading with the exception. This replaces the design's two rules that the function runs on the poller, and that the last value stays as it does for a failed fetch.
  Why: computed on the poller, a value was missing in over half of the reads just after `wait_until_ready`, and behind just after every push. Each part of a message also cost 16 to 28 µs of CPU at every poll, read or not. Which value was the last would depend on who had read it.

2027-01-01 · In polling, a derived source is empty while any input is, and its function is then not called. `get` and `refresh` on it fetch its inputs together and wait once. Its `health()` is that of the input doing worst. `push` to one, a `Poller` given one and an async function each raise `TypeError`.
  Why: a function that had to handle missing values would hide which input has none. A derived source fetches nothing, so it has no health of its own and nothing for a poller to do, and an error that names its inputs says more than one that does nothing.

2027-01-01 · In polling, a fetched value does not replace the one held if it is older by over a second, however long the reply took, and the fetch still counts as a success. Pushes with an age replace each other in the order they come. One is ignored only if it is as much older than a value fetched, or pushed without an age.
  Why: with three replicas that are up to 10 s behind, 46% of polls took a value back in time. With this 9% do, by a second at most. An age is not exact: a reply takes time, and HTTP sends whole seconds. To compare ages to the last digit turned a newer value away at every poll, after one that had looked too new, and let the "open" of a door win over its "shut" when both messages came together. To go back by less than a second lasts until the next poll, and the reading says how old it is.

2027-01-01 · In polling, a fetch whose value is past `expires_after` has succeeded, and the value is ignored. `wait_for` passes over a fetched value that came stale. `Fetched` has no default for its `age`, and `push(Fetched(...))` raises `TypeError`.
  Why: the upstream did answer, so nothing has failed. Two rules, one for a fetch and one for a push, would be hard to remember. A fetch that returns `Fetched` only now and then would give its source a type that no checker can name.

2026-12-31 · In polling, a fetch that a push overtook counts as no failure, though `last_error`, `last_duration` and `on_fetch` still have it. A blocking fetch that is stuck as its poller starts again has missed the first poll there too. `on_fetch` must be a plain function, and it loses the oldest event when 1,000 wait. `SourceHealth`, `Health` and `FetchEvent` can be made by hand.
  Why: what a source reports has to agree with its reading, which drops that error, while a program's metrics are about the upstream. A slow hook must not fill the memory, and a coroutine that nothing awaits would be lost. A service's health endpoint needs a test with no poller.

2026-12-31 · In polling, a blocking fetch that timed out and still runs adds one to `consecutive_failures` for each poll that it holds up. `on_fetch` hears of a timeout once, as it happens, and not of a fetch cut short because its poller stopped or removed the source. A source keeps its counts when its poller starts again. In `poller.health()`, a second source of the same name is `"name (2)"`. A source that starts to fail logs one `WARNING` with the error and no traceback, and one that recovers logs one `INFO`.
  Why: a dead upstream that never answers would otherwise show one failure for ever, and pass any limit on failures in a row. A deployment that stops a poller is no fault of the upstream, and must not raise an alert. Two sources of one name must both be seen. An outage of an hour is two lines in a log, not thousands.

2026-12-31 · In concurrency, `AtomicInt.add` takes its argument from Python by a function written by hand, with two short `unsafe` blocks. It does the sum for an `int`, and passes every other call on to the method that PyO3 makes. It takes `delta` by position only. This is the second use of `unsafe` in the repository, after that of 2026-12-26 for `Channel`, and it stays denied everywhere else.
  Why: PyO3 takes longer to unpack one argument than the sum takes. Python 3.15 made its own locks a third faster, and `add` was then 1.5 times as fast as a lock around an `int`, short of the 2 it has to be. By hand it is 2.1 to 2.6 times as fast. No way without `unsafe` gained anything.

2026-12-28 · In concurrency, readers and writers of an `RWLock` take turns: a waiting writer holds back new readers, and after a writer the readers that wait go before the next. To ask for a lock that the thread or task holds raises `RuntimeError`, even to read twice. There is no way to turn a read lock into a write lock. A lock is also let go once the object that took it is thrown away. An `AtomicInt` that is compared with a number raises `TypeError`, as `count += 1` does.
  Why: writers first, as the design had it, starved readers in a trial. A second read works until a writer comes in between, and then hangs. Two readers who both waited to write would wait for each other. A signal's handler that raises just as a lock is taken can keep a `with` statement from ending, as it can with `threading.Lock` on Python 3.14. `count == 5` would always be false, and hide the missing `.value`.

2026-12-28 · In concurrency, the object that an `AtomicRef` holds is in a slot of its Python class, and Rust replaces it there under a lock. Python reads a slot with no lock and no call.
  Why: settings are read far more than they are replaced. Behind a lock in Rust, a read took three times as long, and with four threads and no GIL longer than behind a `threading.Lock`. To replace the object now takes twice as long as by hand under a lock, some 0.15 µs.

2026-12-28 · In concurrency, a task whose calls find a value each time lets the other tasks run once about 10 ms have gone by. A call with `timeout=0` never does. A tick on a task is as late as asyncio's own timers, up to 16 ms on Windows. Whether a call may block an event loop is judged by the call, not by what the channel holds, so a plain loop over a closed channel is refused too.
  Why: a thread that sent without a pause froze every other task, and giving way costs 1%. A finer tick would take a hidden thread behind every event loop. A blocking call that fails only once the channel is empty passes its test and freezes the program later.

2026-12-28 · In polling, a `cooldown` longer than the `interval` raises `ValueError`. The cooldown stays with the source when its poller starts again or when it moves to another. `expires_after` may be shorter than `fresh_for`, and a value then goes from fresh to empty. A pushed value that is already older than `expires_after` is ignored.
  Why: a cooldown longer than the interval would quietly set the rate in its place. The upstream is the same whichever poller asks it. A default `fresh_for` of two intervals should not have to be set again to give a source an expiry, and a value too old to serve must not be served because it came late.

2026-12-27 · In concurrency, `select` given only ticks and tokens keeps waiting, and does not raise `ChannelClosed`. A receiver that fell behind gets the latest tick to fall due, not the first it missed. `close()` ends a tick, and `send` on one raises `TypeError`.
  Why: `select(heartbeat, stop)` is the plainest loop on a timer that stops when told to. The time of a tick is of use only if it is recent. A loop over a tick on another thread needs an end.

2026-12-27 · In polling, a source asleep under its idle timeout fetches at once when it is read only if it has missed a poll. A call that waits keeps its source awake, and a push, or a fetch that reads its own source, does not. A blocking fetch left running by a restart or by `remove` still counts as the source's one fetch in flight. `poller.remove` does not wait for a fetch.
  Why: a source that a client reads now and then must not be polled more often than its interval. A wait longer than the idle timeout would otherwise hang. A bus or a device that takes one request at a time gets no second one because a program restarted its poller. A call that waited for a stuck fetch would hold up whoever removes a device that has gone.

2026-12-27 · Aloy introduces itself as "Building blocks for Python and Rust", with "Data structures, algorithms and tools" as the second line. This replaces the wording in the entry of 2026-12-22 on packages with no compiled code. Rust still has to earn its place by a benchmark, and that rule stays in `docs/design.md`.
  Why: the old line, "Small Python packages, with Rust where a benchmark earns it", was long, did not say what the packages are for and left out the crates.

2026-12-27 · In polling 0.1, a fetch may return `Fetched(value, age=...)`, and `push` takes `age=` beside `at=`. The age counts from the start of the fetch. A source whose values come with an age has to set its own `fresh_for`.
  Why: a source counted age from arrival, so data from another service looked new. In a chain of three sources, a value 2.15 s old read as 0.001 s old and fresh at the end. An age in seconds, unlike a time, does not need two machines' clocks to agree.

2026-12-27 · Keeping data in sync between services belongs in `aloy-polling`, not in a package of its own, and aloy never carries the messages. Sending only what changed, by key and by version, is the first candidate for polling 0.2. A limit on what is sent and an "unchanged" answer are recipes with no API, so conditional fetches leave the list of candidates.
  Why: it is the same job, a fresh local copy of remote state, and a separate package could not use `Source` or `Reading`. HTTP, gRPC and brokers already carry messages. `updates()` with a sleep already limits what is sent, and a fetch can already return what its source holds. Sending changes cut 32 kB to 0.4 kB when 1% of a collection changed, but it gains nothing on small values, so it can wait.

2026-12-27 · In polling, what `subscribe` and `updates()` return has no public name in 0.1. `help()` on either describes it, and neither pickles nor copies.
  Why: code gets one from a call and closes it, and rarely has to write its type. A name can be added later with nothing broken, and cannot be taken back.

2026-12-27 · In polling, a `subscribe` callback hears every reading, and `updates()` skips to the newest. A callback that falls 1,000 readings behind loses the oldest, and the log says so. Leaving the poller's block first runs the callbacks for readings that had arrived. A source with no fetch needs no poller, except to run callbacks. A fetch that began before a push is out of date, so its value or its error is dropped, and so is a push whose `at` is older than the reading held.
  Why: a history or a saved copy must not miss a value because two came at once, while a client that is streamed to wants the latest. A bounded queue keeps a slow callback from filling the memory. Values that are pushed arrive whether or not anything polls. An error from before a good value says nothing about it.

2026-12-27 · In polling, `updates()` on a source with a fetch and no running poller gives the stored reading and ends. A callback on such a source keeps what comes for the poller that starts next. `wait_for` does not accept a pushed value that is stale on arrival, and `get` does not join a fetch that a push has made out of date. An `async def` callback and a pushed awaitable each raise `TypeError`.
  Why: nothing would end the loop of a reader that no poller serves, while a callback holds nobody up. An old value should not end a wait, whether it was there before the call or came after it. A coroutine that nothing awaits would be lost with no error where it was made.

2026-12-26 · `Channel`'s binding has the one `unsafe` block in the repository. On free-threaded Python it counts the channel's reference to a value among those of other threads, not among the sender's. `unsafe` stays denied everywhere else.
  Why: a receiver that drops a sender's reference has to hand it back under a lock inside Python, and the two threads fight over that lock. On AMD processors a value took 0.8 µs that way and takes 0.2 µs without it. Five ways round it without `unsafe` gained nothing.

2026-12-26 · `aloy-concurrency` ships a fourth wheel kind, `cp315t`, for free-threaded 3.15 alone. Its `abi3t` wheel stays, for 3.15 with the GIL and for later Pythons. A release without the fourth is refused like any other that is not whole. This adds to the entry of 2026-12-10 on PyO3's features and to those of 2026-12-22 on whole releases.
  Why: the `abi3t` wheel sees nothing of how Python counts references, so it cannot have the `unsafe` block, and a channel on 3.15t would stay slow.

2026-12-25 · In concurrency, a value enters or leaves a channel only while the thread holds the interpreter. A waiting thread lets go of it only to sleep, and takes its value once it has the interpreter again.
  Why: Python's garbage collector counts the references a channel holds. A thread that took a value during the count, without the interpreter, had the value finalised while it was still in use, in 5% of tries on a free-threaded build.

2026-12-25 · A channel that drops its oldest value must have a capacity, or it raises `ValueError`. `send` does not say when it has dropped a value. In concurrency, as in polling, a negative `timeout` raises `ValueError`.
  Why: a channel with no capacity could never drop, so asking for it is a mistake. A sender that drops has chosen not to care which values are lost. A negative timeout is a sum gone wrong, and one rule for both packages is easier to guess.

2026-12-25 · In polling, `wait_for` raises its `TimeoutError` as soon as the poller stops, or at once if none is running and the stored reading will not do, with a message that says so. `wait_until_ready` returns `False` in the same cases. A fetch that waits for its own source raises an error. On a manual clock, time stands still while a read call is not waiting, and a value that arrives just as a call's time runs out is in time. With `timeout=0`, `get` and `refresh` ask for a fetch and return what was stored before it.
  Why: no value can come once nothing fetches, so a wait to the end would only hide the mistake. A fetch that waited for itself would hang until its timeout. A test whose result depended on how fast its threads ran would fail now and then.

2026-12-25 · In polling, `get()` with no `max_age` accepts any fresh reading, and `wait_for` accepts the stored reading only while it is fresh. On a manual clock, `get` and `refresh` start their fetch at once, and every read call's `timeout` runs on that clock.
  Why: `fresh_for` already says how old a value of that source may be. A stale value that ended a `wait_for` would report a condition that may be long past. A test that calls `get` would otherwise hang until something advanced the clock.

2026-12-23 · Stopping a poller does not wait for a blocking fetch that is still running: the fetch is left to end by itself and its result is ignored, while async fetches are cancelled and waited for. `ManualClock` gains `sleep` and `sleep_async`, which let a fetch in a test take the clock's time.
  Why: a hung upstream must not hold up Ctrl-C or a deployment, and a thread cannot be killed. Without a way to take manual time, no test could reach a timeout or a skipped poll without a real wait.

2026-12-23 · `aloy-concurrency` 0.1 has ten public names. `CancelToken` joins: a flag set once, by a call or by a timeout, that wakes every thread and task waiting on it and that `select` accepts. `after` goes, since a token with a timeout does its job, and `synchronized` goes, since wrapt has it. `ConcurrentMap` stays for convenience and is plain Python, and its atomic change is `update_value`, because `update` on a mapping is its bulk load. This replaces the list in the entry of 2026-12-13 on `aloy-concurrency`, and keeps channels with `select` as its centre.
  Why: a value sent to a channel reaches one receiver, so a channel cannot tell ten workers to stop. In a prototype the map ran at 1.1 to 1.5 times the speed of a dict with a lock on four threads without the GIL, short of what Rust must show, but its two compound calls are easy to get wrong by hand.

2026-12-23 · In concurrency, a wait that ends early loses nothing: a woken waiter takes the value itself, and none is handed to it. `select` returns a set token first, then takes from the ready channel it has gone longest without choosing, skips closed channels, and raises `ChannelClosed` once every channel is closed and empty, ticks and tokens aside. Every wait raises `TimeoutError` at its `timeout`, except a token's `wait`, which returns whether it is set. A blocking call that could wait raises on a running event loop. A full channel holds its sender back or, if told to, drops its oldest value. `receive_many` has no `send_many` beside it.
  Why: a cancelled request must not swallow a job, a stop signal must not queue behind work, a loop with a heartbeat must end when its channels do, and a half-sent batch could not say what had been sent.

2026-12-23 · The channel core of `aloy-concurrency` is the package's own Rust, not a binding of crossbeam-channel.
  Why: crossbeam's channels wake threads only, and one channel has to wake threads and asyncio tasks alike.

2026-12-23 · Polling's scheduler is written in Rust and is private: it keeps each source's schedule, and wakes the threads or the event loop that fetch. Sources, readings, the poller and every policy, such as retries and cooldowns, stay in Python. `aloy-polling` therefore ships the three wheel kinds, as every package does. This replaces the entries of 2026-12-13 and 2026-12-22 that make it pure Python, and no package is built as a `py3-none-any` wheel.
  Why: raced on Linux, macOS and Windows, in an idle program it starts a lone asyncio poll at least three times as soon on Linux and nearly 20 times as soon on Windows, and it is mostly ahead with many polls at once. It waits without the interpreter, so a busy program holds it up less. Beside a busy thread it starts fewer asyncio polls than Python does on macOS, and one blocking poll a quarter later on Windows. Both were accepted.

2026-12-22 · A polling snapshot's `oldest_age` and `skew` raise `EmptyReadingError` while any of its readings is empty. On a read, `timeout` may be left out of `get`, `refresh` and `snapshot`, which then wait for the fetch they need, and must be given to `wait_for` and `wait_until_ready`, where `None` means no limit. Where no fetch can come, a call without a `timeout` returns the stored reading.
  Why: an age that skips the empty readings makes a snapshot look complete. A source's own `timeout` ends every fetch, so a wait for one is limited already, and a wait that nothing limits should be asked for, not forgotten.

2026-12-22 · In polling, a `timeout` on a read is the longest the call waits, and the return type says what happens at the limit: a call that returns a reading returns the stored one, `wait_until_ready` returns `False`, and `wait_for` raises `TimeoutError`. A new subscriber is given the stored reading first, and a value that turns stale or expires is delivered as an update. Callbacks run on the poller, in order, and one that raises is logged and skipped. A source with no running poller answers from what it holds and raises nothing, a stopped poller starts again, and sources are added and removed while it runs. Blocking fetches run on the poller's own threads, one at most for each source, and asyncio is the one event loop supported.
  Why: the design left each of these unstated, and a caller would otherwise learn the answer from an outage.

2026-12-22 · `get_many` is dropped: `snapshot` given a `max_age` fetches as `get` does, and `snapshot_async` is its twin. A push-only source on a group is declared with `pushed`. A periodic job gets no name of its own in 0.1, since a source whose value nobody reads does the work and a recipe shows it. A reading's `status` and a health `state` are plain strings typed as `Literal`. This changes the names listed in the entry of 2026-12-13.
  Why: one name for reading several sources together is easier to guess than two, and every new name counts against a small surface.

2026-12-22 · A polling source keeps a fixed rate: each poll is due one interval after the last was due, a poll that would overlap a running fetch is skipped, and a fetch on demand restarts the count. `jitter` is a fraction of the interval, and there is none by default. A failed fetch is retried after `retry_after`, 1 s by default, with the wait doubling until it reaches the interval, and a failing source never polls slower than its interval. `timeout` defaults to the interval and `fresh_for` to twice it, and a reading's age counts from when its value arrived.
  Why: a control loop needs samples that do not drift, a hung fetch must not stall a source for good, and a reading should turn stale when one poll has been missed. Slowing down while failing is left to rates that adapt.

2026-12-22 · Linux wheels are built for musl as well as glibc, as `musllinux_1_2` on x86_64 and aarch64, and tested in an Alpine Linux container. A whole release is now three wheel kinds for seven platforms, from the same five runners. This extends the entry on whole releases, which counted five.
  Why: Alpine Linux is a common base for the services aloy is aimed at, and without a musl wheel pip builds the sdist there, which takes a Rust toolchain.

2026-12-22 · Every wheel and sdist carries both licence texts. Each package and the bundle keeps exact copies beside its `pyproject.toml` and lists them in `license-files`, and `just wheels` refuses a built file without them.
  Why: both licences ask that their text goes with every copy, a build backend cannot reach the copies at the root, and `aloy-structures` 0.1.0 and `aloy` 0.3.0 went to PyPI without them.

2026-12-22 · Every crate declares Rust 1.88 as its minimum, and `just check` and CI build the workspace on it. The value rises on purpose, with a patch release of each published crate, not by accident.
  Why: `aloy` 0.1.0 and `aloy-structures-core` 0.1.0 were published declaring 1.85 while their code used let chains, which need 1.88, and nothing built on the declared version to show it.

2026-12-22 · `aloy-polling` 0.1 is the fourth milestone and `aloy-concurrency` 0.1 the fifth, with `aloy-geometry` and `aloy-graphs` after them. This replaces the roadmap's order of geometry, polling, graphs, concurrency.
  Why: aloy is to win developers who build services on libraries such as FastAPI and gRPC, with recipes that solve their common problems, and polling and concurrency are the packages those recipes are written with.

2026-12-22 · A package with no compiled code ships as one `py3-none-any` wheel, built without maturin, and that wheel is its whole release. `aloy-polling` is the first: its empty Rust crates go, and its tick-jitter benchmark runs before anything else is built, so Rust or Python is settled before 0.1.0. Aloy calls itself Python packages with Rust where a benchmark earns it, not packages with Rust cores. This narrows the entry on whole releases to compiled packages, and keeps the entry that polling is pure Python unless a benchmark says otherwise.
  Why: a pure-Python package built as platform wheels would install on fewer platforms than it runs on, and would claim Rust that it does not have.

2026-12-22 · Polling health is a fixed record for each source: a named state (`starting`, `ok`, `failing`, `idle` or `stopped`), `since`, `consecutive_failures`, `last_error` and `last_duration`. `poller.health()` adds `ready` and `ok`, and `Poller(on_fetch=...)` receives one event for each finished fetch. Streak thresholds, a transition callback and a call for seeding are left out: `consecutive_failures`, `subscribe(changed=True)` and a `push` before the poller starts do their work. This settles the health object, which the milestone had left to the branch that builds it.
  Why: the contract is the package's value, so it is settled before the build, and each thing left out is already within reach of a name the package has.

2026-12-22 · A polling source takes two limits, both off by default. `cooldown` keeps any two fetches of the source that far apart, whoever asks, and `expires_after` drops a value that old, so the source reads as empty again and no fourth status is added. A caller that stops waiting never cancels the shared fetch, and a subscription is a handle that closes.
  Why: without a cooldown a client can make a service hammer its upstream, and without an expiry a revoked key is served for as long as the upstream is down. Both are off by default because a `refresh()` after a robot command must fetch at once, and a robot's last known pose should not vanish.

2026-12-22 · A polling `Reading` is fixed when it is handed out: its `age` and `status` do not change, and it carries `at`, the UTC time its value was obtained. An empty reading has only a status and the latest error: `value`, `age` and `at` raise `EmptyReadingError`, a `LookupError`, and `value_or(default)` gives a fallback. A reading holds no clock, so it pickles and copies when its value and error do, and equality compares errors by type and arguments.
  Why: a live age lets two looks at one reading disagree and cannot cross to another process, `None` is a value a fetch may return, and a forgotten check should fail loudly, not serve `null`.

2026-12-22 · A package is released only whole: each of its three wheel kinds for each of the five platforms, or nothing. The release run checks the built files by name and stops before the approval if any is missing, and the bundle is held to the same for the packages it installs. A platform is added or dropped in the workflow's matrix and in `tools/release.py` together.
  Why: GitHub dropped the macOS arm64 wheel job of the first release run for want of a runner, and the run still asked for approval. PyPI would have taken the version without that platform, and no registry takes a version back.

2026-12-21 · Releases publish from CI. A merge to `main` publishes, by trusted publishing, each package or bundle whose changelog has a dated section for its version and each publishable crate, when that version is not tagged yet. One approval of the `release` environment gates it, and CI tags each release and writes its GitHub release. This replaces publishing crates by hand, except a crate's first version, which crates.io takes only that way.
  Why: a release by hand took a token, a publish, a tag and a GitHub release for each crate, and no registry takes a version back, so the approval guards against a stray version bump.

2026-12-21 · A core crate goes to crates.io once its package has an API, versioned apart from its Python package, and the `aloy` crate in `crates/aloy/` re-exports each published core as `aloy::<area>`, one feature per area. A core without an API is `publish = false`. A core's version no longer has to match its binding's.
  Why: a core's Rust API and its package's Python API change at different times, so one number cannot follow semantic versioning for both, and a crate of real code holds the `aloy` name without squatting.

2026-12-19 · A type that is a mapping keeps a dict's calls, with no `_many` forms; `update` and the constructor are its bulk load. Its own queries still get bulk forms.
  Why: an agent holding a mapping reaches for the dict interface it knows, and the bulk forms pay where a call is asked in a long loop, which the type's own queries are.

2026-12-17 · A change to a package's `API.txt` needs a changelog entry, unless it changes only classes the changelog lists under Unreleased, Added.
  Why: users meet an unreleased class first in its release, so its Added line covers every change to it until then, and an entry for one would tell them of a change to something they never had.

2026-12-17 · A constructor given an instance of its own type copies it, settings included, unless settings are passed with it. A bulk load takes an instance as a source of entries too.
  Why: the constructor then copies as `copy.copy` does, so a generic copy cannot silently drop a setting such as `reverse`.

2026-12-17 · A generic type has a type parameter for each kind of value it hands back, as in `PriorityQueue[T, P]`, and none has a default.
  Why: a checker then needs no narrowing, and a default would bring back the wide type that made narrowing necessary.

2026-12-15 · CI runs every package's jobs on every pull request, not only those a change touches.
  Why: most packages are still empty, so a full run is cheap, and a path filter leaves required checks waiting unless every job works out what changed.

2026-12-15 · The repository's `docs/` is the design's only source, and the claude.ai design doc is retired. A design change is agreed with the maintainer, then written into `docs/` in the same branch as the code it affects.
  Why: two copies drift, and agents read the repository directly.

2026-12-13 · A rival blocks admission only if it is dominant, maintained and installs on the Python versions aloy supports, free-threaded builds included. A small or little-used library is named and benchmarked.
  Why: an abandoned or obscure package does not solve the problem for someone on a current Python.

2026-12-13 · A method that someone holding a public aloy type would reasonably expect is accepted even where it exists elsewhere, as long as the work is small.
  Why: converting to another library's type should never be the required route to something easy.

2026-12-13 · `aloy-optimize` is deferred. This replaces the two entries on `minimize` and on batch objectives.
  Why: SciPy's differential evolution is dominant and thorough, and an optimiser's time is spent in the caller's objective, so Rust adds little.

2026-12-13 · `aloy-concurrency` centres on channels with `select`, for threads and asyncio, and keeps `AtomicInt`, `AtomicRef`, `RWLock`, `ConcurrentMap` and `synchronized`. This replaces the entry of 2026-12-12.
  Why: nothing maintained offers channels with `select` for threads, and ft_utils and cereggii are too small to block the rest.

2026-12-13 · `aloy-graphs` makes `GridGraph` its centrepiece and keeps the structure calls: paths and structure are in, analytics are out. Implicit search is plain Python unless Rust doubles its speed. This replaces the entry on narrowing to search.
  Why: a grid search runs wholly in Rust, an implicit search spends its time in the caller's functions, and nobody should have to convert a graph to ask whether it has a cycle.

2026-12-13 · `aloy-polling` is a package: `Source`, `Reading`, `Poller`, `derive`, `snapshot`, `SourceGroup`, `Collector` and `ManualClock`. It is pure Python unless a scheduler benchmark says otherwise.
  Why: polling a robot, a sensor or a service is hand-rolled again and again, and no library makes the age and status part of the value.

2026-12-13 · A polling reading's status describes its value: fresh, stale or empty. A failed fetch is reported as `reading.error` beside the last good value.
  Why: a failure and an old value are different facts, and callers need both.

2026-12-13 · Geometry has `Rotation` and no public quaternion type, with `RotationArray` and `Vec2Array` for batches.
  Why: a rotation is always unit length and treats q and -q as equal, which a general quaternion cannot promise.

2026-12-13 · A transform named `a_to_b` is the step from parent frame A to child frame B. Points and directions move with `to_parent` and `to_child`.
  Why: chains then read left to right, and no call leaves its direction to be guessed.

2026-12-13 · The interval structure is `IntervalTree`, and it allows overlapping entries. This replaces the name `IntervalMap`.
  Why: "map" suggests one value per point, and "interval tree" is the name people search for.

2026-12-13 · Each structure is designed from worked examples, and its section names its rivals with the date they were checked.
  Why: writing real programs first is what exposed the missing calls.

2026-12-13 · Bulk forms end in `_many`, and there is one verb per meaning: `add` for collections, `push` for ordered streams, `send` for channels, `merge` for combining.
  Why: an agent that has seen one name can guess the rest.

2026-12-13 · Every value and container pickles, copies, compares and prints a `repr` that rebuilds it. Objects that own threads, locks or connections are exempt. This replaces the entry of 2026-12-12.
  Why: a poller, a channel or a lock cannot be copied or pickled meaningfully.

2026-12-13 · Read-only views of lists, sets and dicts are left out, and so is a deque.
  Why: the standard library covers both, Rust would add nothing, and a live view is unsafe to read while another thread changes its owner.

2026-12-12 · Every public type pickles, copies, compares and prints a `repr` that rebuilds it.
  Why: a compiled class gets none of this for free, and without pickling a type cannot cross a process boundary.

2026-12-12 · `aloy-optimize` has one entry point, `minimize(objective, bounds)`, with differential evolution as the default. Decay schedules are options on it, not public classes.
  Why: differential evolution is robust with three parameters, and one call is easier to use correctly than several optimiser classes.

2026-12-12 · `aloy-concurrency` holds primitives only: atomics, `RWLock`, `ConcurrentMap`, channels with `select`. The pub/sub hub and fixed-rate clock are deferred.
  Why: ft_utils and cereggii already offer atomics and concurrent dictionaries, so the package must add what they lack and stay sharp.

2026-12-12 · `aloy-graphs` adds strongly connected components, cycle finding, `GridGraph` and conversion to and from NetworkX.
  Why: a directed graph without them has an obvious hole, and a grid search runs wholly in Rust.

2026-12-12 · `aloy-structures` adds `IntervalMap` and `Trie` and drops `BiMap`.
  Why: interval and string keys stay in Rust, while a two-way map of arbitrary objects would not beat `bidict`.

2026-12-12 · Geometry conventions: Hamilton quaternions, right-handed axes, active rotations, radians, counter-clockwise outer rings, and `a * b` applies `b` first.
  Why: one documented convention, matching SciPy's composition order, is what stops silent mistakes.

2026-12-12 · In geometry the two-point type is `Segment`, rigid transforms are `Transform2` and `Transform3`, and Lie-group tools stay out. Circles, spheres, planes, triangles and rays are candidates for a later stage.
  Why: plain names cannot be misread, and a type joins only when others build on it or people routinely hand-write its queries.

2026-12-12 · `aloy-geometry` is a fifth package: immutable values and flat-buffer shapes that are measured and queried, never combined. Shapely, trimesh, SciPy and NumPy are one-line hand-offs.
  Why: Python lacks these types, and combining shapes robustly is Shapely's strength, not something to rebuild.

2026-12-10 · The data-structures package is `aloy-structures`, imported as `aloy.structures`. No area shares its name with a standard-library module.
  Why: `from aloy import collections` would hide the standard library's `collections` in that file.

2026-12-10 · Types are checked with mypy and stubtest alone.
  Why: stubtest is the only tool that compares stubs with a compiled module, and one type checker is enough.

2026-12-10 · PyO3 0.30 with the `abi3-py312` and `abi3t-py315` features, giving three wheel kinds a platform.
  Why: `abi3` cannot load on free-threaded Python, and `abi3t` starts at 3.15.

2026-12-10 · A reviewer sub-agent runs on every branch with a plan. Without one, the agent asks the developer and recommends.
  Why: review is worth its cost on planned work, not on a typo fix.

2026-12-10 · Bugs and proposals are GitHub issues. The repository holds no issue records, iterations or estimates.
  Why: an open-source project's contributors already use GitHub issues.

2026-12-10 · One changelog a package, holding only what its users need to know.
  Why: packages are versioned and installed separately.

2026-12-10 · Control is deferred past the first releases. Motion planning and anything specific to robotics stay out.
  Why: both are too domain-specific for a general-purpose toolkit.

2026-12-10 · Optimiser objectives receive a whole batch of candidates, with NumPy as an optional extra.
  Why: a Python objective called once per candidate hides most of the Rust gain.

2026-12-10 · `aloy-graphs` must clearly beat NetworkX on speed and offer what rustworkx does not, or it narrows to search only.
  Why: both already serve Python well.

2026-12-10 · An item is written in Rust only when a benchmark shows it at least 2x faster than the best pure-Python alternative.
  Why: Rust loses on containers of arbitrary Python objects, where every hash and comparison calls back into the interpreter.

2026-12-10 · Each package has its own version, starting at 0.1.0. The `aloy` bundle has a version of its own, starting at 0.3.0.
  Why: no package depends on another, and PyPI will not take the old 0.1.0 and 0.2.0 file names again.

2026-12-10 · Python 3.12 and later, with free-threaded builds a first-class target.
  Why: 3.12 brings the generic class syntax, and free-threading is where compiled concurrency pays.

2026-12-10 · Distributions are `aloy-<area>`, imported as `aloy.<area>` through an implicit namespace package.
  Why: users install only the parts they need, under one name.

2026-12-10 · Licensed MIT OR Apache-2.0.
  Why: it is the Rust ecosystem's norm and allows use in closed-source code.

2026-12-10 · A new repository, written fresh. The old aloy is a reference only, and no code is ported.
  Why: the old design put every dependency on every user.
