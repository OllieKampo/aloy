# First-use tasks: aloy-concurrency

Problems for the `first-use-tester` agent, which solves them with only the
installed package to read. A task states a problem and never names the type
that solves it, so finding the right tool is part of the test.

For each task, write the solution as `solution.py` in an empty folder, save
the task's check beside it as `check.py`, and run `python check.py` there.
It prints `pass`, or stops at the first assertion that fails. Every task
uses aloy-concurrency, and neither `queue` nor a lock of its own; the check
looks for that.

## 1. Readings into a database

Write `Recorder(insert, batch, limit)`, a context manager. Any number of
threads call `recorder.record(reading)`, and one background thread stores the
readings by calling `insert(readings)`, which can be slow. `readings` is a
list of at most `batch` of them, in the order they were recorded.

A reading is stored as soon as `insert` is free: nothing waits for a batch to
fill up. While `insert` is busy, at most `limit` readings are kept waiting,
and `record` waits for room beyond that.

Leaving the `with` block stores every reading that has been recorded, and
returns once `insert` has finished. After that, `record` raises an error.

```python
import threading
from pathlib import Path

from solution import Recorder

source = Path("solution.py").read_text()
assert "aloy.concurrency" in source
assert "import queue" not in source and "Lock(" not in source
assert "Condition(" not in source

stored, busy, free = [], threading.Event(), threading.Event()


def insert(readings):
    stored.append(list(readings))
    busy.set()
    assert free.wait(20)


with Recorder(insert, batch=3, limit=5) as recorder:
    recorder.record(0)
    assert busy.wait(20)  # the first is stored alone, and at once
    for reading in range(1, 6):
        recorder.record(reading)  # these five fit
    late = threading.Thread(target=recorder.record, args=(6,))
    late.start()
    late.join(0.2)
    assert late.is_alive()  # and one more waits for room
    free.set()
    late.join(20)
    assert not late.is_alive()

assert stored[0] == [0]
assert [reading for batch in stored for reading in batch] == list(range(7))
assert max(map(len, stored)) == 3
try:
    recorder.record(7)
except Exception:
    pass
else:
    raise AssertionError("record worked after the block had ended")

counts = []
with Recorder(lambda readings: counts.append(len(readings)), 50, 100) as recorder:
    threads = [
        threading.Thread(target=lambda: [recorder.record(n) for n in range(1000)])
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
assert sum(counts) == 4000 and max(counts) <= 50
print("pass")
```

## 2. One clerk, several duties

Write `Clerk(ship, restock, report, every)`, a context manager with one
background thread, which makes every call to these three functions. Any number
of threads call `clerk.order(item)` and `clerk.give_back(item)`, and neither
waits for the clerk.

The clerk calls `ship(item)` for each order and `restock(item)` for each item
given back, both in the order they came, and `report()` every `every` seconds,
at a steady rate, whether or not there is anything else to do. However many
orders are waiting, an item given back waits for no more than a few of them.

Leaving the `with` block stops the clerk. It finishes the call it is in and
makes no more, though orders may be left, and does not wait for the next
report.

```python
import threading
import time
from pathlib import Path

from solution import Clerk

source = Path("solution.py").read_text()
assert "aloy.concurrency" in source
for own in ("import queue", "Lock(", "Condition(", "Event(", "sleep(", "Timer("):
    assert own not in source, own

calls, threads, started = [], set(), threading.Event()
gate = threading.Event()


def note(what):
    def call(*item):
        threads.add(threading.get_ident())
        calls.append((what, *item))
        started.set()
        assert gate.wait(20)

    return call


# A quiet duty beside a busy one. The first order holds the clerk up.
with Clerk(note("ship"), note("restock"), note("report"), every=3600) as clerk:
    for item in range(1000):
        clerk.order(item)
    assert started.wait(20)
    clerk.give_back("cup")
    gate.set()
    deadline = time.monotonic() + 20
    while ("restock", "cup") not in calls:
        assert time.monotonic() < deadline
        time.sleep(0.001)
assert calls.index(("restock", "cup")) < 10
shipped = [call[1] for call in calls if call[0] == "ship"]
assert shipped == list(range(len(shipped)))
assert threads and threading.get_ident() not in threads and len(threads) == 1

# Reports come at a steady rate with nothing else to do, and leaving is prompt.
times = []
with Clerk(print, print, lambda: times.append(time.monotonic()), every=0.1):
    time.sleep(1.05)
assert 8 <= len(times) <= 10, len(times)
began = time.monotonic()
with Clerk(print, print, print, every=3600):
    pass
assert time.monotonic() - began < 5

# It stops with orders left over.
done = []
with Clerk(lambda item: (time.sleep(0.02), done.append(item)), print, print, 3600) as c:
    for item in range(1000):
        c.order(item)
    time.sleep(0.1)
assert 1 <= len(done) < 500
count = len(done)
time.sleep(0.1)
assert len(done) == count
print("pass")
```

## 3. A library that keeps to one thread

A database library blocks while it works, and only the thread that opened a
connection may use it. Write `Worker(open, work)`, an async context manager for
asyncio programs, which calls both functions on one background thread of its
own. `open()` is called once, first, and returns a connection.

`await worker.ask(item)` returns what `work(connection, item)` returns, or
raises what it raises. Any number of tasks can ask at once, also those of
another event loop on another thread, and are served in the order they asked.
The event loop never stands still while a call to `work` runs. A task that
gives up waiting, as with `asyncio.timeout`, disturbs no other.

Leaving the `async with` block lets the event loop run too, and returns once
everything that was asked for is done and the thread has ended. After that,
`ask` raises an error.

```python
import asyncio
import threading
import time
from pathlib import Path

from solution import Worker

source = Path("solution.py").read_text()
assert "aloy.concurrency" in source
for own in ("queue", "Lock(", "Event(", "Future", "to_thread", "call_soon", "executor"):
    assert own not in source, own

threads, before, finished = set(), threading.active_count(), []


def open_connection():
    threads.add(threading.get_ident())
    return {"served": []}


def work(connection, item):
    threads.add(threading.get_ident())
    connection["served"].append(item)
    if item == "bad":
        raise ValueError(item)
    if item == "slow":
        time.sleep(0.3)
        finished.append(item)
    if item == "served":
        return list(connection["served"])
    return item * 2


async def beat(times):
    while True:
        times.append(time.monotonic())
        await asyncio.sleep(0.01)


async def main():
    times = []
    beating = asyncio.create_task(beat(times))
    async with Worker(open_connection, work) as worker:
        items = list(range(200))
        assert await asyncio.gather(*map(worker.ask, items)) == [n * 2 for n in items]
        assert (await worker.ask("served"))[:200] == items

        slow, bad = asyncio.create_task(worker.ask("slow")), None
        await asyncio.sleep(0.05)
        try:
            async with asyncio.timeout(0.05):
                await worker.ask("never mind")
        except TimeoutError:
            bad = asyncio.create_task(worker.ask("bad"))
        assert await worker.ask("next") == "nextnext"
        assert await slow == "slowslow"
        try:
            await bad
        except ValueError as error:
            assert str(error) == "bad"
        else:
            raise AssertionError("the error of work was lost")

        # Another event loop, on another thread, asks the same worker.
        async def ask_from_elsewhere():
            return [await worker.ask(n) for n in range(100)]

        others = []
        other = threading.Thread(
            target=lambda: others.append(asyncio.run(ask_from_elsewhere()))
        )
        other.start()
        assert [await worker.ask(n) for n in range(100)] == [n * 2 for n in range(100)]
        while other.is_alive():
            await asyncio.sleep(0.001)
        assert others == [[n * 2 for n in range(100)]]
        last = asyncio.create_task(worker.ask("slow"))
        await asyncio.sleep(0.05)
    assert len(finished) == 2 and await last == "slowslow"
    assert threading.active_count() == before
    try:
        await asyncio.wait_for(worker.ask(1), 5)
    except TimeoutError:
        raise AssertionError("ask waited for ever after the block had ended") from None
    except Exception:
        pass
    else:
        raise AssertionError("ask worked after the block had ended")
    beating.cancel()
    # The loop kept running through 0.6 s of blocking work.
    assert max(b - a for a, b in zip(times, times[1:], strict=False)) < 0.2


asyncio.run(asyncio.wait_for(main(), 60))
assert len(threads) == 1 and threading.get_ident() not in threads
print("pass")
```

## 4. A catalogue that many search

Write `Catalogue(entries, search, insert, **settings)`, which any number of
threads use at once. `entries` is too large to copy, and only `search` and
`insert` touch it.

- `catalogue.find(word)` returns `search(entries, word, settings)`. `settings`
  is a dictionary. A search is slow, so searches run side by side, but never
  while an insert runs.
- `catalogue.add(item)` calls `insert(entries, item)` while nothing else uses
  the entries. It waits for the searches under way, but not for those that
  come after it, however many keep coming.
- `catalogue.configure(**changes)` changes some of the settings. A search gets
  all the changes of one call or none, and what it was given does not change
  while it runs. Threads that configure at once lose none of the changes.
- `catalogue.searches` is how many searches have begun, exactly.

```python
import threading
import time
from pathlib import Path

from solution import Catalogue

source = Path("solution.py").read_text()
assert "aloy.concurrency" in source
for own in ("import threading", "from threading", "queue", "asyncio"):
    assert own not in source, own


def together(*targets):
    failed = []

    def run(target):
        try:
            target()
        except Exception as error:
            failed.append(error)

    threads = [threading.Thread(target=run, args=(t,), daemon=True) for t in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
        assert not thread.is_alive(), "a thread waits for ever"
    assert not failed, failed


# Searches run side by side: each waits until four are in there.
four = threading.Barrier(4, timeout=20)
catalogue = Catalogue(["tea"], lambda entries, word, settings: four.wait(), print)
together(*[lambda: catalogue.find("tea")] * 4)
assert catalogue.searches == 4

# An insert is alone, and gets in though searches never stop coming.
inside, wrong, done = [], [], threading.Event()


def search(entries, word, settings):
    inside.append(word)
    time.sleep(0.002)
    if "insert" in inside:
        wrong.append(word)
    inside.remove(word)
    return word in entries


def insert(entries, item):
    if inside:
        wrong.append(item)
    inside.append("insert")
    time.sleep(0.002)
    entries.append(item)
    inside.remove("insert")


catalogue = Catalogue(["tea"], search, insert)


def keep_searching(name):
    def go():
        while not done.is_set():
            catalogue.find(name)

    return go


def add_some():
    try:
        for item in range(20):
            catalogue.add(item)
    finally:
        done.set()


began = time.monotonic()
together(*[keep_searching(f"word {number}") for number in range(8)], add_some)
assert not wrong, wrong
assert time.monotonic() - began < 10
assert catalogue.find("tea") and catalogue.find(19) and not catalogue.find("coffee")

# Settings change whole, and no change is lost.
seen = []


def look(entries, word, settings):
    before = dict(settings)
    time.sleep(0.0001)
    seen.append(before == settings and settings["low"] == settings["high"])


catalogue = Catalogue([], look, print, low=0, high=0)


def configure(name):
    def go():
        for number in range(200):
            catalogue.configure(**{name: number, f"{name} again": number})

    return go


def move():
    for number in range(200):
        catalogue.configure(low=number, high=number)


def look_often():
    for _ in range(300):
        catalogue.find("anything")


together(*[configure(f"setting {n}") for n in range(4)], move, *[look_often] * 3)
assert all(seen) and len(seen) == 900 and catalogue.searches == 900
last = []
catalogue = Catalogue([], lambda e, w, settings: last.append(settings), print, a=1)
together(*[lambda n=n: catalogue.configure(**{f"b{n}": n}) for n in range(50)])
catalogue.find("")
assert last == [{"a": 1, **{f"b{n}": n for n in range(50)}}]


# An error from search or insert reaches the caller, and locks nobody out.
def fail(entries, *rest):
    raise ValueError("as asked")


def find_and_add():
    for call in (catalogue.find, catalogue.add):
        try:
            call("x")
        except ValueError as error:
            reached.append(str(error))


catalogue, reached = Catalogue([], fail, fail), []
together(find_and_add)
together(find_and_add)
assert reached == ["as asked"] * 4 and catalogue.searches == 2
print("pass")
```

## 5. Pages that many ask for

Write `Pages(fetch)`. `fetch(url)` returns a page as text and takes a while.
Several threads may call it at once, for different URLs.

- `pages.read(url)` returns a page. It is fetched when somebody first asks for
  it, and once only, however many threads ask at the same time. If `fetch`
  raises, the error reaches the caller, nothing is kept, and the next call
  fetches again.
- `pages.refresh(url)` fetches the page again, replaces it and returns the new
  one. Meanwhile, `read` returns the old one at once. Two calls never fetch
  the same page at the same time.
- `pages.report()` returns JSON: an object with how often `read` has been
  called for each URL. It can be called at any time.

A fetch of one page never holds up a call for another.

```python
import json
import sys
import threading
import time
from pathlib import Path

from solution import Pages

source = Path("solution.py").read_text()
assert "aloy.concurrency" in source
assert "import queue" not in source and "Lock(" not in source
assert "Condition(" not in source
sys.setswitchinterval(1e-5)


def start(*targets):
    threads = [threading.Thread(target=target, daemon=True) for target in targets]
    for thread in threads:
        thread.start()
    return threads


def finish(threads):
    for thread in threads:
        thread.join(20)
        assert not thread.is_alive(), "hangs"


fetched, busy, clashes = [], set(), []


def fetch(url):
    if url in busy:
        clashes.append(url)
    busy.add(url)
    time.sleep(0.001)
    fetched.append(url)
    busy.discard(url)
    return f"{url} {fetched.count(url)}"


# However many ask for a page, it is fetched once, and every call is counted.
pages, got = Pages(fetch), []
urls = [f"/{number}" for number in range(50)]


def read_all():
    got.append([pages.read(url) for url in urls])


def report():
    for _ in range(200):
        assert all(isinstance(n, int) for n in json.loads(pages.report()).values())
    reported.append(True)


reported = []
finish(start(*[read_all] * 8, report))
assert sorted(fetched) == sorted(urls) and reported
assert got == [[f"{url} 1" for url in urls]] * 8
assert json.loads(pages.report()) == dict.fromkeys(urls, 8)

# Pages are fetched side by side, and never the same one twice at a time.
together = threading.Barrier(4)


def meet(url):
    together.wait(20)
    return url


others = Pages(meet)
finish(start(*[lambda url=url: others.read(url) for url in "abcd"]))
finish(start(*[lambda: pages.refresh("/1")] * 8))
assert not clashes and pages.read("/1") == "/1 9"

# While a page is fetched again, readers get the old one at once.
inside, leave = threading.Event(), threading.Event()


def slow(url):
    inside.set()
    assert leave.wait(20)
    return "new"


answers = iter([lambda url: "old", slow])
pages = Pages(lambda url: next(answers)(url))
assert pages.read("/") == "old"
threads = start(lambda: pages.refresh("/"))
assert inside.wait(20)
reader = start(lambda: got.append(pages.read("/")))
finish(reader)
assert got[-1] == "old" and json.loads(pages.report()) == {"/": 2}
leave.set()
finish(threads)
assert pages.read("/") == "new"

# An error reaches the caller, and nothing is kept.
answers = iter([ConnectionError("refused"), "page"])


def fail_once(url):
    answer = next(answers)
    if isinstance(answer, Exception):
        raise answer
    return answer


pages = Pages(fail_once)
try:
    pages.read("/")
    raise AssertionError("no error")
except ConnectionError:
    pass
assert pages.read("/") == "page" == pages.read("/")
print("pass")
```

## 6. The newest picture on a screen

Write `Screen(show, obey, beat, every)` for an asyncio program. `show` and
`obey` are `async def` functions, and `beat` is a plain one.

Any thread, and any task, can call three methods, none of which ever waits or
fails: `screen.frame(image)`, as a camera does thousands of times a second,
`screen.command(text)` and `screen.stop()`.

`await screen.run()` makes every call to the three functions, one at a time. It
awaits `show(image)` for the newest image alone. One that a newer image has
overtaken before it could be shown is neither shown nor kept in memory. It
awaits `obey(text)` for every command, in the order they came, and calls
`beat()` every `every` seconds, at a steady rate, whether or not there is
anything else to do. Images that never stop hold a command up for no more than
a few calls, and many commands hold an image up no longer.

After `stop()` it finishes the call it is in, makes no more, though commands may
be left, and returns at once. Meanwhile other tasks run. It starts no thread,
and while there is nothing to do it sleeps rather than look again and again.

```python
import asyncio
import gc
import threading
import time
import weakref
from pathlib import Path

from solution import Screen

source = Path("solution.py").read_text()
assert "aloy.concurrency" in source
for own in ("import queue", "Queue(", "deque(", "Lock(", "Condition(", "Event("):
    assert own not in source, own
for own in ("sleep(", "Future", "call_soon", "call_later", "call_at", "Thread("):
    assert own not in source, own


class Image:
    def __init__(self, number):
        self.number = number


async def only_the_newest_image():
    shown, alive = [], weakref.WeakSet()
    showing, go_on = asyncio.Event(), asyncio.Event()

    async def show(image):
        shown.append(image.number)
        showing.set()
        await go_on.wait()
        if image.number == 10_000:
            screen.stop()

    def film():
        for number in range(1, 10_001):
            image = Image(number)
            alive.add(image)
            screen.frame(image)

    screen = Screen(show, None, None, every=3600)
    screen.frame(Image(0))
    running = asyncio.create_task(screen.run())
    await showing.wait()
    camera = threading.Thread(target=film)
    camera.start()
    while camera.is_alive():  # other tasks run meanwhile
        await asyncio.sleep(0.001)
    gc.collect()
    assert len(alive) <= 2, f"{len(alive)} images are kept"
    go_on.set()
    await running
    assert shown == [0, 10_000], shown[:10]


async def nobody_is_held_up():
    calls, showing = [], []

    async def show(image):
        calls.append("image")
        assert len(calls) < 1000, "only images are shown"
        screen.frame(image)  # there always is another
        showing.append(image)
        await asyncio.sleep(0)
        showing.pop()

    async def obey(text):
        assert not showing, "two calls at a time"
        calls.append(text)
        if text == 99:
            screen.stop()

    screen = Screen(show, obey, None, every=3600)
    for text in range(200):
        screen.command(text)
    screen.frame("image")
    await screen.run()
    # It stopped with commands left over.
    assert [text for text in calls if text != "image"] == list(range(100))
    assert "image" in calls[:5] and 9 in calls[:50], calls[:50]
    screen.frame("late")
    screen.command("late")
    screen.stop()
    count = len(calls)
    await asyncio.sleep(0.05)
    assert len(calls) == count


async def steady_and_at_rest():
    # It beats steadily, first beside other work and then with none.
    times, showing = [], []

    async def show(image):
        showing.append(image)
        await asyncio.sleep(0.005)
        showing.pop()

    def beat():
        assert not showing, "two calls at a time"
        times.append(time.monotonic())

    screen = Screen(show, None, beat, every=0.1)
    running = asyncio.create_task(screen.run())
    ends = time.monotonic() + 1.05
    while time.monotonic() < ends - 0.5:
        screen.frame("image")
        await asyncio.sleep(0.01)
    await asyncio.sleep(ends - time.monotonic())
    screen.stop()
    await running
    assert 8 <= len(times) <= 10, len(times)

    # It sleeps until a thread has something for it, and wakes at once.
    loop, timers, obeyed = asyncio.get_running_loop(), [], []
    call_at = loop.call_at

    def count(when, *rest, **more):
        timers.append(when)
        return call_at(when, *rest, **more)

    async def obey(text):
        obeyed.append(text)

    screen = Screen(None, obey, None, every=3600)
    loop.call_at = count
    threads = threading.active_count()
    running = asyncio.create_task(screen.run())
    await asyncio.sleep(0.5)
    assert threading.active_count() == threads
    assert len(timers) < 5, f"it looked {len(timers)} times"
    for act in (lambda: screen.command("dim"), screen.stop):
        threading.Timer(0.1, act).start()
        await asyncio.sleep(0.3)
    assert obeyed == ["dim"] and running.done()
    await running


async def main():
    await only_the_newest_image()
    await nobody_is_held_up()
    await steady_and_at_rest()


asyncio.run(asyncio.wait_for(main(), 60))
print("pass")
```
