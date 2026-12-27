"""The stream of a source's readings, for programs on asyncio and on threads."""

import asyncio
import contextlib
import copy
import gc
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from aloy.polling import ManualClock, Poller, Reading, Source

from .worlds import HOUR, LIMIT, World, four_ways, wait_until


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


Seen = tuple[Any, Any, str]


def brief(reading: Reading[Any]) -> Seen:
    """What a reading says, with its age only if it has a value."""
    if reading.status == "empty":
        return (type(reading.error), None, "empty")
    error = reading.error
    value = reading.value if error is None else (reading.value, type(error))
    return (value, round(reading.age, 6), reading.status)


class Listener:
    """A task that streams a source, on the test's loop or on a thread's own."""

    def __init__(self, world: World, source: Source[Any], **settings: Any) -> None:
        self.world, self.source = world, source
        self.seen: list[Seen] = []
        self.ended = False
        self.settings = settings
        self.task: asyncio.Task[None] | None = None
        if world.on_loop:
            self.task = asyncio.get_running_loop().create_task(self.stream())
        else:
            run = self.stream()
            threading.Thread(target=asyncio.run, args=(run,), daemon=True).start()

    async def stream(self) -> None:
        async for reading in self.source.updates(**self.settings):
            self.seen.append(brief(reading))
        self.ended = True

    async def has(self, *readings: Seen) -> None:
        """Check that it has been given these since it was last asked."""
        await self.world.until(lambda: len(self.seen) >= len(readings))
        await self.world.until(lambda: self.ended or len(self.source._ears) > 0)
        assert self.seen == list(readings)
        self.seen.clear()


@four_ways
async def test_updates_gives_each_reading_as_it_comes(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(4.0)
        listener = Listener(world, source)
        # First the one that is stored.
        await listener.has((1, 4.0, "fresh"))
        await world.advance(6.0)
        await listener.has((2, 0.0, "fresh"))
        source.push(-1)
        await listener.has((-1, 0.0, "fresh"))
        upstream.fails = ConnectionError("no route")
        await world.advance(10.0)
        await listener.has(((-1, ConnectionError), 10.0, "fresh"))
        # A poll, and the end of two intervals, are both due at this moment.
        await world.advance(10.0)
        await listener.has(((-1, ConnectionError), 20.0, "stale"))
        # It is news again each time that a fetch fails, and not in between.
        await world.advance(9.9)
        await listener.has()
        await world.advance(0.1)
        await listener.has(((-1, ConnectionError), 30.0, "stale"))
        assert not listener.ended
    await world.until(lambda: listener.ended)
    await listener.has()
    assert not source._ears


@four_ways
async def test_updates_tells_of_a_value_that_turns_stale(world: World) -> None:
    source: Source[int] = Source(fresh_for=2.5)
    async with world.polling(source):
        listener = Listener(world, source)
        await world.heard(source, 1)
        await world.advance(1.0)
        await listener.has()  # nothing is stored
        source.push(1)
        await listener.has((1, 0.0, "fresh"))
        await world.advance(2.4)
        await listener.has()
        await world.advance(100.0)
        await listener.has((1, 2.5, "stale"))
        source.push(2)
        await listener.has((2, 0.0, "fresh"))
        # A newer value puts it off.
        await world.advance(2.0)
        source.push(3)
        await listener.has((3, 0.0, "fresh"))
        await world.advance(2.0)
        await listener.has()
        await world.advance(1.0)
        await listener.has((3, 2.5, "stale"))


@four_ways
async def test_updates_gives_only_what_changed_if_asked(world: World) -> None:
    source: Source[Any] = Source(fresh_for=5.0)
    async with world.polling(source):
        source.push(1)
        listener = Listener(world, source, changed=True)
        await listener.has((1, 0.0, "fresh"))
        await world.advance(1.0)
        source.push(1)
        await world.advance(4.0)
        source.push(1.0)
        await world.advance(4.0)
        await listener.has()
        source.push(2)
        await listener.has((2, 0.0, "fresh"))
        await world.advance(5.0)
        await listener.has((2, 5.0, "stale"))
        source.push(2)
        await listener.has((2, 0.0, "fresh"))


@four_ways
async def test_a_failure_is_a_change_once(world: World) -> None:
    upstream = world.upstream()
    upstream.fails = ConnectionError("no route")
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(5.0)
        listener = Listener(world, source, changed=True)
        # It has nothing but its error, which is what a watcher asks about.
        await listener.has((ConnectionError, None, "empty"))
        await world.advance(10.0)
        await listener.has()
        upstream.fails = TimeoutError("no reply")
        await world.advance(10.0)
        await listener.has((TimeoutError, None, "empty"))
        upstream.fails = None
        await world.advance(10.0)
        await listener.has((4, 0.0, "fresh"))


class Incomparable:
    """As an array of numbers is, whose ``==`` gives an array."""

    def __eq__(self, other: object) -> Any:
        return self

    def __hash__(self) -> int:
        return 0

    def __bool__(self) -> bool:
        raise ValueError("the truth of this is ambiguous")


def test_a_value_that_does_not_compare_counts_as_changed(clock: ManualClock) -> None:
    source: Source[Any] = Source()
    same = Incomparable()

    async def main() -> int:
        count = 0
        async with Poller(source, clock=clock):
            stream = source.updates(changed=True)
            for value in (same, same, Incomparable()):
                source.push(value)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(anext(stream), 0.05)
                    count += 1
        return count

    assert asyncio.run(main()) == 2


def test_a_slow_consumer_skips_to_the_newest(clock: ManualClock) -> None:
    source: Source[int] = Source()

    async def main() -> list[int]:
        seen = []
        async with Poller(source, clock=clock):
            stream = source.updates()
            for value in range(1000):
                source.push(value)
                if value % 100 == 99:
                    seen.append((await anext(stream)).value)
        # The last is given though the poller has stopped, and then the end.
        source.push(1000)
        return seen + [reading.value async for reading in stream]

    assert asyncio.run(main()) == [*range(99, 1000, 100), 1000]


def test_a_stream_ends_at_once_if_nothing_polls_its_source() -> None:
    source = Source(lambda: 1, interval=1.0)

    async def main() -> list[int]:
        return [reading.value async for reading in source.updates()]

    assert asyncio.run(main()) == []
    source.push(5)
    assert asyncio.run(main()) == [5]


def test_a_stream_of_pushed_values_needs_no_poller() -> None:
    source: Source[int] = Source(fresh_for=0.05)

    async def main() -> list[Seen]:
        stream = source.updates()
        waits = asyncio.ensure_future(anext(stream))
        await asyncio.sleep(0.01)
        source.push(1)
        assert (await waits).value == 1
        # In real time.
        assert (await anext(stream)).status == "stale"
        # A poller, with a clock of its own, takes the source over meanwhile.
        source.push(2)
        assert (await anext(stream)).value == 2
        waits = asyncio.ensure_future(anext(stream))
        while not source._ears:
            await asyncio.sleep(0)
        clock, seen = ManualClock(), []
        async with Poller(source, clock=clock):
            source.push(3)
            seen.append(brief(await waits))
            waits = asyncio.ensure_future(anext(stream))
            await clock.advance_async(1.0)
            seen.append(brief(await waits))
        seen += [brief(reading) async for reading in stream]
        return seen

    assert asyncio.run(main()) == [(3, 0.0, "fresh"), (3, 0.05, "stale")]


def test_a_stream_goes_by_the_clock_of_the_poller_that_starts() -> None:
    source: Source[int] = Source(fresh_for=HOUR)
    clock = ManualClock()

    async def main() -> None:
        stream = source.updates()
        source.push(1)
        assert (await anext(stream)).value == 1
        waits = asyncio.ensure_future(anext(stream))
        while not source._ears:
            await asyncio.sleep(0)
        async with Poller(source, clock=clock):
            await clock.advance_async(HOUR)
            assert (await waits).status == "stale"

    asyncio.run(asyncio.wait_for(main(), LIMIT))


def test_a_stream_opened_in_the_block_ends_with_it(clock: ManualClock) -> None:
    source: Source[int] = Source()

    async def main() -> list[int]:
        async with Poller(source, clock=clock):
            source.push(1)
            stream = source.updates()
        # It is asked for the first time now.
        return [reading.value async for reading in stream]

    assert asyncio.run(asyncio.wait_for(main(), LIMIT)) == [1]


def test_a_stream_says_what_it_is_and_is_not_copied() -> None:
    source: Source[int] = Source(name="count")

    async def main() -> None:
        async with source.updates() as stream:
            assert repr(stream) == "<Updates of 'count', open>"
            for copied in (copy.copy, copy.deepcopy, pickle.dumps):
                with pytest.raises(TypeError, match=r"Call source\.updates\(\) for"):
                    copied(stream)
        assert repr(stream) == "<Updates of 'count', closed>"

    asyncio.run(main())


def test_closing_a_stream_ends_it_for_who_waits(clock: ManualClock) -> None:
    source: Source[int] = Source()

    async def main() -> None:
        async with Poller(source, clock=clock):
            async with source.updates() as stream:
                assert stream.__aiter__() is stream
                task = asyncio.ensure_future(anext(stream, "ended"))
                await clock.advance_async(0)
                assert not task.done()
            assert await task == "ended"
            source.push(1)
            assert await anext(stream, "ended") == "ended"
            await stream.aclose()
        assert not source._ears

    asyncio.run(main())


def test_a_stream_that_is_dropped_leaves_nothing_behind(clock: ManualClock) -> None:
    source: Source[int] = Source()

    async def watch() -> None:
        async for _ in source.updates():
            pass

    async def main() -> None:
        async with Poller(source, clock=clock):
            source.push(1)
            async for _ in source.updates():
                break
            assert not source._ears
            task = asyncio.create_task(watch())
            await clock.advance_async(0)
            assert len(source._ears) == 1
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            assert not source._ears
        gc.collect()

    asyncio.run(main())


def test_a_wait_that_is_cancelled_loses_no_reading(clock: ManualClock) -> None:
    source: Source[int] = Source()

    async def main() -> None:
        async with Poller(source, clock=clock):
            stream = source.updates()
            for value in range(50):
                waits = asyncio.ensure_future(anext(stream))
                for _ in range(value % 5):
                    await asyncio.sleep(0)
                source.push(value)
                waits.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    assert (await waits).value == value
                    continue
                assert (await anext(stream)).value == value

    asyncio.run(main())


def test_two_tasks_cannot_share_a_stream(clock: ManualClock) -> None:
    source: Source[int] = Source(name="count")

    async def main() -> None:
        async with Poller(source, clock=clock):
            stream = source.updates()
            first = asyncio.ensure_future(anext(stream))
            await asyncio.sleep(0)
            with pytest.raises(RuntimeError, match=r"Give each task its own, from"):
                await anext(stream)
            source.push(1)
            assert (await first).value == 1

    asyncio.run(main())


def test_a_fetch_cannot_stream_its_own_source(clock: ManualClock) -> None:
    async def fetch() -> int:
        async for reading in source.updates():
            return reading.value
        return 0

    source: Source[int] = Source(fetch, interval=1.0)

    async def main() -> None:
        async with Poller(source, clock=clock):
            await clock.advance_async(0)

    asyncio.run(main())
    error = source.latest().error
    assert isinstance(error, RuntimeError)
    assert "called updates on its own source" in str(error)


@four_ways
async def test_a_fetch_can_stream_another_source(world: World) -> None:
    numbers = Source(world.upstream(), interval=3.0)

    async def total() -> int:
        found = 0
        async for reading in numbers.updates():
            found += reading.value
            if reading.value == 3:
                break
        return found

    added = Source(total, interval=100.0)
    async with world.polling(numbers, added):
        await world.advance(5.9)
        assert added.latest().status == "empty"
        await world.advance(0.1)
        assert (added.latest().value, added.latest().age) == (6, 0.0)


def test_a_stream_with_no_end_of_news_lets_others_run() -> None:
    source: Source[int] = Source()

    async def main() -> int:
        done = asyncio.Event()
        asyncio.get_running_loop().call_later(0.02, done.set)
        source.push(0)
        async for reading in source.updates():
            if done.is_set():
                return reading.value
            source.push(reading.value + 1)
        raise AssertionError

    assert asyncio.run(asyncio.wait_for(main(), LIMIT)) > 0


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_streams_see_the_last_of_what_many_threads_push(program: str) -> None:
    source: Source[tuple[int, int]] = Source()

    async def watch() -> dict[int, int]:
        seen = {name: -1 for name in range(3)}
        async for reading in source.updates():
            name, number = reading.value
            assert number > seen[name]
            seen[name] = number
        return seen

    def push(name: int) -> None:
        for number in range(500):
            source.push((name, number))

    async def main() -> None:
        async with Poller(source):
            tasks = [asyncio.create_task(watch()) for _ in range(5)]
            await asyncio.sleep(0)
            await asyncio.gather(*(asyncio.to_thread(push, name) for name in range(3)))
        last = source.latest().value
        for task in tasks:
            assert (await task)[last[0]] == last[1]

    if program == "asyncio":
        asyncio.run(asyncio.wait_for(main(), LIMIT))
        return
    with ThreadPoolExecutor(6) as pool:
        with Poller(source):
            watchers = [pool.submit(asyncio.run, watch()) for _ in range(3)]
            # One that starts once the poller has stopped waits for more.
            wait_until(lambda: len(source._ears) == 3)
            for pusher in [pool.submit(push, name) for name in range(3)]:
                pusher.result(LIMIT)
        last = source.latest().value
        for watcher in watchers:
            assert watcher.result(LIMIT)[last[0]] == last[1]
