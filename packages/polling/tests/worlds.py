"""What the tests of the public names share: programs to run them in."""

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import Future
from contextlib import asynccontextmanager
from typing import Any

import pytest

from aloy.polling import ManualClock, Poller, Source

# Long enough for any machine. A test that passes never waits for it.
LIMIT = 60.0
HOUR = 3600.0


def wait_until(ready: Callable[[], bool]) -> None:
    end = time.monotonic() + LIMIT
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.001)


def time_of(clock: ManualClock) -> float:
    """What the clock says, which only a poller needs to ask."""
    return clock._hand.now() / 1e9


class Upstream:
    """A blocking fetch that notes when it is called, by the manual clock."""

    def __init__(self, clock: ManualClock, takes: float = 0.0) -> None:
        self.clock, self.takes = clock, takes
        self.calls: list[float] = []
        self.fails: BaseException | None = None

    def begin(self) -> int:
        self.calls.append(time_of(self.clock))
        return len(self.calls)

    def end(self, count: int) -> int:
        if self.fails is not None:
            raise self.fails
        return count

    def __call__(self) -> Any:
        count = self.begin()
        self.clock.sleep(self.takes)
        return self.end(count)


class AsyncUpstream(Upstream):
    """The same as an async fetch."""

    async def __call__(self) -> int:
        count = self.begin()
        await self.clock.sleep_async(self.takes)
        return self.end(count)


class World:
    """A program, on threads or on asyncio, and the fetches that it polls."""

    # What the program has logged, in a test that ``four_ways`` runs.
    log: pytest.LogCaptureFixture

    def __init__(self, program: str, fetches: str) -> None:
        self.on_loop, self.is_async = program == "asyncio", fetches == "async def"
        self.clock = ManualClock()

    def run(self, test: Coroutine[Any, Any, None]) -> None:
        if self.on_loop:
            return asyncio.run(test)
        # With no event loop. It ends at once, since it awaits only itself.
        with pytest.raises(StopIteration):
            test.send(None)

    async def advance(self, seconds: float, clock: ManualClock | None = None) -> None:
        clock = clock or self.clock
        if self.on_loop:
            await clock.advance_async(seconds)
        else:
            clock.advance(seconds)

    @asynccontextmanager
    async def polling(
        self, *sources: Source[Any], clock: ManualClock | None = None
    ) -> AsyncIterator[Poller]:
        async with self.running(Poller(*sources, clock=clock or self.clock)) as poller:
            yield poller

    @asynccontextmanager
    async def running(self, poller: Poller) -> AsyncIterator[Poller]:
        if self.on_loop:
            async with poller as entered:
                yield entered
        else:
            with poller as entered:
                yield entered

    async def call(self, owner: Any, name: str, *args: Any, **settings: Any) -> Any:
        """Call a method that waits, or its async twin."""
        if self.on_loop:
            return await getattr(owner, f"{name}_async")(*args, **settings)
        return getattr(owner, name)(*args, **settings)

    def begin(self, owner: Any, name: str, *args: Any, **settings: Any) -> Any:
        """Do so in a task or a thread. ``result`` gives what comes of it."""
        made = self.call(owner, name, *args, **settings)
        if self.on_loop:
            return asyncio.get_running_loop().create_task(made)
        future: Future[Any] = Future()

        def run() -> None:
            try:
                made.send(None)
            except StopIteration as done:
                future.set_result(done.value)
            except BaseException as error:
                future.set_exception(error)

        threading.Thread(target=run, daemon=True).start()
        return future

    async def result(self, begun: Any) -> Any:
        if self.on_loop:
            return await asyncio.wait_for(begun, LIMIT)
        return begun.result(LIMIT)

    async def until(self, ready: Callable[[], bool]) -> None:
        """Wait in real time until something is so."""
        end = time.monotonic() + LIMIT
        while not ready():
            assert time.monotonic() < end
            if self.on_loop:
                await asyncio.sleep(0)
            else:
                time.sleep(0.0005)

    async def heard(self, source: Source[Any], count: int) -> None:
        """Wait until so many calls are waiting on a source."""
        await self.until(lambda: len(source._ears) == count)

    def upstream(self, takes: float = 0.0) -> Upstream:
        return (AsyncUpstream if self.is_async else Upstream)(self.clock, takes)

    def fetch(self, body: Callable[[], Any]) -> Callable[[], Any]:
        async def fetch() -> Any:
            return body()

        return fetch if self.is_async else body


def four_ways(test: Callable[[World], Coroutine[Any, Any, None]]) -> Any:
    """Run a test on threads and on asyncio, with each kind of fetch."""

    @pytest.mark.parametrize("fetches", ["def", "async def"])
    @pytest.mark.parametrize("program", ["threads", "asyncio"])
    def run(program: str, fetches: str, caplog: pytest.LogCaptureFixture) -> None:
        world = World(program, fetches)
        world.log = caplog
        world.run(test(world))

    return run
