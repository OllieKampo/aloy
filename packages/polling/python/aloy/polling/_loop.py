"""Runs a schedule on asyncio's event loop. Private to the package."""

import asyncio
import socket
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from time import perf_counter

from aloy.polling._core import Schedule


@asynccontextmanager
async def polls(
    schedule: Schedule, on_poll: Callable[[int, float], object]
) -> AsyncIterator[None]:
    """Call ``on_poll(source, due)`` on the running loop when a poll falls due.

    This lasts for the ``async with`` block, and the schedule stops for good
    when the block ends. ``on_poll`` starts the fetch, and must not raise. Call
    ``schedule.finish`` as soon as the fetch ends, from its own coroutine: a
    callback would run on the loop's next pass, and beside a busy thread each
    pass waits for the interpreter again.
    """
    loop = asyncio.get_running_loop()

    def take() -> None:
        for source, due in schedule.take_due(perf_counter()):
            on_poll(source, due)

    async def read(wakes: socket.socket) -> None:
        while True:
            await loop.sock_recv(wakes, 64)
            take()

    with socket.socket(fileno=schedule.watch()) as wakes:
        wakes.setblocking(False)
        reader = None
        try:
            loop.add_reader(wakes, take)
        except NotImplementedError:
            # Windows' default loop reads a socket only by itself.
            reader = loop.create_task(read(wakes))
        try:
            yield
        finally:
            schedule.stop()
            if reader is None:
                loop.remove_reader(wakes)
            else:
                reader.cancel()
                await asyncio.wait([reader])
