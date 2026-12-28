"""What the tests of the asyncio calls share: event loops, and tasks."""

import _thread
import asyncio
import signal
import sys
import threading
import time
from collections.abc import Callable, Coroutine
from typing import Any

import pytest

try:
    import uvloop
except ImportError:  # It has no wheels for Windows.
    uvloop = None

from .threads import LONG

type Main = Coroutine[Any, Any, object]


def on_asyncio(main: Main) -> None:
    asyncio.run(asyncio.wait_for(main, LONG))


def on_uvloop(main: Main) -> None:
    uvloop.run(asyncio.wait_for(main, LONG))


# Marks a test that takes `run`, so that it runs on each kind of event loop.
on_each_loop = pytest.mark.parametrize(
    "run",
    [
        on_asyncio,
        pytest.param(
            on_uvloop,
            marks=pytest.mark.skipif(uvloop is None, reason="uvloop is missing"),
        ),
    ],
)


async def asleep(*mains: Main) -> list[asyncio.Task[Any]]:
    """Start tasks, and let each run until it waits."""
    tasks = [asyncio.create_task(main) for main in mains]
    await turns()
    assert not any(task.done() for task in tasks)
    return tasks


async def turns(count: int = 3) -> None:
    """Give every other task a few turns, more than it takes one to wake."""
    for _ in range(count):
        await asyncio.sleep(0)


async def woken(condition: Callable[[], bool]) -> None:
    """Wait for what another thread's wake-up leads to."""
    until = time.monotonic() + LONG
    while not condition():
        assert time.monotonic() < until
        await asyncio.sleep(0.001)


def in_a_loop_of_its_own(main: Callable[[], Main]) -> threading.Thread:
    thread = threading.Thread(target=lambda: on_asyncio(main()), daemon=True)
    thread.start()
    return thread


class Interrupted(Exception):
    """What a signal's handler raises, as it does for Ctrl-C."""


def send_ctrl_c() -> None:
    """Send the main thread the signal of Ctrl-C, also if an event loop sleeps there."""
    if sys.platform == "win32":
        _thread.interrupt_main()
    else:
        ident = threading.main_thread().ident
        assert ident is not None
        signal.pthread_kill(ident, signal.SIGINT)


def interrupting(work: Callable[[], object]) -> int:
    """Repeat work until it ends by itself, and interrupt it 0.1 ms after it begins.

    It returns how often it did. Windows has no such timer.
    """
    working = True

    def interrupt(*_: object) -> None:
        # A Mac can deliver the signal after the timer is off.
        if working:
            raise Interrupted

    interruptions = 0
    before = signal.signal(signal.SIGALRM, interrupt)
    try:
        while True:
            try:
                signal.setitimer(signal.ITIMER_REAL, 1e-4)
                work()
                signal.setitimer(signal.ITIMER_REAL, 0)
                working = False
                return interruptions
            except Interrupted:
                interruptions += 1
    finally:
        signal.signal(signal.SIGALRM, before)


def until_interrupted_often(race: Callable[[], int]) -> None:
    """Repeat a race until it has been interrupted 20 times. It returns how often it was.

    A Mac's timer can be 2 ms late, and a race without the GIL is over in 10.
    """
    until = time.monotonic() + LONG
    interruptions = 0
    while interruptions < 20:
        assert time.monotonic() < until
        interruptions += race()
