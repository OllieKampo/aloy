"""What the tests of the asyncio calls share: event loops, and tasks."""

import _thread
import asyncio
import contextlib
import gc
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


def interrupt(work: Callable[[], object]) -> int:
    """Interrupt work that never ends by itself 0.1 ms after it begins, 200 times.

    It returns how often it did. Windows has no such timer, and a Mac's can be
    2 ms late.
    """

    def handler(*_: object) -> None:
        raise Interrupted

    before = signal.signal(signal.SIGALRM, handler)
    # Python only reports an error that is raised in a finaliser. A signal that
    # comes in one all the same comes again after a second.
    gc.collect()
    gc.disable()
    try:
        for _ in range(200):
            with contextlib.suppress(Interrupted):
                signal.setitimer(signal.ITIMER_REAL, 1e-4, 1)
                work()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        gc.enable()
        signal.signal(signal.SIGALRM, before)
    return 200
