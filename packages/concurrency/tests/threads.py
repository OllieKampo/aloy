"""What the tests of every waiting call share: threads, and Ctrl-C."""

import _thread
import contextlib
import sys
import sysconfig
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import pytest

from aloy.concurrency import ChannelClosed, _core

# Far longer than any wait here should last, so that a lost wake-up fails a
# test and does not hang it.
LONG = 30.0

WITHOUT_THE_GIL = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
# Whether the package is built for this free-threaded Python alone, whose
# version is then in the file's name. No other build sees how this Python counts
# references.
SEES_REFERENCES = f"3{sys.version_info.minor}t" in Path(_core.__file__).name


def start(*targets: Callable[[], object]) -> list[threading.Thread]:
    threads = [threading.Thread(target=target, daemon=True) for target in targets]
    for thread in threads:
        thread.start()
    return threads


def finish(threads: list[threading.Thread]) -> None:
    for thread in threads:
        thread.join(LONG)
        assert not thread.is_alive()


def rounds(most: int) -> Iterator[int]:
    """Count to a number, or for a second, since some machines switch slowly."""
    end = time.perf_counter() + 1
    for number in range(most):
        yield number
        if time.perf_counter() > end:
            return


def still_waits(thread: threading.Thread) -> bool:
    """Say whether a call blocks. It can never fail a call that does."""
    thread.join(0.05)
    return thread.is_alive()


@contextlib.contextmanager
def interrupted(
    rescue: Callable[[], object], *others: Callable[[], object]
) -> Iterator[None]:
    """Expect Ctrl-C to end the block, while a thread for each of others repeats it.

    A call that Ctrl-C does not end is ended by rescue, and fails the test.
    """
    began, done = threading.Event(), threading.Event()
    rescued = []

    def interrupt() -> None:
        began.wait()
        time.sleep(0.05)
        _thread.interrupt_main()
        if not done.wait(10):
            rescued.append(rescue())

    def repeat(other: Callable[[], object]) -> None:
        while not done.is_set():
            with contextlib.suppress(TimeoutError, ChannelClosed):
                other()

    threads = start(interrupt, *[partial(repeat, other) for other in others])
    try:
        with pytest.raises(KeyboardInterrupt):
            # Not before, since busy threads can keep this one from getting here.
            began.set()
            yield
        assert not rescued
    finally:
        done.set()
    finish(threads)
