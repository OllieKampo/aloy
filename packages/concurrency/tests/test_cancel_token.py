"""CancelToken through the binding: setting, waiting, deadlines and threads."""

import copy
import math
import pickle
import re
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable
from typing import Any

import pytest

from aloy.concurrency import CancelToken

from .threads import LONG, finish, interrupted, start, still_waits


def test_cancelling_wakes_every_thread_and_lasts() -> None:
    token = CancelToken()
    answers = []
    threads = start(
        *[lambda: answers.append(token.wait())] * 3,
        *[lambda: answers.append(token.wait(LONG))] * 3,
    )
    assert all([still_waits(thread) for thread in threads])
    assert (token.cancelled, token.remaining) == (False, None)
    token.cancel()
    finish(threads)
    assert answers == [True] * 6
    token.cancel()
    assert (token.cancelled, token.remaining) == (True, 0.0)
    assert token.wait(0)


def test_a_wait_answers_false_once_its_timeout_has_passed() -> None:
    token = CancelToken()
    assert token.wait(0) is False
    assert token.wait(0.0) is False
    began = time.monotonic()
    assert token.wait(0.02) is False
    assert time.monotonic() - began >= 0.0199
    assert token.wait(timeout=0.001) is False
    assert not token.cancelled


def test_a_timeout_makes_the_token_a_deadline() -> None:
    began = time.monotonic()
    token = CancelToken(timeout=0.05)
    left = token.remaining
    assert left is not None
    assert 0 < left <= 0.05
    assert not token.cancelled
    assert token.wait(0.001) is False
    assert token.wait() is True
    assert time.monotonic() - began >= 0.0499
    assert (token.cancelled, token.remaining) == (True, 0.0)


def test_a_deadline_can_be_brought_forward() -> None:
    token = CancelToken(timeout=LONG)
    [waiter] = start(token.wait)
    assert still_waits(waiter)
    token.cancel()
    finish([waiter])
    assert token.remaining == 0.0


def test_a_timeout_of_zero_makes_a_token_that_is_set() -> None:
    token = CancelToken(timeout=0)
    assert (token.cancelled, token.remaining, token.wait()) == (True, 0.0, True)


@pytest.mark.parametrize("timeout", [None, LONG])
def test_ctrl_c_ends_a_wait(timeout: float | None) -> None:
    token = CancelToken()
    with interrupted(token.cancel):
        token.wait(timeout)
    assert not token.cancelled


def test_a_set_token_needs_no_wait() -> None:
    # A thread that lets go of the GIL has it back only after this interval.
    before = sys.getswitchinterval()
    running, done = threading.Event(), threading.Event()

    def busy() -> None:
        running.set()
        while not done.is_set():
            pass

    token = CancelToken()
    sys.setswitchinterval(0.2)
    try:
        threads = start(busy)
        running.wait()
        began = time.perf_counter()
        assert not token.wait(0)
        token.cancel()
        assert token.wait()
        assert time.perf_counter() - began < 0.1
    finally:
        done.set()
        sys.setswitchinterval(before)
    finish(threads)


EXITS_WHILE_THREADS_WAIT = """
import threading
from aloy.concurrency import CancelToken

token, deadline = CancelToken(), CancelToken(timeout=3600)

def again():
    while not token.wait(0.001):
        pass

for call in [again, token.wait, deadline.wait] * 5:
    threading.Thread(target=call, daemon=True).start()
"""


def test_a_program_exits_cleanly_while_daemon_threads_wait() -> None:
    for _ in range(5):
        result = subprocess.run(
            [sys.executable, "-c", EXITS_WHILE_THREADS_WAIT],
            capture_output=True,
            text=True,
            timeout=LONG,
        )
        assert (result.returncode, result.stderr) == (0, "")


@pytest.mark.parametrize(
    ("timeout", "error", "message"),
    [
        (-0.1, ValueError, r"from 0 to 1e9 seconds, but got -0.1 .* max\(timeout, 0\)"),
        (math.nan, ValueError, "from 0 to 1e9 seconds, but got nan"),
        (math.inf, ValueError, "but got inf .* leave it out to wait without a limit"),
        ("1", TypeError, "must be a number of seconds, such as 2.5, but got '1'"),
    ],
)
def test_a_timeout_that_makes_no_sense_is_refused(
    timeout: Any, error: type[Exception], message: str
) -> None:
    for call in (
        lambda: CancelToken(timeout=timeout),
        lambda: CancelToken().wait(timeout),
    ):
        with pytest.raises(error, match=message):
            call()


def test_a_token_equals_only_itself_and_can_be_a_key() -> None:
    first, second = CancelToken(), CancelToken()
    assert first == first
    assert first != second
    assert {first: 1, second: 2}[first] == 1
    assert weakref.ref(first)() is first


@pytest.mark.parametrize("leave", [copy.copy, copy.deepcopy, pickle.dumps])
def test_a_token_stays_in_its_process(leave: Callable[[object], object]) -> None:
    with pytest.raises(TypeError, match=r"cannot be copied or pickled.*Event between"):
        leave(CancelToken())


def test_a_repr_says_how_the_token_stands() -> None:
    token = CancelToken()
    assert repr(token) == "<CancelToken: not cancelled>"
    token.cancel()
    assert repr(token) == "<CancelToken: cancelled>"
    assert re.fullmatch(
        r"<CancelToken: \d\.\d{3} s left>", repr(CancelToken(timeout=9))
    )


@pytest.mark.parametrize("timeout", [None, 0.0005])
def test_threads_that_cancel_and_wait_at_once_all_get_through(
    timeout: float | None,
) -> None:
    rounds = [CancelToken(timeout=timeout) for _ in range(300)]
    ready = threading.Barrier(6)
    answers: list[bool] = []

    def wait() -> None:
        for token in rounds:
            ready.wait()
            answers.append(token.wait(LONG))

    def cancel() -> None:
        for token in rounds:
            ready.wait()
            token.cancel()

    finish(start(wait, wait, wait, wait, cancel, cancel))
    assert answers == [True] * 4 * len(rounds)
