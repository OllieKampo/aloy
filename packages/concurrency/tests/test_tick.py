"""Ticks through the binding: rate, receivers, closing and errors."""

import copy
import itertools
import math
import pickle
import random
import subprocess
import sys
import time
import weakref
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import timedelta
from functools import partial
from itertools import pairwise
from typing import Any

import pytest

from aloy.concurrency import CancelToken, Channel, ChannelClosed, select, tick

from .threads import LONG, finish, interrupted, start, still_waits


def intervals_between(first: float, second: float, interval: float) -> int:
    """Count the intervals from one tick to another, which must be whole."""
    count = round((second - first) / interval)
    assert second == pytest.approx(first + count * interval, abs=1e-6)
    return count


def test_ticks_come_at_a_fixed_rate_from_the_call() -> None:
    began = time.monotonic()
    heartbeat = tick(0.02)
    times = [heartbeat.receive() for _ in range(5)]
    # No tick comes before it is due. Until 3.13 this clock moved in steps of
    # 16 ms on Windows.
    assert times[-1] <= time.monotonic() + time.get_clock_info("monotonic").resolution
    assert times[0] >= began + 0.02
    counts = [intervals_between(times[0], time, 0.02) for time in times]
    assert counts == sorted(set(counts))


def test_a_late_receiver_gets_the_latest_tick_and_then_the_next() -> None:
    heartbeat = tick(0.05)
    first = heartbeat.receive()
    time.sleep(0.22)
    assert len(heartbeat) == 1
    late = heartbeat.receive(timeout=0)
    assert intervals_between(first, late, 0.05) >= 4
    assert intervals_between(late, heartbeat.receive(), 0.05) >= 1


def test_receive_many_gives_the_one_tick() -> None:
    heartbeat = tick(0.005)
    time.sleep(0.03)
    assert len(heartbeat.receive_many(10)) == 1


def test_the_times_follow_pythons_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    # On Windows, the clock of Python 3.12 gains or loses a second a day.
    clock, ahead = time.monotonic, 0.0
    monkeypatch.setattr(time, "monotonic", lambda: clock() + ahead)
    heartbeat = tick(0.001)
    first = heartbeat.receive()
    ahead = 0.01  # less than two steps of that clock, so the rate stays even
    second = heartbeat.receive()
    assert intervals_between(first, second, 0.001) >= 1
    ahead = 1000.0
    assert heartbeat.receive() - second == pytest.approx(1000, abs=LONG)


def pausing_clock(pauses: Iterable[tuple[float, float]]) -> Callable[[], float]:
    """Make a clock that stops its thread before and after it is read.

    The system can do that to any thread at any time.
    """
    clock, left = time.monotonic, iter(pauses)

    def read() -> float:
        before, after = next(left, (0, 0))
        time.sleep(before)
        now = clock()
        time.sleep(after)
        return now

    return read


def test_a_pause_in_the_call_does_not_make_the_times_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = time.monotonic
    monkeypatch.setattr(time, "monotonic", pausing_clock([(0, 0.04), (0.04, 0)]))
    heartbeat = tick(0.003)
    # Each is a little late to arrive, but not all of them by a whole pause.
    assert min(-(heartbeat.receive() - clock()) for _ in range(10)) < 0.03


def test_a_pause_in_a_receive_does_not_change_the_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heartbeat = tick(0.003)
    first = heartbeat.receive()
    pauses = [(0, 0.07), (0.07, 0), (0, 0)] * 4
    monkeypatch.setattr(time, "monotonic", pausing_clock(pauses))
    times = [first, *[heartbeat.receive() for _ in range(5)]]
    for earlier, later in pairwise(times):
        assert intervals_between(earlier, later, 0.003) >= 1


def test_a_wait_ends_with_an_error_if_no_tick_is_due() -> None:
    heartbeat = tick(3600)
    assert len(heartbeat) == 0
    for timeout in (0, 0.001):
        with pytest.raises(TimeoutError, match=r"within timeout=0.*interval of 3600 s"):
            heartbeat.receive(timeout=timeout)
        with pytest.raises(TimeoutError, match=r"within timeout=0.*interval of 3600 s"):
            heartbeat.receive_many(1, timeout=timeout)


def test_each_tick_goes_to_one_receiver() -> None:
    heartbeat = tick(0.002)
    received: list[float] = []
    threads = start(*[lambda: received.extend(heartbeat)] * 4)
    time.sleep(0.1)
    heartbeat.close()
    finish(threads)
    assert received
    assert set(Counter(received).values()) == {1}


def test_threads_that_mix_every_wait_share_the_ticks() -> None:
    interval = 0.0002
    began = time.monotonic()
    heartbeat, stop = tick(interval), CancelToken()
    received: list[list[float]] = [[] for _ in range(8)]

    def receive(mine: list[float], seed: int) -> None:
        waits = random.Random(seed)
        while True:
            timeout = waits.choice([0, 1e-5, LONG])
            try:
                match waits.randrange(4):
                    case 0:
                        mine.append(heartbeat.receive(timeout=timeout))
                    case 1:
                        mine += heartbeat.receive_many(3, timeout=timeout)
                    case 2:
                        source, due = select(heartbeat, stop, timeout=timeout)
                        if source is stop:
                            return
                        mine.append(due)
                    case _:
                        mine.append(next(heartbeat))
            except TimeoutError:
                pass
            except (ChannelClosed, StopIteration):
                return

    threads = start(*[partial(receive, received[n], n) for n in range(8)])
    time.sleep(0.5)
    heartbeat.close()
    stop.cancel()
    finish(threads)
    passed = time.monotonic() + time.get_clock_info("monotonic").resolution - began
    everything = sorted(itertools.chain(*received))
    counts = [intervals_between(everything[0], due, interval) for due in everything]
    assert counts == sorted(set(counts))
    assert 1 <= len(counts) <= passed / interval
    for mine in received:
        assert mine == sorted(mine)


def test_closing_ends_every_wait() -> None:
    heartbeat = tick(3600)
    ended: list[object] = []

    def refused(call: Callable[[], object]) -> None:
        with pytest.raises(ChannelClosed):
            call()
        ended.append(call)

    threads = start(
        lambda: ended.append(list(heartbeat)),
        lambda: refused(heartbeat.receive),
        lambda: refused(lambda: heartbeat.receive(timeout=LONG)),
        lambda: refused(lambda: heartbeat.receive_many(3)),
    )
    assert all([still_waits(thread) for thread in threads])
    assert not heartbeat.closed
    heartbeat.close()
    heartbeat.close()
    finish(threads)
    assert len(ended) == 4
    assert heartbeat.closed


def test_a_closed_tick_gives_nothing_more_even_if_it_is_due() -> None:
    heartbeat = tick(0.001)
    time.sleep(0.01)
    heartbeat.close()
    assert len(heartbeat) == 0
    assert list(heartbeat) == []
    with pytest.raises(
        ChannelClosed, match="no more will come; loop over the tick, which ends"
    ):
        heartbeat.receive(timeout=0)


@pytest.mark.parametrize(
    "receive",
    [
        pytest.param(lambda heartbeat: heartbeat.receive(), id="receive"),
        pytest.param(lambda heartbeat: heartbeat.receive(timeout=LONG), id="timeout"),
        pytest.param(next, id="iteration"),
    ],
)
def test_ctrl_c_ends_a_wait_for_a_tick(
    receive: Callable[[Channel[float]], object],
) -> None:
    heartbeat = tick(3600)
    with interrupted(heartbeat.close):
        receive(heartbeat)


# On a slow machine a tick every 1e-6 seconds is always due. Then this loop never
# lets go of the interpreter, and the thread that interrupts it never runs.
@pytest.mark.parametrize("interval", [1e-5, 0.001])
def test_ctrl_c_ends_a_loop_that_runs_no_python(interval: float) -> None:
    heartbeat = tick(interval)
    with interrupted(heartbeat.close):
        list(heartbeat)


def test_a_tick_cannot_be_sent_to() -> None:
    heartbeat = tick(3600)
    with pytest.raises(
        TypeError, match=r"cannot be sent to, but got 1.5 \(float\); it"
    ):
        heartbeat.send(1.5)
    assert len(heartbeat) == 0


@pytest.mark.parametrize(
    ("interval", "error", "message"),
    [
        (0, ValueError, r"from 1e-6 to 1e9 seconds, but got 0 \(int\).* tick\(1.0\)"),
        (-1.0, ValueError, "from 1e-6 to 1e9 seconds, but got -1.0"),
        (1e-7, ValueError, "from 1e-6 to 1e9 seconds, but got 1e-07"),
        (math.nan, ValueError, "from 1e-6 to 1e9 seconds, but got nan"),
        (10**400, ValueError, "from 1e-6 to 1e9 seconds, but got 1000"),
        ("1", TypeError, r"number of seconds, such as 2.5, but got '1' .* tick\(1.0\)"),
        (None, TypeError, "number of seconds, such as 2.5, but got None"),
        (timedelta(seconds=1), TypeError, r"pass its total_seconds\(\)"),
    ],
)
def test_an_interval_that_makes_no_sense_is_refused(
    interval: Any, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        tick(interval)


def test_the_shortest_and_the_longest_interval_work() -> None:
    busy, idle = tick(1e-6), tick(1e9)
    assert busy.receive() < busy.receive()
    with pytest.raises(TimeoutError):
        idle.receive(timeout=0.001)
    with pytest.raises(ValueError, match="limit must be at least 1"):
        busy.receive_many(0)
    with pytest.raises(ValueError, match="timeout must be from 0"):
        busy.receive(timeout=-1)


def test_a_tick_is_a_channel() -> None:
    heartbeat = tick(3600)
    assert isinstance(heartbeat, Channel)
    assert heartbeat
    assert iter(heartbeat) is heartbeat
    assert weakref.ref(heartbeat)() is heartbeat
    assert heartbeat == heartbeat
    assert heartbeat != tick(3600)
    assert repr(heartbeat) == "<Channel: a tick every 3600 s>"
    heartbeat.close()
    assert repr(heartbeat) == "<Channel: a tick every 3600 s, closed>"
    for leave in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError, match="cannot be copied or pickled"):
            leave(heartbeat)
    with pytest.raises(TypeError, match="is not a container"):
        assert 1.0 in heartbeat


EXITS_WHILE_THREADS_WAIT = """
import threading
from aloy.concurrency import tick

for interval in [0.001, 3600] * 5:
    threading.Thread(target=list, args=(tick(interval),), daemon=True).start()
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
