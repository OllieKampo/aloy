"""select through the binding: what comes first, waits, ends, errors, threads."""

import _thread
import doctest
import gc
import inspect
import queue
import random
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.concurrency import CancelToken, Channel, ChannelClosed, select, tick

from .threads import LONG, finish, interrupted, start, still_waits


@pytest.mark.parametrize("documented", [select, ChannelClosed])
def test_the_examples_of_a_compiled_name_run(documented: Any) -> None:
    # doctest finds only the names that Python code defines.
    parser, runner = doctest.DocTestParser(), doctest.DocTestRunner()
    text = inspect.getdoc(documented)
    assert text is not None
    runner.run(parser.get_doctest(text, {}, documented.__name__, None, None))
    assert runner.failures == 0
    assert runner.tries > 3


# The design's example.


def test_one_thread_serves_commands_a_timer_and_a_stop_signal() -> None:
    commands: Channel[str] = Channel()
    stop = CancelToken()
    heartbeat = tick(0.005)
    handled, beats = [], []
    beaten = threading.Event()

    def serve() -> None:
        while True:
            source, value = select(commands, heartbeat, stop)
            if source is stop:
                break
            if source is commands:
                handled.append(value)
            else:
                beats.append(value)
                beaten.set()

    threads = start(serve)
    commands.send("one")
    assert beaten.wait(LONG)
    commands.send("two")
    while len(commands):
        time.sleep(0.001)
    stop.cancel()
    finish(threads)
    assert handled == ["one", "two"]
    assert beats == sorted(set(beats))


# What comes first.


def test_a_set_token_comes_before_any_value() -> None:
    jobs: Channel[int] = Channel()
    stop, limit = CancelToken(), CancelToken(timeout=3600)
    jobs.send(1)
    assert select(jobs, limit, stop) == (jobs, 1)
    jobs.send(2)
    stop.cancel()
    for _ in range(3):
        assert select(jobs, limit, stop) == (stop, None)
    limit.cancel()
    assert select(jobs, limit, stop) == (limit, None)
    assert select(stop, jobs, limit) == (stop, None)
    assert len(jobs) == 1


def test_a_quiet_channel_is_served_beside_a_backlog() -> None:
    busy, quiet, idle = Channel[int](), Channel[int](), Channel[int]()
    for value in range(100):
        busy.send(value)
    assert select(busy, quiet, idle) == (busy, 0)
    quiet.send(-1)
    quiet.send(-2)
    received = [select(busy, quiet, idle)[1] for _ in range(6)]
    assert received == [-1, 1, -2, 2, 3, 4]


def test_a_tick_that_is_due_takes_its_turn() -> None:
    busy: Channel[int] = Channel()
    heartbeat = tick(0.001)
    for value in range(100):
        busy.send(value)
    time.sleep(0.01)
    sources = [select(busy, heartbeat)[0] for _ in range(2)]
    assert sources == [busy, heartbeat]


def test_every_source_is_given_back_as_the_object_that_was_passed() -> None:
    channels: list[Channel[int]] = [Channel() for _ in range(40)]
    for number in reversed(range(40)):
        channels[number].send(number)
        source, value = select(*channels)
        assert source is channels[number]
        assert value == number


def test_a_channel_may_be_given_twice() -> None:
    channel: Channel[int] = Channel()
    received = []
    [receiver] = start(lambda: received.append(select(channel, channel)))
    assert still_waits(receiver)
    channel.send(1)
    finish([receiver])
    assert received == [(channel, 1)]
    channel.send(2)
    assert channel.receive(timeout=0) == 2


# Waiting.


@pytest.mark.parametrize("which", [0, 1, 2])
def test_a_wait_ends_with_whatever_comes_first(which: int) -> None:
    jobs, results, stop = Channel[int](), Channel[int](), CancelToken()
    received = []
    [receiver] = start(lambda: received.append(select(jobs, results, stop)))
    assert still_waits(receiver)
    [lambda: jobs.send(5), lambda: results.send(6), stop.cancel][which]()
    finish([receiver])
    assert received == [[(jobs, 5), (results, 6), (stop, None)][which]]


def test_a_deadline_and_a_tick_end_a_wait() -> None:
    quiet: Channel[int] = Channel()
    began = time.perf_counter()
    limit = CancelToken(timeout=0.02)
    assert select(quiet, limit) == (limit, None)
    assert time.perf_counter() - began >= 0.0199
    before = time.monotonic()  # another clock than the one above, on Windows
    heartbeat = tick(0.01)
    source, due = select(quiet, heartbeat)
    assert source is heartbeat
    assert due > before


@pytest.mark.parametrize("timeout", [0, 0.0, 0.005])
def test_a_wait_that_times_out_has_taken_nothing(timeout: float) -> None:
    first, second = Channel[str](), Channel[str]()
    with pytest.raises(TimeoutError, match="nothing was ready within timeout=0"):
        select(first, second, tick(3600), CancelToken(), timeout=timeout)
    second.send("kept")
    first.send("too")
    assert select(first, second, timeout=timeout) == (first, "too")
    assert select(first, second, timeout=timeout) == (second, "kept")


def test_a_timeout_of_zero_keeps_the_interpreter() -> None:
    # A thread that lets go of the GIL has it back only after this interval.
    before = sys.getswitchinterval()
    running, done = threading.Event(), threading.Event()

    def busy() -> None:
        running.set()
        while not done.is_set():
            pass

    first, second = Channel[int](), Channel[int]()
    sys.setswitchinterval(0.2)
    try:
        threads = start(busy)
        running.wait()
        began = time.perf_counter()
        with pytest.raises(TimeoutError):
            select(first, second, timeout=0)
        second.send(1)
        assert select(first, second) == (second, 1)
        assert time.perf_counter() - began < 0.1
    finally:
        done.set()
        sys.setswitchinterval(before)
    finish(threads)


def test_ctrl_c_ends_a_wait_that_has_taken_nothing() -> None:
    first, second, stop = Channel[int](), Channel[int](), CancelToken()
    with interrupted(stop.cancel):
        select(first, second, tick(3600), stop)
    second.send(1)
    assert select(first, second, stop) == (second, 1)


def test_ctrl_c_ends_a_wait_that_keeps_being_woken_for_nothing() -> None:
    first, second = Channel[int](), Channel[int]()

    def send_and_take_back() -> None:
        time.sleep(0.002)
        second.send(1)
        second.receive(timeout=0)

    with interrupted(second.close, send_and_take_back):
        while True:
            select(first, second)


def test_a_signal_handler_can_set_the_token_it_interrupts() -> None:
    quiet, stop = Channel[int](), CancelToken()
    before = signal.signal(signal.SIGINT, lambda *_: stop.cancel())
    try:
        timer = threading.Timer(0.02, _thread.interrupt_main)
        timer.start()
        assert select(quiet, stop) == (stop, None)
        timer.join()
    finally:
        signal.signal(signal.SIGINT, before)


# Ending.


def test_it_goes_on_with_the_rest_and_ends_with_the_last_channel() -> None:
    outputs = [Channel[int]() for _ in range(3)]
    merged: list[int] = []

    def merge() -> None:
        with pytest.raises(
            ChannelClosed, match=r"every channel given to select\(\) is"
        ):
            while True:
                merged.append(select(*outputs, tick(0.001), CancelToken())[1])

    def produce(number: int) -> None:
        for value in range(number * 10):
            outputs[number].send(value)
        outputs[number].close()

    finish(start(merge, *[lambda n=n: produce(n) for n in range(3)]))
    values = [value for value in merged if isinstance(value, int)]
    assert sorted(values) == sorted([*range(10), *range(20)])


def test_closing_the_last_channel_ends_a_wait() -> None:
    first, second = Channel[int](), Channel[int]()
    ended = threading.Event()

    def wait() -> None:
        with pytest.raises(ChannelClosed):
            select(first, second, tick(3600), CancelToken())
        ended.set()

    [waiter] = start(wait)
    first.close()
    assert still_waits(waiter)
    second.close()
    finish([waiter])
    assert ended.is_set()


def test_a_set_token_comes_before_the_end() -> None:
    channel, stop = Channel[int](), CancelToken()
    channel.close()
    stop.cancel()
    assert select(channel, stop) == (stop, None)


def test_with_no_channel_but_ticks_it_waits_for_the_token() -> None:
    heartbeat, stop = tick(0.002), CancelToken()
    source, _ = select(heartbeat, stop)
    assert source is heartbeat
    heartbeat.close()
    with pytest.raises(TimeoutError):
        select(heartbeat, stop, timeout=0.005)
    with pytest.raises(ChannelClosed):
        select(heartbeat)
    threading.Timer(0.01, stop.cancel).start()
    assert select(heartbeat, stop) == (stop, None)
    assert select(stop) == (stop, None)


# Refusals.


def test_it_refuses_what_it_cannot_wait_on() -> None:
    channel: Any = Channel()
    channel.send(1)
    with pytest.raises(TypeError, match=r"at least one channel.*select\(jobs, stop\)"):
        select()
    for several in ([channel], (channel,)):
        with pytest.raises(
            TypeError, match=r"1 waiting.*; unpack .*select\(\*channels\)"
        ):
            select(several)  # type: ignore[call-overload]
    for other in (queue.Queue(), None, 1.0, Channel, threading.Event()):
        with pytest.raises(
            TypeError, match=r"channels, ticks and tokens, but got .*; have"
        ):
            select(channel, other)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="timeout must be from 0 to 1e9 seconds"):
        select(channel, timeout=-1)
    assert len(channel) == 1


# Against a plain model.

CALLS = st.one_of(
    st.tuples(st.just("send"), st.integers(0, 2)),
    st.tuples(st.just("close"), st.integers(0, 2)),
    st.tuples(st.just("select"), st.permutations([0, 1, 2])),
)


@settings(deadline=None)
@given(calls=st.lists(CALLS, max_size=60))
def test_it_matches_a_model_that_keeps_the_order_of_choices(
    calls: list[tuple[str, Any]],
) -> None:
    channels: list[Channel[int]] = [Channel() for _ in range(3)]
    values: list[deque[int]] = [deque() for _ in range(3)]
    closed: set[int] = set()
    chosen = [-1, -1, -1]
    for now, (call, argument) in enumerate(calls):
        if call == "close":
            channels[argument].close()
            closed.add(argument)
        elif call == "send" and argument not in closed:
            channels[argument].send(now)
            values[argument].append(now)
        elif call == "select":
            group = [channels[number] for number in argument]
            ready = [number for number in argument if values[number]]
            if ready:
                winner = min(ready, key=lambda number: chosen[number])
                chosen[winner] = now
                expected = (channels[winner], values[winner].popleft())
                assert select(*group, timeout=0) == expected
            else:
                with pytest.raises(ChannelClosed if len(closed) == 3 else TimeoutError):
                    select(*group, timeout=0)


# Threads: on free-threaded builds these run truly in parallel.


def test_threads_that_mix_every_wait_lose_and_repeat_nothing() -> None:
    channels: list[Channel[tuple[int, int]]] = [Channel(), Channel(1), Channel(10)]
    senders, each = 6, 700
    ready = threading.Barrier(senders + 4)
    received: list[list[tuple[int, int]]] = [[] for _ in range(4)]
    heartbeat, never = tick(0.001), CancelToken()

    def send(sender: int) -> None:
        waits = random.Random(sender)
        ready.wait()
        for number in range(each):
            while True:
                try:
                    timeout = waits.choice([0, 1e-5, 1])
                    channels[sender % 3].send((sender, number), timeout=timeout)
                    break
                except TimeoutError:
                    pass

    def receive(receiver: int) -> None:
        waits = random.Random(receiver)
        ready.wait()
        while True:
            group = waits.sample(channels, waits.randint(1, 3))
            # A long wait on every channel, so that a lost wake-up would show.
            # On fewer it is short, since values may come to the others alone.
            timeout = waits.choice([0, 1e-5, LONG if len(group) == 3 else 1e-3])
            try:
                if len(group) == 1:
                    received[receiver].append(group[0].receive(timeout=timeout))
                else:
                    extra = waits.choice([(), (heartbeat,), (never,)])
                    source, value = select(*group, *extra, timeout=timeout)
                    if source is not heartbeat:
                        received[receiver].append(value)
            except TimeoutError:
                pass
            except ChannelClosed:
                if all(channel.closed and not len(channel) for channel in channels):
                    return

    sending = start(*[lambda n=n: send(n) for n in range(senders)])
    receiving = start(*[lambda n=n: receive(n) for n in range(4)])
    finish(sending)
    for channel in channels:
        channel.close()
    finish(receiving)
    everything = sorted(value for values in received for value in values)
    assert everything == [(s, number) for s in range(senders) for number in range(each)]
    for values in received:
        for sender in range(senders):
            numbers = [number for source, number in values if source == sender]
            assert numbers == sorted(numbers)


def test_a_value_is_given_back_with_no_reference_kept() -> None:
    channel: Channel[object] = Channel()
    value = ["a list"]
    before = sys.getrefcount(value)
    channel.send(value)
    source, received = select(channel, CancelToken())
    assert received is value
    del received
    assert sys.getrefcount(value) == before
    gc.collect()
    assert source is channel


EXITS_WHILE_THREADS_WAIT = """
import threading
from aloy.concurrency import CancelToken, Channel, select, tick

channels, stop = [Channel(), Channel()], CancelToken()

def wait(*sources, **options):
    while True:
        try:
            select(*sources, **options)
        except TimeoutError:
            pass

for sources, options in [
    (channels, {}),
    ([*channels, stop, tick(3600)], {}),
    ([*channels, tick(0.001)], {}),
    ([*channels, stop], {"timeout": 0.001}),
] * 4:
    threading.Thread(target=wait, args=sources, kwargs=options, daemon=True).start()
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


def test_many_threads_on_one_token_all_stop() -> None:
    stop = CancelToken()
    quiet: Channel[int] = Channel()
    stopped: list[Callable[[], object]] = []

    def work() -> None:
        while select(quiet, tick(0.001), stop)[0] is not stop:
            pass
        stopped.append(work)

    threads = start(*[work] * 20)
    time.sleep(0.02)
    stop.cancel()
    finish(threads)
    assert len(stopped) == 20
