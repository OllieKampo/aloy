"""Channel through the binding: behaviour, waits, errors, protocols, threads."""

import _thread
import contextlib
import copy
import gc
import math
import pickle
import random
import signal
import subprocess
import sys
import sysconfig
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Collection, Iterator
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.concurrency import Channel, ChannelClosed, _core

# Far longer than any wait here should last, so that a lost wake-up fails a
# test and does not hang it.
LONG = 30.0


def start(*targets: Callable[[], object]) -> list[threading.Thread]:
    threads = [threading.Thread(target=target, daemon=True) for target in targets]
    for thread in threads:
        thread.start()
    return threads


def finish(threads: list[threading.Thread]) -> None:
    for thread in threads:
        thread.join(LONG)
        assert not thread.is_alive()


def still_waits(thread: threading.Thread) -> bool:
    """Say whether a call blocks. It can never fail a call that does."""
    thread.join(0.05)
    return thread.is_alive()


# The design's examples.


def test_workers_share_jobs_and_end_when_the_channel_closes() -> None:
    jobs = Channel(capacity=100)
    results = Channel()

    def worker() -> None:
        for job in jobs:
            results.send(job * 2)

    threads = start(*[worker] * 4)
    for job in range(1000):
        jobs.send(job)
    jobs.close()
    finish(threads)
    results.close()
    assert sorted(results) == [job * 2 for job in range(1000)]


def test_a_channel_that_drops_holds_the_newest_value() -> None:
    frames = Channel(capacity=1, overflow="drop_oldest")
    for frame in range(10):
        frames.send(frame, timeout=0)
    assert len(frames) == 1
    assert frames.receive() == 9


# Values, room and order.


def test_values_leave_in_the_order_they_were_sent() -> None:
    channel = Channel()
    values = [None, 1, "two", None, [3]]
    for value in values:
        channel.send(value)
    assert len(channel) == 5
    assert [channel.receive() for _ in values] == values
    assert len(channel) == 0


def test_dropping_keeps_the_newest_values_in_order() -> None:
    channel = Channel(3, overflow="drop_oldest")
    for value in range(10):
        channel.send(value)
    assert channel.receive_many(10) == [7, 8, 9]


def test_a_full_channel_holds_its_sender_back() -> None:
    channel = Channel(capacity=2)
    channel.send(1)
    channel.send(2)
    [sender] = start(lambda: channel.send(3))
    assert still_waits(sender)
    assert len(channel) == 2
    assert channel.receive() == 1
    finish([sender])
    assert channel.receive_many(5) == [2, 3]


def test_an_empty_channel_holds_its_receiver_back() -> None:
    channel = Channel()
    received = []
    [receiver] = start(lambda: received.append(channel.receive()))
    assert still_waits(receiver)
    channel.send("hello")
    finish([receiver])
    assert received == ["hello"]


def test_receive_many_waits_for_one_value_and_never_for_a_batch() -> None:
    channel = Channel()
    received = []
    [receiver] = start(lambda: received.append(channel.receive_many(10)))
    assert still_waits(receiver)
    channel.send(1)
    finish([receiver])
    assert received == [[1]]
    for value in range(5):
        channel.send(value)
    assert channel.receive_many(3) == [0, 1, 2]
    assert channel.receive_many(3) == [3, 4]


def test_receive_many_makes_room_for_as_many_senders() -> None:
    channel = Channel(capacity=3)
    for value in range(3):
        channel.send(value)
    senders = start(*[lambda: channel.send("late")] * 3)
    assert still_waits(senders[0])
    assert channel.receive_many(3) == [0, 1, 2]
    finish(senders)
    assert channel.receive_many(3) == ["late"] * 3


@pytest.mark.parametrize("huge", [2**63, 10**30])
def test_a_count_too_large_for_any_channel_is_no_limit(huge: int) -> None:
    channel = Channel(huge)
    channel.send(1)
    assert channel.receive_many(huge) == [1]


# Closing.


def test_a_closed_channel_gives_what_is_left_and_then_ends() -> None:
    channel = Channel()
    for value in range(3):
        channel.send(value)
    assert not channel.closed
    channel.close()
    channel.close()
    assert channel.closed
    assert channel.receive() == 0
    assert list(channel) == [1, 2]
    assert list(channel) == []
    for receive in (channel.receive, lambda: channel.receive_many(2)):
        with pytest.raises(ChannelClosed, match="closed and empty, so no value will"):
            receive()
    with pytest.raises(ChannelClosed, match=r"takes no more values; call close\(\)"):
        channel.send(3)
    assert issubclass(ChannelClosed, RuntimeError)


def test_closing_releases_every_waiter() -> None:
    empty, full = Channel(), Channel(capacity=1)
    full.send("first")
    ended = []

    def refused(call: Callable[[], object]) -> None:
        with pytest.raises(ChannelClosed):
            call()
        ended.append(call)

    threads = start(
        lambda: refused(empty.receive),
        lambda: refused(lambda: empty.receive_many(5)),
        lambda: ended.extend(empty),
        lambda: refused(lambda: full.send("second")),
        lambda: refused(lambda: full.send("third", timeout=LONG)),
    )
    assert all([still_waits(thread) for thread in threads])
    empty.close()
    full.close()
    finish(threads)
    assert len(ended) == 4
    assert list(full) == ["first"]


# Waits that end early.


@pytest.mark.parametrize("timeout", [0, 0.0, 0.01])
def test_a_wait_that_times_out_has_moved_nothing(timeout: float) -> None:
    channel = Channel(capacity=1)
    with pytest.raises(TimeoutError, match="no value within timeout=0"):
        channel.receive(timeout=timeout)
    with pytest.raises(TimeoutError, match="no value within timeout=0"):
        channel.receive_many(5, timeout=timeout)
    channel.send("kept", timeout=timeout)
    with pytest.raises(TimeoutError, match=r"no room within .* capacity of 1 is taken"):
        channel.send("refused", timeout=timeout)
    assert channel.receive(timeout=timeout) == "kept"
    assert len(channel) == 0


def test_a_timeout_of_zero_keeps_the_interpreter() -> None:
    # A thread that lets go of the GIL has it back only after this interval.
    before = sys.getswitchinterval()
    running, done = threading.Event(), threading.Event()

    def busy() -> None:
        running.set()
        while not done.is_set():
            pass

    channel: Channel[None] = Channel(capacity=1)
    sys.setswitchinterval(0.2)
    try:
        threads = start(busy)
        running.wait()
        began = time.perf_counter()
        with pytest.raises(TimeoutError):
            channel.receive(timeout=0)
        channel.send(None)
        with pytest.raises(TimeoutError):
            channel.send(None, timeout=0)
        assert time.perf_counter() - began < 0.1
    finally:
        done.set()
        sys.setswitchinterval(before)
    finish(threads)


@contextlib.contextmanager
def interrupted(channel: Channel[Any], *others: Callable[[], object]) -> Iterator[None]:
    """Expect Ctrl-C to end the block, while a thread for each of others repeats it."""
    began, done = threading.Event(), threading.Event()

    def interrupt() -> None:
        began.wait()
        time.sleep(0.05)
        _thread.interrupt_main()
        # A fault would wait for ever, so the channel is closed, which fails too.
        if not done.wait(10):
            channel.close()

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
        assert not channel.closed
    finally:
        done.set()
    finish(threads)


@pytest.mark.parametrize(
    "receive",
    [
        pytest.param(lambda channel: channel.receive(), id="receive"),
        pytest.param(lambda channel: channel.receive(timeout=LONG), id="timeout"),
        pytest.param(lambda channel: channel.receive_many(5), id="receive_many"),
        pytest.param(next, id="iteration"),
    ],
)
def test_ctrl_c_ends_a_receive_that_has_taken_nothing(
    receive: Callable[[Channel[str]], object],
) -> None:
    channel: Channel[str] = Channel()
    with interrupted(channel):
        receive(channel)
    channel.send("kept")
    assert channel.receive() == "kept"


def test_ctrl_c_ends_a_send_that_has_sent_nothing() -> None:
    channel = Channel(capacity=1)
    channel.send("first")
    with interrupted(channel):
        channel.send("second")
    assert channel.receive_many(5) == ["first"]


def test_ctrl_c_ends_a_receive_that_keeps_being_woken_for_nothing() -> None:
    channel: Channel[None] = Channel()

    def send_and_take_back() -> None:
        time.sleep(0.002)
        channel.send(None)
        channel.receive(timeout=0)

    with interrupted(channel, send_and_take_back):
        while True:
            channel.receive()


def test_ctrl_c_ends_a_send_that_keeps_being_woken_for_nothing() -> None:
    channel: Channel[None] = Channel(capacity=1)
    channel.send(None)

    def take_and_send_back() -> None:
        time.sleep(0.002)
        channel.receive(timeout=0)
        channel.send(None, timeout=0)

    with interrupted(channel, take_and_send_back):
        while True:
            channel.send(None)


def test_ctrl_c_ends_a_loop_that_runs_no_python() -> None:
    channel: Channel[None] = Channel()

    def send_now_and_then() -> None:
        time.sleep(0.001)
        channel.send(None)

    with interrupted(channel, send_now_and_then):
        list(channel)


def test_ctrl_c_ends_a_loop_that_never_has_to_wait() -> None:
    channel: Channel[None] = Channel()

    def send_without_a_pause() -> None:
        for _ in range(1000):
            channel.send(None)

    with interrupted(channel, *[send_without_a_pause] * 3):
        list(channel)


def test_a_signal_handler_can_close_the_channel_it_interrupts() -> None:
    channel = Channel()
    before = signal.signal(signal.SIGINT, lambda *_: channel.close())
    try:
        timer = threading.Timer(0.02, _thread.interrupt_main)
        timer.start()
        assert list(channel) == []
        timer.join()
    finally:
        signal.signal(signal.SIGINT, before)


EXITS_WHILE_THREADS_WAIT = """
import threading
from aloy.concurrency import Channel

channel, full = Channel(), Channel(capacity=1)
full.send(None)

def wait(call):
    while True:
        try:
            call()
        except TimeoutError:
            pass

for call in [
    lambda: channel.receive(timeout=0.001),
    lambda: full.send(None, timeout=0.001),
    channel.receive,
] * 5:
    threading.Thread(target=wait, args=(call,), daemon=True).start()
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


# Refusals, each of which says how to fix the call.


@pytest.mark.parametrize(
    ("arguments", "options", "error", "message"),
    [
        ((0,), {}, ValueError, r"capacity must be at least 1, but got 0 \(int\)"),
        ((-(10**30),), {}, ValueError, "capacity must be at least 1, but got -1000"),
        ((True,), {}, TypeError, r"must be an int of at least 1, but got True"),
        ((1.5,), {}, TypeError, r"must be an int of at least 1, but got 1.5 \(float\)"),
        (("9",), {}, TypeError, "leave it out for a channel with no limit"),
        ((1,), {"overflow": "drop"}, ValueError, "'wait' or 'drop_oldest', but got"),
        ((1,), {"overflow": True}, TypeError, "'wait' or 'drop_oldest', but got True"),
        ((), {"overflow": "drop_oldest"}, ValueError, "needs a capacity, since"),
    ],
)
def test_a_channel_refuses_settings_it_cannot_keep(
    arguments: tuple[Any, ...],
    options: dict[str, Any],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        Channel(*arguments, **options)


@pytest.mark.parametrize(
    ("timeout", "error", "message"),
    [
        (-0.1, ValueError, r"from 0 to 1e9 seconds, but got -0.1 .* max\(timeout, 0\)"),
        (10**400, ValueError, "from 0 to 1e9 seconds, but got 1000"),
        (math.nan, ValueError, "from 0 to 1e9 seconds, but got nan"),
        (math.inf, ValueError, "but got inf .* leave it out to wait without a limit"),
        ("1", TypeError, "must be a number of seconds, such as 2.5, but got '1'"),
        (timedelta(seconds=1), TypeError, r"pass its total_seconds\(\)"),
    ],
)
def test_a_timeout_that_makes_no_sense_is_refused(
    timeout: Any, error: type[Exception], message: str
) -> None:
    channel = Channel()
    calls: list[Callable[[], object]] = [
        lambda: channel.send(1, timeout=timeout),
        lambda: channel.receive(timeout=timeout),
        lambda: channel.receive_many(1, timeout=timeout),
    ]
    for call in calls:
        with pytest.raises(error, match=message):
            call()
    assert len(channel) == 0


def test_receive_many_refuses_a_limit_below_one() -> None:
    channel = Channel()
    channel.send(1)
    with pytest.raises(ValueError, match=r"limit must be at least 1, but got 0"):
        channel.receive_many(0)
    with pytest.raises(TypeError, match=r"limit must be an int .* receive_many\(100\)"):
        channel.receive_many(None)
    assert len(channel) == 1


def test_counts_can_be_any_integer_that_python_counts_with() -> None:
    class Two:  # as NumPy's integers are: not an int, but with __index__
        def __index__(self) -> int:
            return 2

    two: Any = Two()
    channel: Channel[int] = Channel(two)
    channel.send(1)
    channel.send(2)
    with pytest.raises(TimeoutError, match="its capacity of 2 is taken up"):
        channel.send(3, timeout=0)
    assert channel.receive_many(two) == [1, 2]


# How a channel behaves as an object.


def test_a_search_is_refused_and_takes_nothing() -> None:
    channel: Channel[int] = Channel()
    channel.send(1)
    channel.send(2)
    with pytest.raises(TypeError, match="is not a container"):
        assert 3 in channel
    assert len(channel) == 2


def test_an_empty_channel_is_true() -> None:
    channel = Channel()
    assert channel
    assert len(channel) == 0


def test_a_channel_equals_only_itself_and_can_be_a_key() -> None:
    first, second = Channel(), Channel()
    assert first == first
    assert first != second
    assert {first: 1, second: 2}[first] == 1
    assert weakref.ref(first)() is first
    assert iter(first) is first
    assert not isinstance(first, Collection)


@pytest.mark.parametrize("leave", [copy.copy, copy.deepcopy, pickle.dumps])
def test_a_channel_stays_in_its_process(leave: Callable[[object], object]) -> None:
    with pytest.raises(TypeError, match=r"cannot be copied or pickled.*Queue between"):
        leave(Channel())


def test_the_error_pickles() -> None:
    error = pickle.loads(pickle.dumps(ChannelClosed("done")))
    assert type(error) is ChannelClosed
    assert error.args == ("done",)


def test_a_repr_says_how_the_channel_stands() -> None:
    channel = Channel()
    assert repr(channel) == "<Channel: 0 waiting>"
    channel = Channel(4, overflow="drop_oldest")
    channel.send(1)
    channel.close()
    assert repr(channel) == "<Channel: 1 waiting, capacity 4, drops its oldest, closed>"


class Item:
    channel: object


def test_a_cycle_through_a_channel_is_collected() -> None:
    channel = Channel()
    item = Item()
    item.channel = channel
    channel.send(item)
    gone = weakref.ref(item)
    del channel, item
    gc.collect()
    assert gone() is None


def test_a_value_that_is_dropped_may_use_the_channel() -> None:
    channel = Channel(capacity=1, overflow="drop_oldest")
    seen = []

    class Noisy:
        def __del__(self) -> None:
            seen.append(len(channel))

    channel.send(Noisy())
    channel.send(None)
    gc.collect()
    assert seen == [1]


# Against a plain queue.

CALLS = st.one_of(
    st.just("send"),
    st.just("receive"),
    st.integers(1, 4),
    st.just("close"),
)


@settings(deadline=None)
@given(
    capacity=st.none() | st.integers(1, 3),
    drops=st.booleans(),
    calls=st.lists(CALLS, max_size=40),
)
def test_it_matches_a_deque(
    capacity: int | None, drops: bool, calls: list[str | int]
) -> None:
    drops = drops and capacity is not None
    channel = Channel(capacity, overflow="drop_oldest" if drops else "wait")
    model: deque[int] = deque(maxlen=capacity if drops else None)
    closed = False
    for value, call in enumerate(calls):
        if call == "close":
            channel.close()
            closed = True
        elif call == "send":
            if closed:
                with pytest.raises(ChannelClosed):
                    channel.send(value, timeout=0)
            elif len(model) == capacity and not drops:
                with pytest.raises(TimeoutError):
                    channel.send(value, timeout=0)
            else:
                channel.send(value, timeout=0)
                model.append(value)
        elif not model:
            with pytest.raises(ChannelClosed if closed else TimeoutError):
                channel.receive(timeout=0)
        elif isinstance(call, int):
            taken = [model.popleft() for _ in range(min(call, len(model)))]
            assert channel.receive_many(call, timeout=0) == taken
        else:
            assert channel.receive(timeout=0) == model.popleft()
        assert (len(channel), channel.closed) == (len(model), closed)


# Threads: on free-threaded builds these run truly in parallel.


@pytest.mark.parametrize("capacity", [None, 1, 10])
def test_threads_with_short_timeouts_lose_and_repeat_nothing(
    capacity: int | None,
) -> None:
    channel: Channel[tuple[int, int]] = Channel(capacity)
    # At a capacity of 1 each value takes a switch of threads, which can take
    # ms on a busy machine.
    senders, each = 4, 500 if capacity == 1 else 3_000
    ready = threading.Barrier(2 * senders)
    received: list[list[tuple[int, int]]] = [[] for _ in range(senders)]

    def send(sender: int) -> None:
        waits = random.Random(sender)
        ready.wait()
        for number in range(each):
            while True:
                try:
                    channel.send((sender, number), timeout=waits.choice([0, 1e-5, 1]))
                    break
                except TimeoutError:
                    pass

    def receive(receiver: int) -> None:
        waits = random.Random(receiver)
        ready.wait()
        while True:
            timeout = waits.choice([0, 1e-5, 1])
            try:
                if waits.random() < 0.5:
                    received[receiver].append(channel.receive(timeout=timeout))
                else:
                    received[receiver] += channel.receive_many(3, timeout=timeout)
            except TimeoutError:
                pass
            except ChannelClosed:
                return

    sending = start(*[lambda n=n: send(n) for n in range(senders)])
    receiving = start(*[lambda n=n: receive(n) for n in range(senders)])
    finish(sending)
    channel.close()
    finish(receiving)
    everything = sorted(value for values in received for value in values)
    assert everything == [(s, number) for s in range(senders) for number in range(each)]
    for values in received:
        for sender in range(senders):
            numbers = [number for source, number in values if source == sender]
            assert numbers == sorted(numbers)


def test_threads_that_drop_lose_only_the_oldest() -> None:
    channel: Channel[int] = Channel(capacity=2, overflow="drop_oldest")
    received = []
    [receiver] = start(lambda: received.extend(channel))
    for value in range(20_000):
        channel.send(value)
    channel.close()
    finish([receiver])
    assert received == sorted(set(received))
    assert received[-2:] == [19_998, 19_999]


COLLECTS_WHILE_A_THREAD_WAKES = """
import gc, os, threading
from aloy.concurrency import Channel

finalised, received = [], []

class Value:
    def __del__(self):
        finalised.append(1)

gc.collect()
gc.freeze()
for size in (100, 1_000, 3_000, 30_000):
    channel = Channel()
    receiver = threading.Thread(target=lambda: received.extend(channel))
    receiver.start()
    ballast = [[n] for n in range(size)]
    for _ in range(300):
        channel.send(Value())
        gc.collect()
    channel.close()
    receiver.join()
print(len(received), len(finalised), flush=True)
os._exit(0)
"""


def test_a_value_on_its_way_is_never_taken_for_garbage() -> None:
    # The receiver wakes while the collector runs. Were it to take the value
    # at that moment, the collector would find nothing that holds the value,
    # and would finalise it. A program of its own has little else to collect,
    # so the two overlap often.
    result = subprocess.run(
        [sys.executable, "-c", COLLECTS_WHILE_A_THREAD_WAKES],
        capture_output=True,
        text=True,
        timeout=LONG,
    )
    assert (result.stdout.split(), result.stderr) == (["1200", "0"], "")


def test_every_reference_to_a_value_is_given_back() -> None:
    channel: Channel[object] = Channel()
    for value in [object(), ["a list"], "text" * 9, 10**9, None, int]:
        before = sys.getrefcount(value)
        channel.send(value)
        assert channel.receive() is value
        assert sys.getrefcount(value) == before


def test_a_value_is_finalised_once_its_last_thread_drops_it() -> None:
    class Value:
        pass

    channel: Channel[Value] = Channel()
    alive: list[weakref.ref[Value]] = []

    def send() -> None:
        for _ in range(1000):
            value = Value()
            alive.append(weakref.ref(value))
            channel.send(value)
        channel.close()

    threads = start(send)
    for value in channel:
        assert value is not None
    finish(threads)
    del value
    gc.collect()
    assert [ref for ref in alive if ref() is not None] == []


@pytest.mark.skipif(
    bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    and "abi3t" in Path(_core.__file__).name,
    reason="a wheel for many Pythons cannot see how this one counts references",
)
def test_a_receiver_frees_a_value_without_its_sender() -> None:
    # Held as the sender's, the value would wait for the sender to free it.
    # On AMD processors that made a channel four times as slow.
    class Value:
        pass

    channel: Channel[Value] = Channel()
    freed_by: list[int] = []
    dropped, received = threading.Event(), threading.Event()

    def send() -> None:
        value = Value()
        weakref.finalize(value, lambda: freed_by.append(threading.get_ident()))
        channel.send(value)
        del value
        dropped.set()
        received.wait(LONG)

    threads = start(send)
    value = channel.receive(timeout=LONG)
    assert dropped.wait(LONG)
    del value
    freed_early = list(freed_by)
    received.set()
    finish(threads)
    assert freed_early == [threading.get_ident()]
