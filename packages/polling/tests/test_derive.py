"""Sources whose values are computed from others: what a read of one gives."""

import asyncio
import copy
import functools
import gc
import inspect
import logging
import pickle
import sys
import threading
import time
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import (
    EmptyReadingError,
    Fetched,
    ManualClock,
    Poller,
    Reading,
    Source,
    derive,
)

from .worlds import LIMIT, World, four_ways, time_of


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


class Counted:
    """A function that counts its calls."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function = function
        self.calls = 0

    def __call__(self, *values: Any) -> Any:
        self.calls += 1
        return self.function(*values)


def add(a: int, b: int) -> int:
    return a + b


def pushed(value: Any, name: str = "pushed", **settings: Any) -> Source[Any]:
    source: Source[Any] = Source(name=name, **settings)
    source.push(value)
    return source


@four_ways
async def test_a_derived_reading_is_as_old_as_its_oldest_input(world: World) -> None:
    slow = Source(world.upstream(), interval=10.0, fresh_for=12.0)
    quick = Source(world.upstream(), interval=3.0)
    total = derive(add, slow, quick)
    async with world.polling(slow, quick):
        await world.advance(7.0)
        reading = total.latest()
        assert (reading.value, reading.age, reading.status) == (1 + 3, 7.0, "fresh")
        assert reading.at == slow.latest().at != quick.latest().at
        assert reading.error is None
        await world.advance(4.0)
        # Now the other is the older one.
        reading = total.latest()
        assert (reading.value, reading.age) == (2 + 4, 2.0)
        assert reading.at == quick.latest().at != slow.latest().at


@four_ways
async def test_a_derived_reading_has_the_error_of_an_input(world: World) -> None:
    first, second = world.upstream(), world.upstream()
    a, b = Source(first, interval=10.0), Source(second, interval=10.0)
    total = derive(add, a, b)
    async with world.polling(a, b):
        await world.advance(0)
        second.fails = ConnectionError("b is down")
        await world.advance(10.0)
        reading = total.latest()
        # A is new, and B has the value from before.
        assert (reading.value, reading.age, reading.status) == (3, 10.0, "fresh")
        assert reading.error is second.fails
        first.fails = ConnectionError("a is down")
        await world.advance(10.0)
        reading = total.latest()
        assert (reading.value, reading.age, reading.status) == (3, 20.0, "stale")
        # The first of the two.
        assert reading.error is first.fails
        first.fails = second.fails = None
        await world.advance(10.0)
        assert total.latest().error is None


def test_there_is_no_value_until_each_input_has_one(clock: ManualClock) -> None:
    function = Counted(add)
    a: Source[int] = Source(name="a", expires_after=5.0)
    b: Source[int] = Source(name="b")
    total = derive(function, a, b, name="total")
    a.push(1)
    with pytest.raises(EmptyReadingError) as caught:
        assert total.latest().value
    assert str(caught.value) == (
        "this reading is empty, so it has no value: source 'total' is computed from "
        "source 'b', and nothing has been pushed to source 'b' yet. Give it a value "
        "with source.push(value). Check reading.status first, or use "
        "reading.value_or(default)"
    )
    assert function.calls == 0
    b.push(2)
    with Poller(a, b, clock=clock):
        assert total.latest().value == 3
        clock.advance(5.0)
        assert total.latest() == Reading()
        b.push(3)
        assert total.latest() == Reading()
        assert function.calls == 1
        a.push(4)
        assert total.latest().value == 7


def test_the_error_of_an_input_with_no_value_comes_first(clock: ManualClock) -> None:
    lost, never = ConnectionError("lost"), ConnectionError("never there")
    replies: list[Any] = [1, lost]

    def has_had_one() -> int:
        reply = replies.pop(0)
        if reply is lost:
            raise lost
        return 1

    def has_had_none() -> int:
        raise never

    a = Source(has_had_one, interval=1.0)
    b: Source[int] = Source(name="b")
    c = Source(has_had_none, interval=1.0)
    with Poller(a, b, c, clock=clock):
        clock.advance(1.0)
        assert a.latest().error is lost
        reading = derive(lambda *_: 0, a, b, c).latest()
        # It says more than B does, which is empty too.
        assert reading.error is never
        assert "'has_had_none'" in reading._why
        # B has no error to give, and something is wrong all the same.
        reading = derive(add, a, b).latest()
        assert reading.error is lost
        assert "'b'" in reading._why


def test_the_function_runs_once_for_each_change_and_only_if_read(
    clock: ManualClock,
) -> None:
    upstream = {"fails": False, "count": 0}

    def read_state() -> int:
        upstream["count"] += 1
        if upstream["fails"]:
            raise ConnectionError("no route")
        return upstream["count"]

    state = Source(read_state, interval=1.0, fresh_for=1.5)
    function = Counted(lambda count: [count])
    part = derive(function, state)
    with Poller(state, clock=clock):
        clock.advance(10.0)
        assert function.calls == 0
        value = part.latest().value
        assert value == [11]
        clock.advance(0.5)
        # Every reader gets the same object.
        assert part.latest().value is value
        assert function.calls == 1
        # Neither a failure nor age changes what it is computed from.
        upstream["fails"] = True
        clock.advance(3.0)
        assert part.latest().value is value
        assert part.latest().status == "stale"
        assert part.latest().error is not None
        assert function.calls == 1
        upstream["fails"] = False
        clock.advance(1.0)
        assert part.latest().value == [15]
        assert function.calls == 2
        # A new value is a change, even if it is equal to the last.
        state.push(15)
        assert part.latest().value is not value
        assert function.calls == 3


@four_ways
async def test_a_derived_value_is_never_behind_its_inputs(world: World) -> None:
    state = Source(world.upstream(), interval=1.0)
    part = derive(lambda count: count, state)
    async with world.polling(state) as poller:
        ready = world.begin(poller, "wait_until_ready", timeout=None)
        await world.heard(state, 1)
        await world.advance(0)
        assert await world.result(ready)
        assert part.latest().value == 1
        for value in range(10, 20):
            state.push(value)
            assert part.latest().value == value


def test_a_read_after_a_push_has_it_on_any_thread() -> None:
    state: Source[int] = Source()
    part = derive(lambda count: count, derive(lambda count: count, state))
    pushed = [-1]
    done = threading.Event()

    def read() -> int:
        reads = 0
        while not done.is_set():
            oldest = pushed[0]
            reading = part.latest()
            assert reading.value_or(-1) >= oldest
            reads += 1
        return reads

    with ThreadPoolExecutor(3) as pool:
        readers = [pool.submit(read) for _ in range(3)]
        try:
            end = time.monotonic() + 0.5
            while time.monotonic() < end:
                state.push(pushed[0] + 1)
                pushed[0] += 1
        finally:
            done.set()
        assert all(reader.result(LIMIT) for reader in readers)
    assert part.latest().value == pushed[0]


def test_a_function_that_raises_gives_an_empty_reading(
    clock: ManualClock, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="aloy.polling")
    state = Source(lambda: {"charge": 1}, interval=1.0)
    charge = derive(lambda message: message["charge"], state, name="charge")
    double = derive(lambda charge: 2 * charge, charge, name="double")
    with Poller(state, clock=clock):
        clock.advance(0)
        assert double.latest().value == 2
        for _ in range(3):
            state.push({"speed": 1})
            reading = charge.latest()
            # The value from before is no longer there.
            assert reading.status == "empty"
            assert isinstance(reading.error, KeyError)
            assert charge.latest().error is reading.error
        with pytest.raises(EmptyReadingError, match="of source 'charge' raised") as no:
            assert reading.value
        assert no.value.__cause__ is reading.error
        # So is what is computed from it.
        assert double.latest().error is reading.error
        with pytest.raises(EmptyReadingError, match=r"'double' is computed.*'charge'"):
            assert double.latest().value
        # Its input is well.
        assert state.latest().error is None
        clock.advance(1.0)
        assert double.latest().value == 2
    assert [(each.levelname, each.getMessage()) for each in caplog.records] == [
        ("WARNING", "source 'charge' has started to fail: KeyError('charge')"),
        ("INFO", "source 'charge' has recovered"),
    ]


def test_a_log_handler_that_raises_fails_no_read() -> None:
    class Broken(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            raise OSError("the disk is full")

    handler = Broken()
    logger = logging.getLogger("aloy.polling")
    logger.addHandler(handler)
    try:
        reading = derive(lambda value: 1 // value, pushed(0)).latest()
        assert isinstance(reading.error, ZeroDivisionError)
    finally:
        logger.removeHandler(handler)


def test_ctrl_c_in_a_function_is_not_kept() -> None:
    hits = [KeyboardInterrupt()]

    def interrupted(value: int) -> int:
        if hits:
            raise hits.pop()
        return value

    part = derive(interrupted, pushed(5))
    with pytest.raises(KeyboardInterrupt):
        part.latest()
    assert part.latest().value == 5


def test_what_is_no_value_is_an_error(clock: ManualClock) -> None:
    async def later(value: int) -> int:
        return value

    coroutine = later(1)
    reading = derive(lambda _: coroutine, pushed(1)).latest()
    assert isinstance(reading.error, TypeError)
    assert "returned an awaitable" in str(reading.error)
    assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED
    reading = derive(lambda value: Fetched(value, age=1.0), pushed(1)).latest()
    assert isinstance(reading.error, TypeError)
    assert "returned a Fetched" in str(reading.error)
    # None is a value like any other.
    assert derive(lambda _: None, pushed(1)).latest().value is None


def test_parts_of_one_message_are_never_mixed_with_the_next() -> None:
    state: Source[tuple[int, int]] = Source(name="state")
    left = derive(lambda message: message[0], state)
    right = derive(lambda message: message[1], state)
    both = derive(lambda *parts: parts, left, right, state)
    state.push((0, 0))
    done = threading.Event()

    def read() -> int:
        reads = 0
        while not done.is_set():
            one, other, message = both.latest().value
            assert one == other == message[0]
            reads += 1
        return reads

    with ThreadPoolExecutor(3) as pool:
        readers = [pool.submit(read) for _ in range(3)]
        try:
            end, count = time.monotonic() + 0.5, 0
            while time.monotonic() < end:
                count += 1
                state.push((count, count))
        finally:
            done.set()
        assert all(reader.result(LIMIT) for reader in readers)


@four_ways
async def test_get_fetches_the_inputs_that_are_too_old_and_waits_once(
    world: World,
) -> None:
    a, b = world.upstream(takes=2.0), world.upstream(takes=3.0)
    c = world.upstream()
    sources = [Source(each, interval=100.0) for each in (a, b, c)]
    total = derive(lambda *values: sum(values), *sources)
    async with world.polling(*sources):
        await world.advance(10.0)
        assert total.latest().value == 3
        # What is recent enough needs no fetch.
        assert (await world.call(total, "get")).age == 10.0
        assert (await world.call(total, "get", max_age=10.0)).age == 10.0
        sources[2].push(5)
        # The third is new, and the others are fetched at once.
        asked = world.begin(total, "get", max_age=1.0)
        await world.heard(sources[0], 1)
        await world.heard(sources[1], 1)
        await world.advance(2.9)
        assert not asked.done()
        await world.advance(0.1)
        reading = await world.result(asked)
        assert (reading.value, reading.age) == (2 + 2 + 5, 3.0)
        assert a.calls[1:] == b.calls[1:] == [10.0]
        assert len(c.calls) == 1
        assert not any(source._ears for source in sources)


@four_ways
async def test_refresh_fetches_every_input_and_waits_once(world: World) -> None:
    a, b = world.upstream(takes=1.0), world.upstream(takes=4.0)
    first, second = Source(a, interval=100.0), Source(b, interval=100.0)
    setting = pushed(100)
    inner = derive(add, first, setting)
    total = derive(add, inner, second)
    async with world.polling(first, second):
        await world.advance(10.0)
        asked = world.begin(total, "refresh")
        await world.heard(first, 1)
        await world.heard(second, 1)
        await world.advance(3.9)
        assert not asked.done()
        await world.advance(0.1)
        assert (await world.result(asked)).value == 2 + 2 + 100
        # The timeout is for all of them.
        asked = world.begin(total, "refresh", timeout=2.0)
        await world.heard(first, 1)
        await world.heard(second, 1)
        await world.advance(2.0)
        reading = await world.result(asked)
        assert (reading.value, reading.age) == (3 + 2 + 100, pytest.approx(2.0))
        await world.advance(2.0)
        assert total.latest().value == 3 + 3 + 100
        # It asks, and does not wait.
        before = len(a.calls), len(b.calls)
        assert (await world.call(total, "refresh", timeout=0)).value == 106
        await world.advance(4.0)
        assert (len(a.calls), len(b.calls)) == (before[0] + 1, before[1] + 1)


@pytest.mark.parametrize("call", ["get", "refresh"])
def test_the_inputs_are_fetched_at_the_same_time(call: str) -> None:
    both = threading.Barrier(2)

    def fetch() -> int:
        # Neither ends before the other has begun.
        both.wait(LIMIT)
        return 1

    a, b = Source(fetch, interval=100.0), Source(fetch, interval=100.0)
    total = derive(add, a, b)
    with Poller(a, b) as poller:
        assert poller.wait_until_ready(timeout=LIMIT)
        settings = {"max_age": 0.0} if call == "get" else {}
        reading = getattr(total, call)(timeout=LIMIT, **settings)
        assert reading.value == 2
        assert reading.error is None
        assert a._held.number == b._held.number == 2


@pytest.mark.parametrize("call", ["get", "refresh"])
def test_a_call_does_not_wait_for_what_cannot_come(
    call: str, clock: ManualClock
) -> None:
    fast, stopped = Source(lambda: 1, interval=10.0), Source(lambda: 2, interval=10.0)
    # Nobody runs these, so nothing is to be fetched.
    total = derive(add, fast, stopped)
    assert getattr(total, call)() == Reading()
    with Poller(stopped, clock=clock):
        clock.advance(0)
    with Poller(fast, clock=clock):
        clock.advance(25.0)
        reading = getattr(total, call)()
        assert (reading.value, reading.age) == (3, 25.0)
        assert fast.latest().age == (5.0 if call == "get" else 0.0)


def test_get_does_not_fetch_again_for_a_function_that_raises(
    clock: ManualClock,
) -> None:
    counts = Counted(lambda: 0)
    state = Source(counts, interval=10.0)
    part = derive(lambda value: 1 // value, state)
    with Poller(state, clock=clock):
        clock.advance(1.0)
        for _ in range(3):
            assert isinstance(part.get().error, ZeroDivisionError)
            assert isinstance(part.get(max_age=5.0).error, ZeroDivisionError)
        assert counts.calls == 1
        part.get(max_age=0.5)
        assert counts.calls == 2


def test_a_fetch_that_asks_for_what_is_computed_from_it_is_told(
    clock: ManualClock,
) -> None:
    parts: list[Source[int]] = []
    state = Source(lambda: parts[0].refresh().value, interval=10.0, name="state")
    parts.append(derive(lambda count: count, state, name="part"))
    with Poller(state, clock=clock):
        clock.advance(0)
        assert str(state.latest().error) == (
            "the fetch of source 'state' called refresh on source 'part', which is "
            "computed from that, and would wait for itself to end. Read the last "
            "value with source.latest()"
        )


def test_it_is_read_with_no_poller() -> None:
    a, b = pushed(1, name="a"), pushed(2, name="b")
    total = derive(add, a, b)
    assert total.latest().value == total.get().value == total.refresh().value == 3
    a.push(5)
    assert total.latest().value == 7
    assert total.wait_for(lambda value: value == 7, timeout=0).value == 7


def test_blocking_calls_are_refused_on_an_event_loop() -> None:
    total = derive(add, pushed(1), pushed(2))

    async def main() -> None:
        with pytest.raises(RuntimeError, match="get_async"):
            total.get()
        assert (await total.get_async()).value == 3
        assert (await total.refresh_async()).value == 3

    asyncio.run(main())


def test_its_health_is_that_of_the_input_that_does_worst(clock: ManualClock) -> None:
    fails: dict[str, int] = {}

    def fetch(name: str) -> int:
        if fails.get(name, 0) > 0:
            fails[name] -= 1
            raise ConnectionError(name)
        return 1

    a = Source(partial(fetch, "a"), interval=1.0, name="a")
    b = Source(partial(fetch, "b"), interval=1.0, name="b", idle_timeout=3.5)
    setting = pushed(1)
    total = derive(lambda *values: sum(values), a, b, setting)
    assert total.health().state == "stopped"
    with Poller(a, b, clock=clock):
        assert total.health().state == "starting"
        clock.advance(0)
        # One that is only pushed to needs no poller.
        assert setting.health().state == "stopped"
        assert total.health().state == "ok"
        fails.update(a=1, b=3)
        clock.advance(1.0)
        assert total.health() == a.health()
        clock.advance(1.0)
        assert total.health() == b.health() != a.health()
        assert total.health().consecutive_failures == 2
        # Of two that fail, it is the one that has failed more often.
        fails.update(a=1)
        clock.advance(1.0)
        assert a.health().state == b.health().state == "failing"
        assert total.health() == b.health() != a.health()
        # Asking is no read of anything, and so one falls asleep.
        clock.advance(2.0)
        assert total.health() == b.health()
        assert total.health().state == "idle"
    assert derive(lambda value: value, setting).health().state == "stopped"


def test_a_read_keeps_the_inputs_awake(clock: ManualClock) -> None:
    sources = [
        Source(lambda: time_of(clock), interval=1.0, idle_timeout=3.0) for _ in "ab"
    ]
    inner = derive(lambda value: value, sources[0])
    total = derive(max, inner, sources[1])
    with Poller(*sources, clock=clock):
        for _ in range(10):
            clock.advance(2.0)
            total.latest()
        assert all(source.latest().age == 0.0 for source in sources)
        clock.advance(20.0)
        assert all(source._asleep for source in sources)
        repr(total)
        assert all(source._asleep for source in sources)
        # The read wakes both, and a second has what they fetch.
        assert total.latest().age == 18.0
        assert total.get().age == 0.0


def test_a_push_to_one_is_refused() -> None:
    a, b = pushed(1, name="a"), pushed(2, name="b")
    total = derive(add, derive(lambda value: value, a), b, name="total")
    with pytest.raises(TypeError) as caught:
        total.push(5)
    assert str(caught.value) == (
        "source 'total' is computed, so it cannot be pushed to. Push to what it is "
        "computed from: 'a', 'b'"
    )


def test_a_poller_refuses_one() -> None:
    state = pushed(1, name="state")
    part = derive(lambda value: value, state, name="part")
    with pytest.raises(TypeError) as caught:
        Poller(state, part)
    assert str(caught.value) == (
        "source 'part' is computed, and a Poller runs what is fetched or pushed. Give "
        "it what that is computed from: 'state'"
    )
    with pytest.raises(TypeError, match="'part' is computed"):
        Poller(state).add(part)


def test_what_cannot_be_derived_is_refused() -> None:
    source = pushed(1)
    wrong: Any = derive

    async def later(value: int) -> int:
        return value

    with pytest.raises(TypeError, match="function must be a function"):
        wrong(source, source)
    with pytest.raises(TypeError, match="needs the sources"):
        wrong(add)
    with pytest.raises(TypeError, match=r"was given 5\. Pass the source and not"):
        wrong(add, source, 5)
    with pytest.raises(TypeError, match="'later' is an async function"):
        derive(later, source)
    with pytest.raises(TypeError, match="'add' cannot take the values of 1 source: "):
        wrong(add, source)
    with pytest.raises(TypeError, match="cannot take the values of 3 sources: too"):
        wrong(add, source, source, source)
    # What has no signature to look at is called with what there is.
    assert derive(max, source, pushed(2)).latest().value == 2


def test_a_function_is_checked_as_it_will_be_called() -> None:
    def takes_two(function: Callable[[int, int], int]) -> Callable[[int], int]:
        @functools.wraps(function)
        def wrapper(value: int) -> int:
            return function(value, 10)

        return wrapper

    @takes_two
    def scale(value: int, factor: int) -> int:
        return value * factor

    assert derive(scale, pushed(3)).latest().value == 30
    wrong: Any = derive
    with pytest.raises(TypeError, match="'scale' cannot take the values of 2 sources"):
        wrong(scale, pushed(3), pushed(4))


def test_a_function_can_be_annotated_with_what_only_a_checker_knows() -> None:
    # As a module has it with no `from __future__ import annotations`.
    names: dict[str, Any] = {}
    exec("def half(value: 'Level') -> 'Level': return value / 2", names)
    lazy = "def double(value: Level) -> Level: return value * 2"
    if sys.version_info >= (3, 14):
        exec(lazy, names)
        assert derive(names["double"], pushed(3)).latest().value == 6
        with pytest.raises(TypeError, match="cannot take the values of 2 sources"):
            derive(names["double"], pushed(3), pushed(4))
    assert derive(names["half"], pushed(3)).latest().value == 1.5


def test_what_is_used_twice_is_computed_once_for_a_read() -> None:
    def combined(self: Any, *args: Any) -> Reading[Any]:
        nonlocal count
        count += 1
        return real(self, *args)

    total = derive(add, pushed(1), pushed(0))
    # By each of its paths, the last would take a billion steps.
    for _ in range(30):
        total = derive(add, total, total)
    count = 0
    real = type(total)._combine  # type: ignore[attr-defined]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(total), "_combine", combined)
        assert total.latest().value == 2**30
    assert count == 31


def test_a_long_chain_is_read_without_recursion() -> None:
    last: Source[int] = pushed(0)
    for _ in range(1500):
        last = derive(lambda value: value + 1, last)
    assert last.latest().value == 1500


def test_it_says_what_it_is_without_a_call_of_its_function() -> None:
    function = Counted(add)
    a, b = pushed(1, name="a"), pushed(2, name="b")
    total = derive(function, a, b)
    assert repr(total) == "<Source 'Counted', computed from 'a', 'b'>"
    assert function.calls == 0
    assert isinstance(total, Source)
    assert derive(add, a, b).name == "add"
    assert derive(partial(add, 1), a).name == "add"
    assert derive(add, a, b, name="total").name == "total"
    for copied in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError, match="cannot be pickled or copied"):
            copied(total)


def test_an_input_does_not_keep_what_is_derived_from_it() -> None:
    state = pushed(1)
    part = derive(lambda value: value, state)
    assert part.latest().value == 1
    gone = weakref.ref(part)
    del part
    gc.collect()
    assert gone() is None
    assert state._ears == {}


def test_a_function_may_take_a_lock_that_a_reader_holds() -> None:
    """Nothing of the package's is held as it runs, or this would hang."""
    lock = threading.Lock()
    state = pushed(1)
    entered = threading.Event()
    calls: list[int] = []

    def guarded(value: int) -> int:
        calls.append(value)
        if threading.current_thread() is not reader:
            return value
        entered.set()
        with lock:
            return value

    part = derive(guarded, state)
    reader = threading.Thread(target=part.latest, daemon=True)
    with lock:
        reader.start()
        assert entered.wait(LIMIT)
        # The other thread is in the function, and waits for the lock.
        assert part.latest().value == 1
        state.push(2)
        assert part.latest().value == 2
    reader.join(LIMIT)
    assert not reader.is_alive()
    # What it computed is from before, and replaces nothing.
    assert part.latest().value == 2
    assert calls == [1, 1, 2]


def test_two_threads_that_compute_at_once_get_one_object() -> None:
    entered, go_on = threading.Event(), threading.Event()

    def slow(value: int) -> list[int]:
        if threading.current_thread() is not threading.main_thread():
            entered.set()
            assert go_on.wait(LIMIT)
        return [value]

    part = derive(slow, pushed(1))
    with ThreadPoolExecutor(1) as pool:
        other = pool.submit(part.latest)
        assert entered.wait(LIMIT)
        value = part.latest().value
        go_on.set()
        assert other.result(LIMIT).value is value


def test_a_function_that_reads_its_own_source_is_an_error_and_no_hang() -> None:
    parts: list[Source[int]] = []

    def circular(value: int) -> int:
        return parts[0].latest().value + value

    parts.append(derive(circular, pushed(1)))
    error = parts[0].latest().error
    assert isinstance(error, RecursionError | EmptyReadingError)


def test_what_is_due_on_another_clock_is_found_on_that_of_the_poller(
    clock: ManualClock,
) -> None:
    # Far from that of the system, by which the first input goes.
    clock.advance(1e8)
    setting = pushed(1, fresh_for=100.0)
    state = pushed(2, fresh_for=200.0)
    both = derive(add, setting, state)
    with Poller(state, clock=clock):
        due = both._changes_at(both._holds(), "fresh")
        assert due is not None
        assert due / 1e9 - 1e8 == pytest.approx(100.0, abs=LIMIT)


Step = tuple[str, int]


@given(
    steps=st.lists(
        st.one_of(
            st.tuples(st.just("advance"), st.integers(0, 4)),
            st.tuples(st.just("fails"), st.integers(0, 1)),
            st.tuples(st.just("push a"), st.integers(0, 6)),
            st.tuples(st.just("push b"), st.integers(0, 6)),
            st.tuples(st.just("read"), st.integers(0, 0)),
        ),
        max_size=25,
    )
)
@settings(deadline=None, max_examples=200)
def test_a_reading_is_what_its_inputs_say(steps: list[Step]) -> None:
    clock = ManualClock()
    fails = False

    def fetch() -> int:
        if fails:
            raise ConnectionError("no route")
        return int(time_of(clock))

    a = Source(fetch, interval=3.0, fresh_for=4.0, expires_after=9.0)
    b: Source[int] = Source(fresh_for=5.0, expires_after=11.0)

    def ratio(a: int, b: int) -> float:
        return a / b

    def both(ratio: float, a: int) -> tuple[float, int]:
        if a % 5 == 0:
            raise ValueError(a)
        return ratio, a

    inner = derive(ratio, a, b)
    outer = derive(both, inner, a)

    def expected(
        function: Callable[..., Any], parts: list[Reading[Any]]
    ) -> tuple[Any, ...]:
        """The value, age, status and error, worked out from the definition."""
        empty = [part for part in parts if part.status == "empty"]
        for part in [*empty, *parts]:
            if part.error is not None:
                error: Any = part.error
                break
        else:
            error = None
        if empty:
            return None, None, "empty", error
        try:
            value = function(*[part.value for part in parts])
        except Exception as raised:
            return None, None, "empty", raised
        stale = any(part.status == "stale" for part in parts)
        age = max(part.age for part in parts)
        return value, age, "stale" if stale else "fresh", error

    def told(reading: Reading[Any]) -> tuple[Any, ...]:
        if reading.status == "empty":
            return None, None, "empty", reading.error
        return reading.value, reading.age, reading.status, reading.error

    with Poller(a, b, clock=clock):
        for step, amount in [*steps, ("read", 0)]:
            if step == "advance":
                clock.advance(float(amount))
            elif step == "fails":
                fails = bool(amount)
            elif step == "push a":
                a.push(amount, age=1.0)
            elif step == "push b":
                b.push(amount)
            else:
                readings = a.latest(), b.latest()
                first = inner.latest()
                second = outer.latest()
                for got, want in (
                    (first, expected(ratio, list(readings))),
                    (second, expected(both, [first, readings[0]])),
                ):
                    *rest, error = told(got)
                    *wanted, reason = want
                    assert rest == wanted
                    assert repr(error) == repr(reason)
                    assert (error is None) == (reason is None)
