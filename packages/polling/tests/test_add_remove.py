"""Adding sources to a poller, and removing them, as it runs."""

import asyncio
import gc
import random
import threading
import time
import weakref
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import ManualClock, Poller, Reading, Source, _callbacks
from aloy.polling._callbacks import Caller
from aloy.polling._clock import REAL_CLOCK
from aloy.polling._source import Held

from .worlds import HOUR, LIMIT, World, four_ways, wait_until


@four_ways
async def test_a_source_is_polled_from_when_it_is_added(world: World) -> None:
    first, second = world.upstream(), world.upstream()
    old, new = Source(first, interval=10.0), Source(second, interval=3.0)
    async with world.polling(old) as poller:
        await world.advance(5.0)
        poller.add(new)
        await world.advance(0)
        assert new.latest().value == 1
        await world.advance(7.0)
    assert first.calls == [0.0, 10.0]
    assert second.calls == [5.0, 8.0, 11.0]


@four_ways
async def test_any_kind_of_source_can_be_added(world: World) -> None:
    async def later() -> int:
        await world.clock.sleep_async(1.0)
        return 1

    def now() -> int:
        world.clock.sleep(1.0)
        return 2

    # What fetches one kind starts with the first of that kind.
    awaited: Source[int] = Source(later, interval=5.0)
    blocking = Source(now, interval=5.0)
    pushed: Source[int] = Source()
    async with world.polling() as poller:
        for source in (awaited, blocking, pushed):
            poller.add(source)
            assert source._poller is poller
        await world.advance(1.0)
        assert (awaited.latest().value, blocking.latest().value) == (1, 2)
        pushed.push(3)
        assert (await world.call(pushed, "get")).value == 3
        assert repr(poller) == "<Poller of 3 sources, running>"
        for source in (awaited, blocking, pushed):
            poller.remove(source)
            assert source._poller is None
        assert repr(poller) == "<Poller of 0 sources, running>"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("on_loop", [False, True])
def test_a_source_can_be_added_in_real_time(on_loop: bool, is_async: bool) -> None:
    async def later() -> int:
        return 1

    async def main() -> None:
        async with Poller() as poller:
            source: Source[int] = Source(later if is_async else lambda: 1, interval=1.0)
            # From another thread, which is not that of the event loop.
            await asyncio.to_thread(poller.add, source)
            assert await poller.wait_until_ready_async(LIMIT)

    if on_loop:
        asyncio.run(main())
        return
    source: Source[int] = Source(later if is_async else lambda: 1, interval=1.0)
    with Poller() as poller:
        poller.add(source)
        assert poller.wait_until_ready(LIMIT)


@four_ways
async def test_a_source_that_is_removed_is_not_polled(world: World) -> None:
    upstream, other = world.upstream(), world.upstream()
    source, kept = Source(upstream, interval=2.0), Source(other, interval=2.0)
    async with world.polling(source, kept) as poller:
        await world.advance(3.0)
        poller.remove(source)
        await world.advance(5.0)
        assert upstream.calls == [0.0, 2.0]
        assert other.calls == [0.0, 2.0, 4.0, 6.0, 8.0]
        # It still says what it held, and that nothing runs it.
        assert (source.latest().value, source.latest().age) == (2, 6.0)
        assert (await world.call(source, "get")).age == 6.0
        # Another poller, or this one again, can run it at once.
        async with world.polling(source):
            await world.advance(0)
        poller.add(source)
        await world.advance(0)
        assert upstream.calls == [0.0, 2.0, 8.0, 8.0]


@four_ways
async def test_a_stopped_poller_runs_what_it_has_when_it_starts(world: World) -> None:
    fetches = [world.upstream() for _ in range(3)]
    first, second, third = (Source(fetch, interval=1.0) for fetch in fetches)
    poller = Poller(first, second, clock=world.clock)
    poller.remove(first)
    poller.add(third)
    # It has not begun, so another can run them.
    async with world.polling(third):
        pass
    async with world.running(poller):
        await world.advance(0)
        poller.remove(second)
    poller.add(first)
    async with world.running(poller):
        await world.advance(0)
    assert [len(fetch.calls) for fetch in fetches] == [1, 1, 2]


@four_ways
async def test_adding_a_source_twice_does_nothing(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=1.0)
    async with world.polling(source, source) as poller:
        await world.advance(0.5)
        poller.add(source)
        await world.advance(0)
        assert upstream.calls == [0.0]
        assert repr(poller) == "<Poller of 1 source, running>"
        poller.remove(source)
        await world.advance(5.0)
    assert upstream.calls == [0.0]


@four_ways
async def test_a_source_of_another_poller_is_not_added(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=1.0, name="taken")
    async with world.polling() as poller:
        async with world.polling(source):
            with pytest.raises(RuntimeError, match="'taken' is run by another poller"):
                poller.add(source)
            with pytest.raises(KeyError, match="no source 'taken' to remove"):
                poller.remove(source)
            # The other still runs it.
            await world.advance(1.0)
        assert upstream.calls == [0.0, 1.0]
        poller.add(source)
        await world.advance(0)
        assert upstream.calls == [0.0, 1.0, 1.0]


def test_what_is_not_a_source_of_the_poller_is_refused() -> None:
    poller = Poller()
    with pytest.raises(TypeError, match=r"Wrap a fetch function as Source\("):
        poller.add(time.time)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"Wrap a fetch function as Source\("):
        poller.remove("battery")  # type: ignore[arg-type]
    with pytest.raises(KeyError, match=r"was made with or given by poller.add\("):
        poller.remove(Source(time.time, interval=1.0))


@four_ways
async def test_removing_a_source_releases_the_calls_that_wait(world: World) -> None:
    source = Source(world.upstream(takes=5.0), interval=10.0, name="gone")
    async with world.polling(source) as poller:
        await world.advance(1.0)
        begun = [
            world.begin(source, "get"),
            world.begin(source, "refresh", timeout=HOUR),
            world.begin(source, "wait_for", bool, timeout=None),
        ]
        await world.heard(source, 3)
        poller.remove(source)
        for call in begun[:2]:
            assert (await world.result(call)).status == "empty"
        with pytest.raises(TimeoutError, match="'gone' satisfied the predicate"):
            await world.result(begun[2])


def test_removing_a_source_ends_its_updates() -> None:
    clock = ManualClock()
    source: Source[int] = Source()

    async def main() -> list[int]:
        async with Poller(source, clock=clock) as poller:
            readings = source.updates()
            source.push(1)
            first = await anext(readings)
            waiting = asyncio.create_task(anext(readings, None))
            await clock.advance_async(1.0)
            poller.remove(source)
            assert await waiting is None
            poller.add(source)
            source.push(2)
            # That one is over, and a new one begins from what is held.
            return [first.value, *[each.value async for each in readings]]

    assert asyncio.run(main()) == [1]


@four_ways
async def test_readiness_is_that_of_the_sources_the_poller_has(world: World) -> None:
    slow = Source(world.upstream(takes=3.0), interval=10.0)
    never: Source[int] = Source()
    async with world.polling(slow, never) as poller:
        begun = world.begin(poller, "wait_until_ready", LIMIT)
        await world.heard(never, 1)
        await world.advance(1.0)
        poller.remove(never)
        # One that is added now is not waited for.
        late: Source[int] = Source()
        poller.add(late)
        await world.advance(1.0)
        assert not begun.done()
        await world.advance(1.0)
        assert await world.result(begun)
        # A new call does wait for it, until it is removed.
        begun = world.begin(poller, "wait_until_ready", LIMIT)
        await world.heard(late, 1)
        poller.remove(late)
        assert await world.result(begun)


@four_ways
async def test_what_comes_of_a_removed_fetch_is_ignored(world: World) -> None:
    ended: list[str] = []

    async def later() -> int:
        try:
            await world.clock.sleep_async(5.0)
        finally:
            ended.append("cancelled")
        return 1

    def now() -> int:
        world.clock.sleep(5.0)
        ended.append("ended")
        return 1

    source: Source[int] = Source(later if world.is_async else now, interval=10.0)
    async with world.polling(source) as poller:
        await world.advance(1.0)
        poller.remove(source)
        await world.advance(0)
        # An async fetch is cancelled, and a blocking one runs on.
        assert ended == (["cancelled"] if world.is_async else [])
        await world.advance(10.0)
        assert ended == ["cancelled" if world.is_async else "ended"]
        assert source.latest().status == "empty"
        assert source.latest().error is None


@four_ways
async def test_one_fetch_is_in_flight_however_often_a_source_moves(
    world: World,
) -> None:
    spans: list[tuple[float, float]] = []

    def note(began: int) -> int:
        spans.append((began / 1e9, world.clock._hand.now() / 1e9))
        return len(spans)

    async def later() -> int:
        began = world.clock._hand.now()
        try:
            await world.clock.sleep_async(5.0)
        except asyncio.CancelledError:
            # One that takes its time to clean up.
            await world.clock.sleep_async(2.0)
        return note(began)

    def now() -> int:
        began = world.clock._hand.now()
        world.clock.sleep(5.0)
        return note(began)

    source: Source[int] = Source(later if world.is_async else now, interval=6.0)
    async with world.polling(source) as poller, world.polling() as other:
        await world.advance(1.0)
        poller.remove(source)
        other.add(source)
        await world.advance(0.5)
        other.remove(source)
        poller.add(source)
        poller.remove(source)
        poller.add(source)
        begun = world.begin(source, "get")
        await world.heard(source, 1)
        assert not spans
        await world.advance(20.0)
        # The first fetch ended after 5 s, or once it was cancelled. The next
        # began then, and later ones kept that rate.
        first = 3.0 if world.is_async else 5.0
        assert spans[0] == (0.0, first)
        assert spans[1:3] == [(first, first + 5.0), (first + 6.0, first + 11.0)]
        assert (await world.result(begun)).value == 2


@four_ways
async def test_fetches_and_callbacks_can_add_and_remove(world: World) -> None:
    poller = Poller(clock=world.clock)
    log: list[str] = []

    def look() -> int:
        # What is found is polled, and this source not again.
        poller.add(found)
        poller.remove(finder)
        log.append("found")
        return 1

    def hear(reading: Reading[int]) -> None:
        log.append(f"heard {reading.value}")
        if reading.value == 2:
            poller.remove(found)
            poller.add(finder)

    finder = Source(world.fetch(look), interval=1.0)
    upstream = world.upstream()
    found = Source(upstream, interval=1.0)
    found.subscribe(hear)
    poller.add(finder)
    async with world.running(poller):
        await world.advance(1.5)
    assert log == ["found", "heard 1", "heard 2", "found", "heard 3"]
    assert finder.latest().status == "empty"


@four_ways
async def test_a_callback_hears_what_came_before_the_removal(world: World) -> None:
    source: Source[int] = Source()
    heard: list[int] = []
    source.subscribe(lambda reading: heard.append(reading.value))
    async with world.polling(source) as poller:
        source.push(1)
        source.push(2)
        poller.remove(source)
        source.push(3)
        await world.advance(0)
        assert heard == [1, 2]
        poller.add(source)
        await world.advance(0)
        assert heard == [1, 2, 3]
        poller.remove(source)
        source.push(4)
        async with world.polling(source):
            await world.advance(0)
        assert heard == [1, 2, 3, 4]


@four_ways
async def test_callbacks_keep_their_order_as_a_source_comes_back(world: World) -> None:
    source: Source[int] = Source()
    other: Source[int] = Source()
    heard: list[int] = []
    for each in (source, other):
        each.subscribe(lambda reading: heard.append(reading.value))
    async with world.polling(source, other) as poller:
        for value in range(4):
            (other if value % 2 else source).push(value)
        poller.remove(source)
        poller.add(source)
        await world.advance(0)
        assert heard == [0, 1, 2, 3]
        source.push(4)
        poller.remove(source)
        poller.add(source)
        poller.remove(source)
        # No poller runs it as this comes, so it waits for the next.
        source.push(5)
        await world.advance(0)
        assert heard == [0, 1, 2, 3, 4]


class Stepped(Caller):
    """Calls back when a test says so, and not on a thread or an event loop."""

    def _begin_call(self) -> None:
        pass

    def _begin_watch(self) -> None:
        pass


KEYS = st.integers(0, 1)


@settings(max_examples=400, deadline=None)
@given(
    st.lists(
        st.one_of(
            st.tuples(st.just("push"), KEYS, st.just(0)),
            st.tuples(st.just("take"), KEYS, KEYS),
            st.tuples(st.just("drop"), KEYS, st.just(0)),
            st.tuples(st.just("call"), KEYS, st.just(0)),
            st.tuples(st.just("return"), st.just(0), st.just(0)),
        ),
        max_size=60,
    )
)
def test_the_callbacks_of_sources_that_move_match_a_model(
    steps: list[tuple[str, int, int]],
) -> None:
    sources: list[Source[int]] = [Source() for _ in range(2)]
    callers = [Stepped(REAL_CLOCK) for _ in range(2)]
    # For each source: what waits, up to where its last caller is to call, and
    # which caller that is. The values count up, in the order they are pushed.
    waiting: list[list[int]] = [[] for _ in sources]
    told = [-1] * 2
    last = [-1] * 2
    pushed = 0
    # The callers that are calling, and the sources whose callback that runs.
    calling: list[int] = []
    running: list[int] = []
    expected: int | None = None
    # A callback cannot raise what a test sees, so it notes what is wrong.
    wrong: list[object] = []
    left = iter(steps)

    def hear(key: int, value: int) -> None:
        nonlocal expected
        if value != expected or key in running:
            wrong.append((key, value, expected, list(running)))
        expected = None
        waiting[key].remove(value)
        running.append(key)
        # The callback does what comes next, up to where it is to return.
        for step in left:
            if step[0] == "return":
                break
            do(*step)
        running.remove(key)

    def call(caller: int) -> None:
        nonlocal expected
        ready = [
            waiting[key][0]
            for key in range(2)
            if last[key] == caller and key not in running
            if waiting[key] and waiting[key][0] <= told[key]
        ]
        expected = min(ready, default=None)
        is_one = expected is not None
        calling.append(caller)
        # A turn that is void calls nothing, and the next is taken.
        while callers[caller].waiting and (expected is not None) == is_one:
            callers[caller].call_next()
        if expected is not None:
            wrong.append(("not called", expected))
            expected = None
        calling.remove(caller)

    def do(what: str, key: int, caller: int) -> None:
        nonlocal pushed
        source = sources[key]
        if what == "push":
            waiting[key].append(pushed)
            if source._caller is not None:
                told[key] = pushed
            source.push(pushed)
            pushed += 1
        elif what == "take":
            source._detach()
            source._attach(callers[caller])
            last[key] = caller
            told[key] = max([told[key], *waiting[key]])
        elif what == "drop":
            source._detach()
        elif what == "call" and key not in calling:
            call(key)

    for key, source in enumerate(sources):
        source.subscribe(lambda reading, key=key: hear(key, reading.value))
        do("take", key, 0)
    for step in left:
        do(*step)
    for key in range(2):
        do("take", key, 0)
    while any(waiting) and not wrong:
        do("call", 0, 0)
    assert not wrong


def test_what_comes_while_no_poller_runs_waits_though_more_is_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_callbacks, "BACKLOG", 2)
    source: Source[int] = Source()
    heard: list[int] = []
    source.subscribe(lambda reading: heard.append(reading.value))
    caller = Stepped(REAL_CLOCK)
    source._attach(caller)
    source.push(0)
    source._detach()
    for value in (1, 2):
        source.push(value)
    # The one that this turn was for is lost.
    caller.call_next()
    assert heard == []
    source._attach(caller)
    while caller.waiting:
        caller.call_next()
    assert heard == [1, 2]


def test_a_poller_that_has_stopped_calls_nothing_back() -> None:
    source: Source[int] = Source()
    begun, go = threading.Event(), threading.Event()
    heard: list[int] = []

    def hear(reading: Reading[int]) -> None:
        heard.append(reading.value)
        begun.set()
        assert go.wait(LIMIT)

    source.subscribe(hear)
    with Poller(source) as first:
        source.push(0)
        assert begun.wait(LIMIT)
        first.remove(source)
        with Poller(source) as second:
            source.push(1)
            kept = second._caller
        # The second could not call back while the first did.
        go.set()
    time.sleep(0.02)
    assert kept is not None
    assert heard == [0]
    with Poller(source):
        pass
    assert heard == [0, 1]


def test_a_callback_is_called_once_at_a_time_by_all_the_pollers_it_has() -> None:
    source: Source[int] = Source()
    heard: list[int] = []
    begun, go = threading.Event(), threading.Event()

    def hear(reading: Reading[int]) -> None:
        heard.append(reading.value)
        if reading.value == 0:
            begun.set()
            assert go.wait(LIMIT)
        heard.append(reading.value)

    subscription = source.subscribe(hear)
    with Poller(source) as first, Poller() as second:
        for value in range(4):
            source.push(value)
        assert begun.wait(LIMIT)
        first.remove(source)
        second.add(source)
        source.push(4)
        time.sleep(0.02)
        assert heard == [0]
        go.set()
        wait_until(lambda: len(heard) == 10)
        assert heard == [value for value in range(5) for _ in range(2)]
        # The second goes on, now that the first is done.
        source.push(5)
        wait_until(lambda: len(heard) == 12)
        subscription.close()


def test_a_poller_leaves_the_callbacks_of_what_has_moved_on_to_the_next() -> None:
    source: Source[int] = Source()
    other: Source[int] = Source()
    first_goes, second_goes = threading.Event(), threading.Event()
    waiting = threading.Event()
    heard: list[int] = []

    def hold_up(_: Reading[int]) -> None:
        waiting.set()
        assert first_goes.wait(LIMIT)

    def hear(reading: Reading[int]) -> None:
        heard.append(reading.value)
        assert second_goes.wait(LIMIT)
        heard.append(reading.value)

    other.subscribe(hold_up)
    source.subscribe(hear)
    with Poller() as second:
        with Poller(source, other) as first:
            other.push(0)
            assert waiting.wait(LIMIT)
            for value in range(3):
                source.push(value)
            first.remove(source)
            second.add(source)
            wait_until(lambda: heard == [0])
            first_goes.set()
        # The first has stopped, so it has made each call that it would.
        assert heard == [0]
        second_goes.set()
        wait_until(lambda: heard == [0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_a_callback_can_change_a_poller_that_stops(program: str) -> None:
    world = World(program, "def")
    kept, gone = Source(world.upstream(), interval=1.0), Source(int, interval=1.0)
    poller = Poller(kept, gone, clock=world.clock)
    added: Source[int] = Source()

    def hear(_: Reading[int]) -> None:
        wait_until(lambda: not poller._taking)
        poller.remove(gone)
        poller.add(added)
        with pytest.raises(RuntimeError, match="run by another poller"):
            Poller(gone, clock=world.clock).__enter__()

    async def test() -> None:
        async with world.running(poller):
            await world.advance(0)
            # It is called back as the block ends.
            kept.subscribe(hear)
        assert added._poller is gone._poller is None
        async with world.polling(gone), world.running(poller):
            assert added._poller is kept._poller is poller

    world.run(test())


@four_ways
async def test_a_source_that_was_removed_is_let_go(world: World) -> None:
    source = Source(world.upstream(), interval=1.0, fresh_for=HOUR)
    source.subscribe(lambda _: None)
    async with world.polling() as poller:
        for each in (source, Source[int](fresh_for=HOUR)):
            poller.add(each)
        await world.advance(1.0)
        poller.remove(source)
        await world.advance(1.0)
        gone = weakref.ref(source)
        del source, each
        await world.until(lambda: gc.collect() < 0 or gone() is None)


def test_a_fetch_that_hangs_costs_the_poller_no_thread_it_needs() -> None:
    go = threading.Event()
    try:
        with Poller() as poller:
            for _ in range(5):
                stuck = Source(go.wait, interval=HOUR)
                poller.add(stuck)
                wait_until(lambda stuck=stuck: stuck._running is not None)
                poller.remove(stuck)
            # One that hangs too, and one that it must not hold up.
            hangs = Source(go.wait, interval=HOUR, timeout=0.01)
            poller.add(hangs)
            wait_until(lambda: hangs.latest().error is not None)
            quick = Source(lambda: 1, interval=0.01)
            poller.add(quick)
            wait_until(lambda: quick._held.number > 3)
    finally:
        go.set()


@four_ways
async def test_a_removed_fetch_does_not_outlive_the_poller(world: World) -> None:
    ended: list[str] = []

    def now() -> None:
        try:
            world.clock.sleep(5.0)
        except RuntimeError as error:
            ended.append(str(error))

    source = Source(now, interval=10.0)
    async with world.polling(source) as poller:
        await world.advance(1.0)
        poller.remove(source)
        await world.advance(1.0)
        assert ended == []
    # The clock may never move again.
    await world.until(lambda: ended == ["the poller stopped while this was asleep"])


@four_ways
async def test_a_source_that_comes_back_can_be_asked_for_a_fetch(world: World) -> None:
    upstream = world.upstream(takes=1.0)
    source = Source(upstream, interval=HOUR)
    async with world.polling(source) as poller:
        await world.advance(0.5)
        begun = world.begin(source, "refresh")
        await world.heard(source, 1)
        # It goes with a fetch still to begin, for a call that has returned.
        poller.remove(source)
        await world.result(begun)
        await world.advance(1.0)
        poller.add(source)
        begun = world.begin(source, "refresh")
        # It does so at once, as any call does on this clock.
        await world.until(lambda: len(upstream.calls) == 2)
        await world.advance(1.0)
        assert (await world.result(begun)).value == 2


def test_a_source_that_cannot_be_run_is_not_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def later() -> int:
        return 1

    def fail(_: object) -> None:
        raise RuntimeError("can't start new thread")

    with Poller() as poller:
        for source in (Source(lambda: 1, interval=1.0), Source(later, interval=1.0)):
            with monkeypatch.context() as patch:
                patch.setattr(threading.Thread, "start", fail)
                with pytest.raises(RuntimeError, match="can't start new thread"):
                    poller.add(source)
            assert source._poller is source._fetcher is source._caller is None
            with pytest.raises(KeyError):
                poller.remove(source)
            # Nothing keeps it from being added later.
            poller.add(source)
            assert poller.wait_until_ready(LIMIT)


def test_an_event_loop_that_cannot_be_made_is_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def later() -> int:
        return 1

    def fail() -> None:
        raise OSError("too many open files")

    source = Source(later, interval=1.0)
    with Poller() as poller:
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "new_event_loop", fail)
            with pytest.raises(OSError, match="too many open files"):
                poller.add(source)
        poller.add(source)
        assert poller.wait_until_ready(LIMIT)


def test_a_poller_that_does_not_run_is_not_ready() -> None:
    source = Source(lambda: 1, interval=1.0)
    clock = ManualClock()
    with Poller(source, clock=clock):
        # Another one runs it, and this has nothing to wait for.
        assert not Poller(source).wait_until_ready(None)


def test_values_can_come_while_a_wait_for_all_looks_for_them() -> None:
    sources: list[Source[int]] = [Source() for _ in range(5)]
    looks = 0

    class Late(Held):
        """What a source holds that gets its value just as the wait ends."""

        @property
        def at(self) -> Any:  # type: ignore[override]
            nonlocal looks
            looks += 1
            if looks <= len(sources):
                # The wait begins.
                return None
            source = next(each for each in sources if each._held is self)
            source._held = Held(*self)
            source.push(1)
            return source._held.at

    with Poller(*sources) as poller:
        for source in sources:
            source._held = Late(*source._held)
        assert poller.wait_until_ready(0)


def test_any_number_of_threads_can_add_and_remove() -> None:
    lock = threading.Lock()
    running = dict.fromkeys(range(6), 0)
    most = 0

    def fetching(key: int) -> Any:
        def note(change: int) -> int:
            nonlocal most
            with lock:
                running[key] += change
                most = max(most, running[key])
            return key

        async def later() -> int:
            note(1)
            try:
                await asyncio.sleep(0.0005)
            finally:
                note(-1)
            return key

        def now() -> int:
            note(1)
            time.sleep(0.0005)
            return note(-1)

        return later if key % 2 else now

    # Two fall asleep all the time, and have to be woken.
    sources = [
        Source(
            fetching(key),
            interval=0.001,
            timeout=LIMIT,
            idle_timeout=0.0005 if key > 3 else None,
        )
        for key in running
    ]
    heard: list[list[int]] = [[] for _ in range(4)]
    for source, news in zip(sources, heard, strict=False):
        source.subscribe(lambda reading, news=news: news.append(reading.value))
    end = time.monotonic() + 0.5

    failed: list[BaseException] = []

    def read(seed: int) -> None:
        dice = random.Random(seed)
        try:
            while time.monotonic() < end:
                # What waits is released, however the source moves.
                dice.choice(sources).get(max_age=0.0)
                dice.choice(sources).latest()
        except BaseException as error:
            failed.append(error)

    def change(seed: int) -> None:
        dice = random.Random(seed)
        while time.monotonic() < end:
            source, poller = dice.choice(sources), dice.choice(pollers)
            try:
                if dice.random() < 0.5:
                    poller.add(source)
                else:
                    poller.remove(source)
            except KeyError:
                pass
            except RuntimeError as error:
                assert "run by another poller" in str(error)

    with Poller() as first, Poller() as second:
        pollers = [first, second]
        threads = [
            threading.Thread(target=do, args=(seed,))
            for do in (change, read)
            for seed in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for source in sources:
            if source._poller is None:
                first.add(source)
        counts = [source._held.number for source in sources]
        wait_until(
            lambda: all(
                source.latest() and source._held.number > count + 2
                for source, count in zip(sources, counts, strict=True)
            )
        )
    assert not failed
    assert most == 1
    assert all(source._poller is source._fetcher is None for source in sources)
    assert all(heard)
