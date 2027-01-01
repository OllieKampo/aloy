"""Sources whose values are computed from others: who follows one as it changes."""

import asyncio
import gc
import itertools
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.polling import Fetched, ManualClock, Poller, Reading, Source, derive

from .test_subscribe import Heard
from .test_updates import Listener, brief
from .worlds import HOUR, LIMIT, World, four_ways, time_of, wait_until


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


def pair(a: Any, b: Any) -> tuple[Any, Any]:
    return a, b


@four_ways
async def test_callbacks_and_streams_hear_each_change_of_an_input(
    world: World,
) -> None:
    upstream = world.upstream()
    polled = Source(upstream, interval=10.0, fresh_for=15.0)
    setting: Source[str] = Source(fresh_for=12.0, expires_after=30.0)
    both = derive(pair, polled, setting)
    heard = Heard()
    async with world.polling(polled, setting):
        both.subscribe(heard)
        listener = Listener(world, both)
        await world.heard(both, 1)

        async def told(*readings: Any) -> None:
            await world.advance(0)
            assert heard.take() == list(readings)
            await listener.has(*readings)

        # There is nothing to say while one has no value, and no error either.
        await told()
        setting.push("x")
        await told(((1, "x"), 0.0, "fresh"))
        await world.advance(4.0)
        setting.push("y")
        await told(((1, "y"), 4.0, "fresh"))
        await world.advance(6.0)
        await told(((2, "y"), 6.0, "fresh"))
        # The setting turns stale at 16 s, though nothing has come.
        await world.advance(6.0)
        await told(((2, "y"), 12.0, "stale"))
        upstream.fails = ConnectionError("no route")
        await world.advance(4.0)
        failed = ((2, "y"), ConnectionError)
        await told((failed, 16.0, "stale"))
        # It is stale already, so that another input is so too is no news.
        await world.advance(9.0)
        await told()
        await world.advance(1.0)
        await told((failed, 26.0, "stale"))
        # The setting expires at 34 s.
        await world.advance(4.0)
        await told((ConnectionError, None, "empty"))
        setting.push("z")
        await told((((2, "z"), ConnectionError), 24.0, "stale"))
    await world.until(lambda: listener.ended)


@four_ways
async def test_only_what_changed_is_told_if_asked(world: World) -> None:
    state: Source[dict[str, int]] = Source()
    charge = derive(lambda message: message["charge"], state)
    every, changes = Heard(), Heard()
    async with world.polling(state):
        charge.subscribe(every)
        charge.subscribe(changes, changed=True)
        listener = Listener(world, charge, changed=True)
        await world.heard(charge, 1)
        for count, level in enumerate((5, 5, 4, 4, 5)):
            state.push({"charge": level, "count": count})
            await world.advance(0)
            await world.until(lambda: len(charge._ears) == 1)
        assert [value for value, *_ in every] == [5, 5, 4, 4, 5]
        assert [value for value, *_ in changes] == [5, 4, 5]
        await world.until(lambda: len(listener.seen) == 3)
        assert [value for value, *_ in listener.seen] == [5, 4, 5]


@four_ways
async def test_a_function_that_raises_is_told_once_for_each_value(
    world: World,
) -> None:
    state: Source[int] = Source(fresh_for=5.0)
    part = derive(lambda value: 10 // value, state)
    heard = Heard()
    async with world.polling(state):
        part.subscribe(heard)
        listener = Listener(world, part)
        await world.heard(part, 1)
        failed = (ZeroDivisionError, None, "empty")
        for value, reading in ((0, failed), (0, failed), (5, (2, 0.0, "fresh"))):
            state.push(value)
            await world.advance(0)
            assert heard.take() == [reading]
            await listener.has(reading)
        state.push(0)
        await world.advance(0)
        assert heard.take() == [failed]
        await listener.has(failed)
        # The input turns stale, and what failed is as it was.
        await world.advance(10.0)
        assert state.latest().status == "stale"
        assert heard.take() == []
        await listener.has()


@four_ways
async def test_one_failure_is_told_once_though_it_was_computed_twice(
    world: World,
) -> None:
    state: Source[int] = Source(fresh_for=5.0)
    inner = derive(lambda value: 10 // value, state)
    part = derive(lambda value: value + 1, inner)
    heard = Heard()
    failed = (ZeroDivisionError, None, "empty")
    async with world.polling(state):
        part.subscribe(heard)
        listener = Listener(world, part)
        await world.heard(part, 1)
        # Another thread is at work on the same, so each read computes its own.
        with inner._keeping:
            state.push(0)
            await world.advance(0)
            assert heard.take() == [failed]
            await listener.has(failed)
            await world.advance(10.0)
            assert state.latest().status == "stale"
            assert part.latest().error is not part.latest().error
            assert heard.take() == []
            await listener.has()
        # The next failure is another, though it looks the same.
        state.push(0)
        await world.advance(0)
        assert heard.take() == [failed]
        await listener.has(failed)


def test_a_callback_that_is_behind_hears_once_of_one_failure(
    clock: ManualClock,
) -> None:
    replies: list[Any] = [1, 0, ConnectionError("no route"), 0]

    def fetch() -> int:
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return int(reply)

    state = Source(fetch, interval=HOUR)
    part = derive(lambda value: 10 // value, state)
    heard = Heard()
    begun, free = threading.Event(), threading.Event()

    def note(reading: Reading[int]) -> None:
        begun.set()
        assert free.wait(LIMIT)
        heard(reading)

    with Poller(state, clock=clock):
        part.subscribe(note)
        state.refresh()
        assert begun.wait(LIMIT)
        for _ in range(3):
            state.refresh()
        # What is kept by now comes of a later value than the callback will hear of.
        assert part.latest().status == "empty"
        free.set()
        clock.advance(0)
    failed = (ZeroDivisionError, None, "empty")
    assert heard == [(10, 0.0, "fresh"), failed, failed]


def test_the_failure_of_another_input_is_told(clock: ManualClock) -> None:
    a: Source[int] = Source(expires_after=5.0)
    b: Source[int] = Source()
    parts = derive(lambda value: 1 // value, a), derive(lambda value: [][value], b)
    both = derive(pair, *parts)
    heard = Heard()
    with Poller(a, b, clock=clock):
        a.push(0)
        b.push(0)
        both.subscribe(heard)
        clock.advance(4.0)
        assert heard.take() == [(ZeroDivisionError, None, "empty")]
        # Each input has had one value, and the first has none left that fails.
        clock.advance(1.0)
        assert heard.take() == [(IndexError, None, "empty")]


@four_ways
async def test_the_function_runs_on_the_poller_for_all_callbacks_at_once(
    world: World,
) -> None:
    threads: list[threading.Thread] = []

    def note(value: int) -> int:
        threads.append(threading.current_thread())
        return value

    state: Source[int] = Source()
    part = derive(note, state)
    order: list[str] = []
    async with world.polling(state):
        part.subscribe(lambda _: order.append("part"))
        part.subscribe(lambda reading: order.append(f"part {reading.value}"))
        state.subscribe(lambda _: order.append("state"))
        for value in range(3):
            state.push(value)
        await world.advance(0)
    assert len(threads) == 3
    is_here = {thread is threading.current_thread() for thread in threads}
    assert is_here == {world.on_loop}
    if not world.on_loop:
        assert {thread.name for thread in threads} == {"aloy-polling-callbacks"}
    # An input's own callbacks come before those of what is computed from it.
    assert order == [
        each for value in range(3) for each in ("state", "part", f"part {value}")
    ]


def test_callbacks_that_are_behind_share_what_is_computed(clock: ManualClock) -> None:
    computed: list[int] = []

    def note(value: int) -> int:
        computed.append(value)
        return value

    state: Source[int] = Source()
    part = derive(note, state)
    heard = [Heard(), Heard()]

    async def main() -> None:
        async with Poller(state, clock=clock):
            for each in heard:
                part.subscribe(each)
            for value in range(3):
                state.push(value)
            # A read has the last, before they have had the first.
            assert part.latest().value == 2
            await clock.advance_async(0)

    asyncio.run(main())
    for each in heard:
        assert [value for value, *_ in each] == [0, 1, 2]
    assert computed == [2, 0, 1]


@four_ways
async def test_wait_for_tests_each_value_that_comes(world: World) -> None:
    polled = Source(world.upstream(), interval=10.0)
    factor: Source[int] = Source(fresh_for=5.0)
    product = derive(lambda count, factor: count * factor, polled, factor)
    async with world.polling(polled, factor):
        factor.push(1)
        await world.advance(0)
        # What is stored is fresh, and will do.
        reading = await world.call(product, "wait_for", lambda n: n == 1, timeout=0)
        assert reading.value == 1
        tested: list[int] = []

        def is_large(value: int) -> bool:
            tested.append(value)
            return value > 15

        waiting = world.begin(product, "wait_for", is_large, timeout=None)
        await world.heard(product, 1)
        factor.push(10)
        await world.until(lambda: tested == [1, 10])
        # Its next poll makes a value that is large, of a factor that is stale.
        await world.advance(10.0)
        assert not waiting.done()
        factor.push(9)
        reading = await world.result(waiting)
        assert (reading.value, reading.age) == (18, 0.0)
        assert tested == [1, 10, 18]
        assert not polled._ears
        assert not factor._ears


@four_ways
async def test_wait_for_says_why_no_value_came(world: World) -> None:
    polled = Source(world.upstream(), interval=10.0, name="polled")
    other: Source[int] = Source(name="other")
    both = derive(pair, polled, other, name="both")

    def never(_: object) -> bool:
        return False

    with pytest.raises(TimeoutError) as caught:
        await world.call(both, "wait_for", never, timeout=5.0)
    assert str(caught.value) == (
        "no value of source 'both' satisfied the predicate, and none will come, since "
        "no poller is running source 'polled', which it is computed from. Wait while a "
        "poller runs it, as inside the block of `with Poller(source):`"
    )
    async with world.polling(polled, other):
        await world.advance(1.0)
        with pytest.raises(TimeoutError, match=r"and nothing has been pushed to sour"):
            await world.call(both, "wait_for", never, timeout=0)
        other.push(1)
        with pytest.raises(TimeoutError, match=r"the last value was 1\.0 s old"):
            await world.call(both, "wait_for", never, timeout=0)
        waiting = world.begin(both, "wait_for", never, timeout=None)
        await world.heard(both, 1)
    with pytest.raises(TimeoutError, match="no poller is running source 'polled'"):
        await world.result(waiting)
    only = derive(lambda value: value, other, name="only")
    async with world.polling(other):
        waiting = world.begin(only, "wait_for", never, timeout=None)
        await world.heard(only, 1)
    with pytest.raises(TimeoutError, match="before a poller stopped or removed what"):
        await world.result(waiting)


def test_wait_for_says_whose_values_come_stale(clock: ManualClock) -> None:
    other = Source(lambda: 1, interval=1.0)
    source = Source(lambda: Fetched(1, age=10.0), interval=1.0, name="far")
    both = derive(pair, other, source, name="both")
    with Poller(other, source, clock=clock):
        clock.advance(0.5)
        with pytest.raises(TimeoutError) as caught:
            both.wait_for(lambda _: True, timeout=0)
    assert str(caught.value) == (
        "no value of source 'both' satisfied the predicate within 0 s: values that "
        "come stale do not count, and the last was 10.5 s old. Give source 'far' a "
        "fresh_for with room for the age that its values come with. It is 2.0 s"
    )


@four_ways
async def test_what_failed_is_told_anew_once_an_input_expires(world: World) -> None:
    state: Source[int] = Source(fresh_for=3.0, expires_after=6.0)
    part = derive(lambda value: 1 // value, state)
    heard = Heard()
    async with world.polling(state):
        state.push(0)
        part.subscribe(heard)
        listener = Listener(world, part)
        failed, gone = (ZeroDivisionError, None, "empty"), (type(None), None, "empty")
        await world.advance(5.0)
        await listener.has(failed)
        assert heard.take() == [failed]
        await world.advance(5.0)
        await listener.has(gone)
        assert heard.take() == [gone]


@four_ways
async def test_following_one_keeps_its_inputs_awake(world: World) -> None:
    upstreams = [world.upstream() for _ in range(2)]
    sources = [Source(each, interval=1.0, idle_timeout=2.5) for each in upstreams]
    both = derive(pair, *sources)
    async with world.polling(*sources):
        await world.advance(0)
        # The later ones wake them, which takes one more fetch.
        for begin, polls in (("subscribe", 20), ("updates", 21), ("subscribe", 21)):
            before = [len(each.calls) for each in upstreams]
            if begin == "subscribe":
                follower: Any = both.subscribe(Heard())
            else:
                follower = both.updates()
            await world.advance(20.0)
            after = [len(each.calls) for each in upstreams]
            assert [b - a for a, b in zip(before, after, strict=True)] == [polls, polls]
            if begin == "subscribe":
                follower.close()
            else:
                del follower
                gc.collect()
            await world.advance(20.0)
            # Each is polled until its time runs out from then.
            assert [len(each.calls) for each in upstreams] == [a + 2 for a in after]
            assert not any(source._ears or source._streams for source in sources)


@four_ways
async def test_time_is_that_of_the_poller_that_runs_an_input(world: World) -> None:
    setting: Source[int] = Source(fresh_for=HOUR)
    setting.push(1)
    polled = Source(world.upstream(), interval=10.0, fresh_for=5.0)
    # The first has no poller, and so the time of the system.
    both = derive(pair, setting, polled)
    heard = Heard()
    async with world.polling(polled):
        await world.advance(0)
        both.subscribe(heard)
        listener = Listener(world, both)
        await world.until(lambda: len(listener.seen) == 1 and len(both._ears) == 1)
        await world.advance(4.9)
        assert [status for *_, status in heard.take()] == ["fresh"]
        await world.advance(0.1)
        assert [status for *_, status in heard.take()] == ["stale"]
        await world.until(lambda: len(listener.seen) == 2)
        waiting = world.begin(both, "wait_for", lambda _: False, timeout=2.0)
        await world.heard(both, 2)
        await world.advance(1.9)
        assert not waiting.done()
        await world.advance(0.1)
        with pytest.raises(TimeoutError, match=r"the last value was 7\.0 s old"):
            await world.result(waiting)


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_one_of_two_pollers_calls_back(program: str) -> None:
    world = World(program, "def")
    a: Source[int] = Source(name="a", fresh_for=5.0)
    b: Source[int] = Source(name="b")
    both = derive(pair, a, b)
    heard = Heard()

    async def main() -> None:
        both.subscribe(heard)
        a.push(0)
        b.push(0)
        assert heard == []
        async with world.polling(b):
            # The inputs had no value one after the other, and then both.
            await world.advance(0)
            assert [value for value, *_ in heard.take()] == [(0, 0)]
            async with world.polling(a):
                a.push(1)
                b.push(1)
                await world.advance(0)
                assert [value for value, *_ in heard.take()] == [(1, 0), (1, 1)]
                await world.advance(5.0)
                assert heard.take() == [((1, 1), 5.0, "stale")]
            # That of A has stopped, and the other goes on with it.
            a.push(2)
            b.push(2)
            await world.advance(0)
            assert [value for value, *_ in heard.take()] == [(2, 1), (2, 2)]
        a.push(3)
        await world.advance(0)
        assert heard == []
        async with world.polling(a, b):
            await world.advance(0)
            assert [value for value, *_ in heard.take()] == [(3, 2)]

    world.run(main())


@four_ways
async def test_what_turns_stale_is_told_by_the_poller_that_is_left(
    world: World,
) -> None:
    a: Source[int] = Source()
    b: Source[int] = Source(fresh_for=5.0)
    both = derive(pair, a, b)
    heard = Heard()
    a.push(1)
    b.push(1)
    async with world.polling(b):
        async with world.polling(a):
            both.subscribe(heard)
            await world.advance(0)
            assert [status for *_, status in heard.take()] == ["fresh"]
        # Nothing comes from now on.
        await world.advance(5.0)
        assert [status for *_, status in heard.take()] == ["stale"]


@four_ways
async def test_a_stream_ends_when_any_input_is_no_longer_run(world: World) -> None:
    a, b = (Source(world.upstream(), interval=10.0) for _ in range(2))
    both = derive(pair, a, b)
    heard = Heard()
    # With no poller it gives what there is, and ends.
    listener = Listener(world, both)
    await world.until(lambda: listener.ended)
    assert listener.seen == []
    async with world.polling(a, b) as poller:
        await world.advance(0)
        both.subscribe(heard)
        listener = Listener(world, both)
        await listener.has(((1, 1), 0.0, "fresh"))
        poller.remove(a)
        await world.until(lambda: listener.ended)
        listener = Listener(world, both)
        await world.until(lambda: listener.ended)
        assert listener.seen == [((1, 1), 0.0, "fresh")]
        # A callback stays, and hears of the other.
        await world.advance(10.0)
        assert heard.take() == [((1, 1), 0.0, "fresh"), ((1, 2), 10.0, "fresh")]
        poller.add(a)
        await world.advance(0)
        assert heard.take() == [((2, 2), 0.0, "fresh")]


def test_what_follows_no_longer_leaves_nothing_behind(clock: ManualClock) -> None:
    a: Source[int] = Source(fresh_for=1000.0)
    b: Source[int] = Source(fresh_for=1000.0)
    a.push(1)
    b.push(1)
    with Poller(a, b, clock=clock) as poller:
        for _ in range(3):
            both = derive(pair, a, b)
            first, second = both.subscribe(print), both.subscribe(print)
            caller: Any = poller._caller
            assert list(caller.expected) == [both]
            first.close()
            first.close()
            assert both._hear in a._ears
            assert both._hear in b._ears
            second.close()
            assert a._ears == b._ears == {}
            assert caller.expected == {}
            assert caller.dues == []
        # The calls go on even if nothing else is kept.
        heard = Heard()
        derive(pair, a, b).subscribe(heard)
        gc.collect()
        a.push(2)
        clock.advance(0)
        assert [value for value, *_ in heard] == [(1, 1), (2, 1)]


def test_a_function_that_exits_the_program_does_not_stop_the_callbacks(
    clock: ManualClock, caplog: pytest.LogCaptureFixture
) -> None:
    def fatal(value: int) -> int:
        if value == 1:
            raise SystemExit
        return value

    state: Source[int] = Source(name="state")
    heard = Heard()
    with Poller(state, clock=clock):
        derive(fatal, state, name="part").subscribe(heard)
        state.push(1)
        state.push(2)
        clock.advance(0)
    assert [value for value, *_ in heard] == [2]
    assert "a callback of source 'part' raised" in caplog.text


@given(
    steps=st.lists(
        st.one_of(
            st.tuples(st.just("advance"), st.integers(0, 6)),
            st.tuples(st.just("push"), st.integers(0, 7)),
            st.tuples(st.just("fails"), st.integers(0, 1)),
        ),
        max_size=20,
    ),
    program=st.sampled_from(["threads", "asyncio"]),
)
@settings(deadline=None, max_examples=100)
def test_the_same_value_derived_is_told_as_its_input_is(
    steps: list[tuple[str, int]], program: str
) -> None:
    world = World(program, "def")
    fails = False
    lost = ConnectionError("no route")

    def fetch() -> int:
        if fails:
            raise lost
        return int(time_of(world.clock))

    source = Source(fetch, interval=4.0, fresh_for=5.0, expires_after=9.0)
    same = derive(lambda value: value, source)
    direct, derived = Heard(), Heard()

    async def main() -> None:
        nonlocal fails
        async with world.polling(source):
            source.subscribe(direct)
            same.subscribe(derived)
            last = None
            for step, amount in steps:
                if step == "advance":
                    await world.advance(float(amount))
                elif step == "fails":
                    fails = bool(amount)
                else:
                    source.push(-amount, age=float(amount))
                    await world.advance(0)
                # One empty reading after another says nothing new.
                told = []
                for reading in direct.take():
                    if reading != last or reading[2] != "empty":
                        told.append(reading)
                    last = reading
                assert derived.take() == told

    world.run(main())


def has_told(listener: Listener, last: tuple[Any, ...]) -> bool:
    """Whether a stream gave this value and status last, and waits for more."""
    told = listener.seen[-1] if listener.seen else (type(None), None, "empty")
    return len(listener.source._ears) == 1 and told[::2] == last


@given(
    steps=st.lists(
        st.tuples(
            st.sampled_from(["advance", "push a", "push b", "fails"]),
            st.integers(0, 6),
        ),
        max_size=25,
    ),
    program=st.sampled_from(["threads", "asyncio"]),
)
@settings(deadline=None, max_examples=100)
def test_who_follows_has_heard_how_things_stand(
    steps: list[tuple[str, int]], program: str
) -> None:
    world = World(program, "def")
    fails = False

    def fetch() -> int:
        if fails:
            raise ConnectionError("no route")
        return int(time_of(world.clock))

    a = Source(fetch, interval=3.0, fresh_for=4.0, expires_after=8.0)
    b: Source[int] = Source(fresh_for=5.0, expires_after=12.0)

    def uneven(a: int, b: int) -> tuple[int, int]:
        if a == b:
            raise ValueError(a)
        return a, b

    both = derive(pair, derive(uneven, a, b), b)
    heard: list[Reading[Any]] = []

    def now(reading: Reading[Any]) -> tuple[Any, ...]:
        value, _, status = brief(reading)
        return value, status, repr(reading.error)

    async def main() -> None:
        nonlocal fails
        async with world.polling(a, b):
            both.subscribe(heard.append)
            listener = Listener(world, both)
            await world.heard(both, 1)
            for step, amount in steps:
                if step == "advance":
                    await world.advance(float(amount))
                elif step == "fails":
                    fails = amount > 3
                else:
                    source = a if step == "push a" else b
                    source.push(amount, age=amount / 2)
                    await world.advance(0)
                last = now(heard[-1]) if heard else (type(None), "empty", "None")
                assert last == now(both.latest())
                # The stream may have skipped some, and has the newest too.
                await world.until(partial(has_told, listener, last[:2]))

    world.run(main())


@pytest.mark.parametrize("program", ["threads", "asyncio"])
def test_no_change_is_lost_or_out_of_order_between_threads(program: str) -> None:
    sources: list[Source[int]] = [Source() for _ in range(2)]
    both = derive(pair, *sources)
    total = derive(lambda parts, a: (*parts, a), both, sources[0])
    heard: list[tuple[int, int, int]] = []
    last = 2000

    def push(source: Source[int]) -> None:
        for number in range(1, last + 1):
            source.push(number)
            if number % 50 == 0:
                # Never more than a callback can be behind.
                wait_until(lambda: len(behind._waiting) < 400)

    def come_and_go() -> None:
        while not done.is_set():
            subscription = total.subscribe(lambda _: None)
            total.latest()
            subscription.close()
            # A thread that never rests holds up every other on most builds.
            time.sleep(0.001)

    async def main() -> None:
        async with Poller(sources[0]), Poller(sources[1]):
            await asyncio.to_thread(run)

    def run() -> None:
        with ThreadPoolExecutor(3) as pool:
            churn = pool.submit(come_and_go)
            try:
                for pusher in [pool.submit(push, source) for source in sources]:
                    pusher.result(LIMIT)
            finally:
                done.set()
            churn.result(LIMIT)

    for source in sources:
        source.push(0)
    done = threading.Event()
    behind = total.subscribe(lambda reading: heard.append(reading.value))
    if program == "asyncio":
        asyncio.run(asyncio.wait_for(main(), LIMIT))
    else:
        with Poller(sources[0]), Poller(sources[1]):
            run()
    assert heard[0] == (0, 0, 0)
    assert heard[-1] == (last, last, last)
    for before, after in itertools.pairwise(heard):
        # It is one look at both, and one change or more since the last.
        assert after[0] == after[2]
        assert before[0] <= after[0]
        assert before[1] <= after[1]
        assert before != after
    # Each value of either was seen, unless both changed at once.
    assert len(heard) > last
    behind.close()
    assert not any(source._ears for source in sources)


def test_an_input_turns_stale_in_real_time(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    a: Source[int] = Source(fresh_for=0.05)
    b: Source[int] = Source(fresh_for=LIMIT)
    both = derive(pair, b, a)
    heard: list[Reading[Any]] = []
    with Poller(a, b):
        both.subscribe(heard.append)
        b.push(1)
        begun = time.perf_counter()
        a.push(1)
        wait_until(lambda: bool(heard) and heard[-1].status == "stale")
        assert time.perf_counter() - begun >= 0.05
    assert caplog.text == ""
