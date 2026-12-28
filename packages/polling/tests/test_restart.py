"""Starting a poller again, and what its last run has left behind."""

import asyncio
import threading
import time
from collections.abc import Iterator

import pytest

from aloy.polling import ManualClock, Poller, Reading, Source
from aloy.polling._lanes import Fetch, Lane

from .worlds import HOUR, LIMIT, World, four_ways, wait_until


class Stuck:
    """A blocking fetch whose first calls each wait to be let go."""

    def __init__(self, stuck: int = 1) -> None:
        self.gates = [threading.Event() for _ in range(stuck)]
        self.calls = self.running = self.most = 0
        self.lock = threading.Lock()

    def __call__(self) -> int:
        with self.lock:
            self.calls += 1
            self.running += 1
            self.most = max(self.most, self.running)
            call = self.calls
        try:
            if call <= len(self.gates):
                assert self.gates[call - 1].wait(LIMIT)
            return call
        finally:
            with self.lock:
                self.running -= 1

    def let_go(self) -> None:
        for gate in self.gates:
            gate.set()


@pytest.fixture
def stuck() -> Iterator[Stuck]:
    fetch = Stuck()
    yield fetch
    fetch.let_go()


@four_ways
async def test_a_poller_starts_again_with_what_its_sources_hold(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    heard: list[Reading[int]] = []
    source.subscribe(heard.append)
    async with world.polling(source) as poller:
        await world.advance(12.0)
    await world.advance(5.0)
    assert (source.latest().value, source.latest().age) == (2, 7.0)
    for _ in range(2):
        async with world.running(poller):
            await world.advance(1.0)
    # It is polled as each run starts, whenever the last run would have.
    assert upstream.calls == [0.0, 10.0, 17.0, 18.0]
    assert [reading.value for reading in heard] == [1, 2, 3, 4]


@pytest.mark.parametrize("fetches", ["def", "async def"])
def test_a_poller_runs_on_threads_and_on_one_loop_after_another(fetches: str) -> None:
    world = World("threads", fetches)
    upstream = world.upstream()
    source = Source(upstream, interval=10.0)
    poller = Poller(source, clock=world.clock)

    async def on_a_loop() -> int:
        async with poller:
            await world.clock.advance_async(1.0)
            return (await source.refresh_async()).value

    assert asyncio.run(on_a_loop()) == 2
    with poller:
        world.clock.advance(1.0)
        assert source.refresh().value == 4
    assert asyncio.run(on_a_loop()) == 6


def test_a_fetch_left_running_is_not_overlapped(stuck: Stuck) -> None:
    source = Source(stuck, interval=0.01, timeout=LIMIT)
    poller = Poller(source)
    with poller:
        wait_until(lambda: stuck.calls == 1)
    for _ in range(3):
        with poller:
            time.sleep(0.03)
            assert stuck.calls == 1
    with poller:
        stuck.let_go()
        # What the first fetch gave is ignored, and the next begins at once.
        assert poller.wait_until_ready(LIMIT)
        assert source.latest().value == 2
        wait_until(lambda: source.latest().value > 4)
    assert stuck.most == 1


def test_calls_wait_for_the_fetch_after_the_one_left_running(stuck: Stuck) -> None:
    source = Source(stuck, interval=HOUR, timeout=LIMIT)
    got: list[Reading[int]] = []
    with Poller(source):
        wait_until(lambda: stuck.calls == 1)
    with Poller(source):
        calls = [
            threading.Thread(target=lambda call=call: got.append(call()))
            for call in (source.get, source.refresh, lambda: source.get(max_age=1.0))
        ]
        for call in calls:
            call.start()
        wait_until(lambda: len(source._ears) == 3)
        assert not got
        stuck.let_go()
        for call in calls:
            call.join()
    assert [reading.value for reading in got] == [2, 2, 2]


def test_a_fetch_left_running_still_times_out(stuck: Stuck) -> None:
    source = Source(stuck, name="slow", interval=0.02, timeout=0.05)
    with Poller(source):
        wait_until(lambda: stuck.calls == 1)
    with Poller(source):
        # It waits for no longer than the first fetch may take.
        error = source.get().error
        assert isinstance(error, TimeoutError)
        assert "'slow' took longer than its timeout of 0.05 s" in str(error)
        # No other can begin.
        assert source.refresh().error is error
        assert stuck.calls == 1
    with Poller(source):
        # That is known at once by now.
        assert source.refresh().error is error
        stuck.let_go()
        wait_until(lambda: source.latest().status == "fresh")
        assert source.latest().error is None
    assert stuck.most == 1


def test_a_push_outranks_the_error_of_a_fetch_left_running(stuck: Stuck) -> None:
    source = Source(stuck, interval=0.05)
    with Poller(source):
        wait_until(lambda: stuck.calls == 1)
    source.push(-1)
    with Poller(source):
        assert source.refresh().error is None
        assert source.latest().value == -1


def test_a_fetch_that_has_given_its_value_holds_up_no_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    go, end = threading.Event(), Lane.end

    def end_late(lane: Lane, fetch: Fetch) -> None:
        # The thread of the first poller stops just before it has cleared up.
        assert lane.by_hand is not None or go.wait(LIMIT)
        end(lane, fetch)

    monkeypatch.setattr(Lane, "end", end_late)
    clock = ManualClock()
    source = Source(lambda: 1, interval=10.0)
    try:
        with Poller(source) as poller:
            assert poller.wait_until_ready(LIMIT)
        with Poller(source, clock=clock):
            clock.advance(3.0)
            assert source.latest().age == 3.0
    finally:
        go.set()


def test_a_fetch_left_running_is_not_overlapped_by_another_poller(
    stuck: Stuck,
) -> None:
    source = Source(stuck, interval=0.01, timeout=LIMIT)
    clock = ManualClock()
    with Poller(source, clock=clock):
        source.refresh(timeout=0)
        wait_until(lambda: stuck.calls == 1)
    with Poller(source):
        time.sleep(0.03)
        # It has had none of its time yet, by this clock or the other.
        assert source.latest().error is None
    assert stuck.calls == 1

    async def main() -> None:
        async with Poller(source) as poller:
            await asyncio.sleep(0.03)
            assert stuck.calls == 1
            stuck.let_go()
            assert await poller.wait_until_ready_async(LIMIT)

    asyncio.run(main())
    assert stuck.most == 1
