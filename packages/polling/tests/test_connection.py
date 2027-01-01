"""How a group is opened before its fetches, and closed after them."""

import asyncio
import itertools
import logging
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

import pytest

from aloy.polling import (
    FetchEvent,
    ManualClock,
    Poller,
    Source,
    SourceGroup,
    polled,
    pushed,
)
from aloy.polling._connection import Connection

from .worlds import LIMIT, World, four_ways, time_of, wait_until


@pytest.fixture(autouse=True)
def every_level(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    with caplog.at_level(logging.INFO, logger="aloy.polling"):
        yield


def lines(log: pytest.LogCaptureFixture) -> list[str]:
    """Take what has been logged since the last call."""
    taken = [
        f"{each.levelname} {each.getMessage()}"
        for each in log.records
        # asyncio can log what an earlier test has left, once that is collected.
        if each.name == "aloy.polling"
    ]
    log.clear()
    return taken


class Robot(SourceGroup):
    """A device that notes what is done to it, and that it is done in turn."""

    speed: Source[float] = pushed()

    def __init__(self, clock: ManualClock | None, **settings: Any) -> None:
        super().__init__(**{"name": "spot", **settings})
        self.clock = clock
        self.events: list[str] = []
        # When each open began.
        self.opens: list[float] = []
        self.faults: list[str] = []
        self.is_up = False
        self.reading = 0
        self.guard = threading.Lock()
        # What the next opens do: how long they take, and what they raise.
        self.opens_in = 0.0
        self.down: BaseException | None = None
        # What a fetch of the battery, and a close, wait for.
        self.reads = threading.Event()
        self.reads.set()
        self.closes: Callable[[], object] = lambda: None

    def note(self, event: str, up: bool, then: bool) -> None:
        with self.guard:
            self.events.append(event)
            if self.is_up is not up or (not then and self.reading > 0):
                self.faults.append(f"{event} of {self.events}")
            self.is_up = then

    def begin(self) -> None:
        self.events.append("opening")
        if self.clock is not None:
            self.opens.append(time_of(self.clock))

    def end(self) -> None:
        if self.down is not None:
            raise self.down
        self.note("open", up=False, then=True)

    def open(self) -> Any:
        self.begin()
        if self.clock is not None:
            self.clock.sleep(self.opens_in)
        self.end()

    def close(self) -> Any:
        self.closes()
        self.note("close", up=True, then=False)

    @polled(interval=10.0)
    def battery(self) -> float:
        with self.guard:
            self.reading += 1
            if not self.is_up:
                self.faults.append("battery")
        assert self.reads.wait(LIMIT)
        with self.guard:
            self.reading -= 1
        return 80.0

    @polled(interval=10.0)
    async def pose(self) -> str:
        if not self.is_up:
            self.faults.append("pose")
        return "upright"


class AsyncRobot(Robot):
    async def open(self) -> None:
        self.begin()
        try:
            if self.clock is not None:
                await self.clock.sleep_async(self.opens_in)
        except asyncio.CancelledError:
            self.events.append("cancelled")
            raise
        self.end()

    async def close(self) -> None:
        self.closes()
        self.note("close", up=True, then=False)


def robot_of(world: World, in_real_time: bool = False, **settings: Any) -> Robot:
    clock = None if in_real_time else world.clock
    return (AsyncRobot if world.is_async else Robot)(clock, **settings)


@asynccontextmanager
async def polling(world: World, *groups: Any, **settings: Any) -> AsyncIterator[Poller]:
    """Run groups, and check that each was opened, read and closed in turn."""
    poller = Poller(*groups, clock=world.clock, **settings)
    async with world.running(poller):
        yield poller
    for group in groups:
        if isinstance(group, Robot):
            assert group.faults == []


@four_ways
async def test_nothing_is_fetched_before_the_group_is_open(world: World) -> None:
    robot = robot_of(world)
    robot.opens_in = 3.0
    async with polling(world, robot):
        # Neither the block nor its clock waits for that.
        await world.advance(2.0)
        assert robot.events == ["opening"]
        reading = robot.battery.latest()
        assert (reading.status, reading.error) == ("empty", None)
        with pytest.raises(LookupError, match="its group has not opened yet"):
            _ = reading.value
        assert robot.battery.health().state == "starting"
        await world.advance(1.0)
        assert robot.events == ["opening", "open"]
        # Both are fetched as it opens, and then at their interval.
        for source in (robot.battery, robot.pose):
            assert source.latest().age == 0.0
        await world.advance(9.0)
        assert robot.battery.latest().age == 9.0
        await world.advance(1.0)
        assert robot.battery.latest().age == 0.0
    assert robot.events == ["opening", "open", "close"]
    assert lines(world.log) == []


@four_ways
async def test_a_group_that_cannot_open_is_tried_again_ever_less_often(
    world: World,
) -> None:
    robot, other = robot_of(world), world.upstream()
    robot.down = ConnectionError("no route")
    robot.speed.push(1.0)
    loose = Source(other, interval=1.0)
    async with polling(world, robot, loose) as poller:
        await world.advance(0)
        assert lines(world.log) == [
            "WARNING group 'spot' could not be opened, and is tried again until it is: "
            "ConnectionError('no route')"
        ]
        for source in (robot.battery, robot.pose, robot.speed):
            assert source.latest().error is robot.down
            health = source.health()
            assert (health.state, health.consecutive_failures) == ("failing", 1)
            assert health.last_error is robot.down
        assert robot.speed.latest().value == 1.0
        with pytest.raises(LookupError, match="its group could not be opened") as info:
            _ = robot.battery.latest().value
        assert info.value.__cause__ is robot.down
        await world.advance(91.0)
        assert robot.opens == [0.0, 1.0, 3.0, 7.0, 15.0, 31.0, 61.0, 91.0]
        # What is down delays nothing else.
        assert other.calls == [float(each) for each in range(92)]
        assert poller.health().sources["spot.pose"].consecutive_failures == 8
        assert lines(world.log) == []
        robot.down = None
        await world.advance(30.0)
        assert lines(world.log) == [
            "INFO group 'spot' is open. Its failures to open in a row were 8"
        ]
        for source in (robot.battery, robot.pose, robot.speed):
            assert source.latest().error is None
            assert source.health().state == "ok"
            assert source.health().consecutive_failures == 0
        await world.advance(1000.0)
        assert len(robot.opens) == 9
    assert robot.events[-3:] == ["opening", "open", "close"]
    assert lines(world.log) == []


@four_ways
async def test_a_fetch_that_fails_once_the_group_is_open_is_logged(
    world: World,
) -> None:
    class Flat(robot_of(world).__class__):  # type: ignore[misc]
        @polled(interval=1.0)
        def battery(self) -> float:
            raise ValueError("flat")

    robot = Flat(world.clock)
    robot.down = ConnectionError("no route")
    async with polling(world, robot):
        await world.advance(0)
        robot.down = None
        await world.advance(1.0)
        assert lines(world.log) == [
            "WARNING group 'spot' could not be opened, and is tried again until it is: "
            "ConnectionError('no route')",
            "INFO group 'spot' is open. Its failures to open in a row were 1",
            "WARNING source 'spot.battery' has started to fail: ValueError('flat')",
        ]
        assert robot.battery.health().consecutive_failures == 2


@four_ways
async def test_a_call_that_needs_a_fetch_opens_the_group_now(world: World) -> None:
    robot = robot_of(world)
    robot.down = ConnectionError("no route")
    async with polling(world, robot):
        await world.advance(1.5)
        assert robot.opens == [0.0, 1.0]
        reading = await world.call(robot.battery, "refresh")
        assert reading.error is robot.down
        assert robot.opens == [0.0, 1.0, 1.5]
        # The wait for the next try counts from there.
        await world.advance(3.9)
        assert len(robot.opens) == 3
        robot.down = None
        # Calls share one try, which opens the group for all that it has.
        robot.opens_in = 1.0
        calls = [world.begin(each, "get") for each in (robot.battery, robot.pose)]
        await world.heard(robot.battery, 1)
        await world.heard(robot.pose, 1)
        await world.advance(1.0)
        assert [(await world.result(each)).value for each in calls] == [80.0, "upright"]
        assert len(robot.opens) == 4
    assert robot.events[-2:] == ["open", "close"]


def test_a_call_just_as_an_open_has_failed_tries_again_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot, clock, goes_on = Robot(None), ManualClock(), threading.Event()
    robot.down = ConnectionError("no route")

    class Handler(logging.Handler):
        """Holds up the thread of the open, once it has told each call."""

        def emit(self, record: logging.LogRecord) -> None:
            assert goes_on.wait(LIMIT)

    monkeypatch.setattr(logging.getLogger("aloy.polling"), "handlers", [Handler()])
    with Poller(robot, clock=clock), ThreadPoolExecutor(1) as others:
        assert robot.battery.get().error is robot.down
        robot.down = None
        call = others.submit(robot.battery.get)
        wait_until(lambda: len(robot.battery._ears) == 1)
        goes_on.set()
        # The clock stands still, so no other try would come.
        assert call.result(LIMIT).value == 80.0
    assert robot.faults == []


def test_a_call_while_an_open_is_cut_off_tries_again_at_once() -> None:
    goes_on, begun = threading.Event(), []

    class Slow(AsyncRobot):
        async def open(self) -> None:
            begun.append(time.monotonic())
            try:
                await asyncio.sleep(0 if goes_on.is_set() else LIMIT)
            finally:
                await asyncio.to_thread(goes_on.wait, LIMIT)
            self.end()

    robot = Slow(None, open_timeout=0.05)
    with Poller(robot), ThreadPoolExecutor(1) as others:
        assert isinstance(robot.battery.get(timeout=LIMIT).error, TimeoutError)
        call = others.submit(robot.battery.get, timeout=LIMIT)
        wait_until(lambda: len(robot.battery._ears) == 1)
        let_go = time.monotonic()
        goes_on.set()
        assert call.result(LIMIT).value == 80.0
    # The next try by itself comes a second after the last has ended.
    assert begun[1] - let_go < 0.9
    assert robot.faults == []


def test_a_call_that_an_open_has_answered_asks_for_no_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goes_on, knock = threading.Event(), Connection.knock

    class Slow(Robot):
        def open(self) -> None:
            self.begin()
            assert goes_on.wait(LIMIT)
            raise ConnectionError("no route")

    def knock_late(connection: Connection, waits: Callable[[], bool]) -> bool:
        goes_on.set()
        wait_until(lambda: connection.door._running is None and not waits())
        return knock(connection, waits)

    monkeypatch.setattr(Connection, "knock", knock_late)
    robot = Slow(None)
    with Poller(robot):
        reading = robot.battery.get(timeout=LIMIT)
        assert isinstance(reading.error, ConnectionError)
        # Long enough for another to begin, and less than the wait for the next.
        time.sleep(0.05)
        assert robot.events == ["opening"]


def test_an_open_whose_time_is_up_just_as_it_has_worked_is_the_only_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot, clock = Robot(None, open_timeout=1.0), ManualClock()
    has_ended = Connection._has_ended

    def end_late(*args: Any) -> None:
        has_ended(*args)
        clock.sleep(2.0)

    monkeypatch.setattr(Connection, "_has_ended", end_late)
    with Poller(robot, clock=clock):
        clock.advance(1.0)
        assert isinstance(robot.battery.latest().error, TimeoutError)
        clock.advance(100.0)
        assert robot.battery.latest().value == 80.0
    assert robot.events == ["opening", "open", "close"]
    assert robot.faults == []


@four_ways
async def test_a_group_that_starts_again_is_soon_tried_again(world: World) -> None:
    robot = robot_of(world)
    robot.down = ConnectionError("no route")
    poller = Poller(robot, clock=world.clock)
    async with world.running(poller):
        await world.advance(40.0)
    assert robot.opens == [0.0, 1.0, 3.0, 7.0, 15.0, 31.0]
    del robot.opens[:]
    async with world.running(poller):
        await world.advance(5.0)
        poller.remove(robot)
        poller.add(robot)
        await world.advance(3.0)
    assert robot.opens == [40.0, 41.0, 43.0, 45.0, 46.0, 48.0]
    # As for a source, that is one failure for the log.
    assert len(lines(world.log)) == 1


@four_ways
async def test_an_open_has_a_time_limit(world: World) -> None:
    robot = robot_of(world, open_timeout=2.0)
    robot.opens_in = 5.0
    async with polling(world, robot):
        call = world.begin(robot.battery, "get")
        await world.heard(robot.battery, 1)
        await world.advance(2.0)
        reading = await world.result(call)
        assert isinstance(reading.error, TimeoutError)
        assert str(reading.error) == (
            "the open of group 'spot' took longer than its open_timeout of 2.0 s"
        )
        if world.is_async:
            assert robot.events == ["opening", "cancelled"]
            robot.opens_in = 0.0
            await world.advance(1.0)
        else:
            # It is left to end, and no call waits for that.
            reading = await world.call(robot.battery, "get")
            assert isinstance(reading.error, TimeoutError)
            await world.advance(2.9)
            assert robot.events == ["opening"]
            await world.advance(0.1)
        # One that works after all counts.
        assert robot.events[-2:] == ["opening", "open"]
        assert robot.battery.latest().value == 80.0
        assert robot.speed.latest().error is None
        await world.advance(100.0)
        assert lines(world.log)[1:] == [
            "INFO group 'spot' is open. Its failures to open in a row were 1"
        ]
        assert robot.events.count("open") == 1
    assert robot.events[-1] == "close"


@four_ways
async def test_a_blocking_open_that_fails_late_is_tried_again(world: World) -> None:
    robot = robot_of(world, open_timeout=2.0)
    robot.opens_in, robot.down = 5.0, ConnectionError("no route")
    async with polling(world, robot):
        await world.advance(5.0)
        robot.down = None
        robot.opens_in = 0.0
        await world.advance(1.0)
        assert robot.opens == ([0.0, 3.0] if world.is_async else [0.0, 6.0])
        if world.is_async:
            await world.advance(1.0)
        assert robot.battery.latest().error is None or world.is_async


@four_ways
async def test_what_is_pushed_while_it_opens_is_kept(world: World) -> None:
    class Listens(robot_of(world).__class__):  # type: ignore[misc]
        def end(self) -> None:
            self.speed.push(2.0)
            super().end()

    robot = Listens(world.clock)
    robot.opens_in, robot.down = 1.0, ConnectionError("no route")
    async with polling(world, robot):
        await world.advance(1.0)
        # It is newer than the failure.
        assert robot.speed.latest().value == 2.0
        assert robot.speed.latest().error is None
        assert robot.battery.latest().error is robot.down


@four_ways
async def test_the_block_waits_for_the_last_fetch_and_then_closes(
    world: World,
) -> None:
    robot = robot_of(world, in_real_time=True, close_timeout=LIMIT)
    robot.reads.clear()
    left: list[str] = []

    def let_go() -> None:
        # Long enough for a close that does not wait to come first.
        time.sleep(0.05)
        left.extend(robot.events)
        robot.reads.set()

    async with world.running(Poller(robot)):
        await world.until(lambda: robot.reading == 1)
        threading.Thread(target=let_go).start()
    assert left == ["opening", "open"]
    assert robot.events == ["opening", "open", "close"]
    assert robot.faults == []
    assert robot.battery.latest().status == "empty"
    assert lines(world.log) == []


@four_ways
async def test_a_fetch_that_outlasts_the_limit_is_closed_after(world: World) -> None:
    robot = robot_of(world, in_real_time=True, close_timeout=0.05)
    robot.reads.clear()
    poller = Poller(robot)
    async with world.running(poller):
        await world.until(lambda: robot.reading == 1)
    assert robot.events == ["opening", "open"]
    late = (
        "WARNING group 'spot' is not closed after 0.05 s, since a fetch of "
        "'spot.battery' still runs. It closes once that ends"
    )
    assert lines(world.log) == [late]
    # It opens again once it has closed, and says why it has not.
    async with world.running(poller):
        reading = await world.call(robot.battery, "get")
        assert str(reading.error) == (
            "group 'spot' cannot open again yet, since it has still not closed after "
            "its last run. Its close_timeout is 0.05 s"
        )
        robot.reads.set()
        await world.until(lambda: robot.battery.latest().status == "fresh")
    assert robot.events == ["opening", "open", "close"] * 2
    assert robot.faults == []


@four_ways
async def test_a_close_that_raises_is_logged(world: World) -> None:
    robot, other = robot_of(world), robot_of(world, name="other")
    robot.closes = lambda: [].pop()  # type: ignore[func-returns-value]
    async with polling(world, robot, other):
        await world.advance(0)
    assert other.events[-1] == "close"
    (record,) = (each for each in world.log.records if each.name == "aloy.polling")
    assert record.getMessage() == "the close of group 'spot' raised"
    assert record.exc_info is not None
    assert isinstance(record.exc_info[1], IndexError)


@four_ways
async def test_a_close_that_hangs_holds_the_block_up_for_a_while(
    world: World,
) -> None:
    ended = threading.Event()

    class Slow(Robot):
        def close(self) -> Any:
            ended.wait(LIMIT)
            super().close()

    class AsyncSlow(AsyncRobot):
        async def close(self) -> None:
            try:
                await asyncio.sleep(LIMIT)
            finally:
                ended.set()

    robot = (AsyncSlow if world.is_async else Slow)(world.clock, close_timeout=0.05)
    async with polling(world, robot):
        await world.advance(0)
    if world.is_async:
        assert ended.is_set()
        assert lines(world.log) == [
            "WARNING the close of group 'spot' was cut off at 0.05 s"
        ]
    else:
        assert lines(world.log) == [
            "WARNING group 'spot' is still closing after 0.05 s"
        ]
        ended.set()
        await world.until(lambda: robot.events[-1] == "close")


def test_a_close_that_ends_a_task_of_its_own_by_raising_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Listens(AsyncRobot):
        async def open(self) -> None:
            self.listener = asyncio.create_task(asyncio.sleep(LIMIT))
            await super().open()

        async def close(self) -> None:
            self.listener.cancel()
            await self.listener

    robot = Listens(None)
    with Poller(robot):
        assert robot.battery.get(timeout=LIMIT).value == 80.0
    assert lines(caplog) == ["ERROR the close of group 'spot' raised"]


def test_an_event_loop_that_ends_before_a_close_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    robot = AsyncRobot(None, close_timeout=0.05)
    robot.reads.clear()

    async def main() -> None:
        async with Poller(robot):
            while robot.reading == 0:
                await asyncio.sleep(0.001)

    asyncio.run(main())
    assert lines(caplog) == [
        "WARNING group 'spot' is not closed after 0.05 s, since a fetch of "
        "'spot.battery' still runs. It closes once that ends",
        "WARNING group 'spot' was not closed: its event loop has ended",
    ]
    robot.reads.set()
    wait_until(lambda: robot.reading == 0)
    assert robot.events == ["opening", "open"]
    # It does not wait for that close when it starts again.
    robot.is_up = False
    with Poller(robot):
        assert robot.battery.refresh(timeout=LIMIT).value == 80.0
    assert robot.events == ["opening", "open"] * 2 + ["close"]
    assert robot.faults == []


def test_an_event_loop_that_ends_during_a_close_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Slow(AsyncRobot):
        async def close(self) -> None:
            self.events.append("closing")
            await asyncio.sleep(LIMIT)

    robot = Slow(None, close_timeout=LIMIT)

    async def main() -> None:
        async def run() -> None:
            async with Poller(robot):
                await robot.battery.refresh_async(timeout=LIMIT)

        running = asyncio.create_task(run())
        while "closing" not in robot.events:
            await asyncio.sleep(0.001)
        running.cancel()

    asyncio.run(main())
    assert lines(caplog) == [
        "WARNING the close of group 'spot' was cut off: its event loop has ended"
    ]


@four_ways
async def test_a_group_that_is_removed_closes_and_opens_again(world: World) -> None:
    robot = robot_of(world)
    async with polling(world) as poller:
        poller.add(robot)
        await world.advance(0)
        assert robot.battery.latest().value == 80.0
        poller.remove(robot)
        await world.advance(0)
        assert robot.events == ["opening", "open", "close"]
        poller.add(robot)
        poller.remove(robot)
        poller.add(robot)
        await world.advance(0)
        assert robot.battery.latest().age == 0.0
        poller.remove(robot)
    # The block waits for that one too.
    assert robot.events[-2:] == ["open", "close"]
    assert robot.events.count("open") == robot.events.count("close")
    assert robot.faults == []
    async with polling(world, robot):
        await world.advance(0)
    assert robot.events[-3:] == ["opening", "open", "close"]


@four_ways
async def test_remove_does_not_wait_for_a_fetch(world: World) -> None:
    robot = robot_of(world, in_real_time=True, close_timeout=LIMIT)
    robot.reads.clear()
    async with world.running(Poller(robot)) as poller:
        await world.until(lambda: robot.reading == 1)
        poller.remove(robot)
        poller.add(robot)
        call = world.begin(robot.pose, "refresh")
        await world.heard(robot.pose, 1)
        assert robot.events == ["opening", "open"]
        robot.reads.set()
        assert (await world.result(call)).value == "upright"
        assert robot.events == ["opening", "open", "close", "opening", "open"]
    assert robot.events[-1] == "close"
    assert robot.faults == []


@four_ways
async def test_a_poller_that_stops_as_a_group_opens_leaves_it_closed(
    world: World,
) -> None:
    robot = robot_of(world)
    robot.opens_in = 5.0
    async with polling(world, robot):
        await world.advance(1.0)
    assert robot.events == ["opening"] + ["cancelled"] * world.is_async
    assert robot.battery.latest().error is None
    assert lines(world.log) == []
    robot = robot_of(world)
    async with polling(world, robot):
        pass
    assert robot.events == []


@pytest.mark.parametrize("down", [None, ConnectionError("no route")])
def test_the_block_waits_for_an_open_that_nothing_can_stop(
    down: BaseException | None,
) -> None:
    begun = threading.Event()

    class Slow(Robot):
        def open(self) -> None:
            begun.set()
            time.sleep(0.05)
            super().open()

    robot = Slow(None)
    robot.down = down
    with Poller(robot):
        assert begun.wait(LIMIT)
    # What it has opened is closed.
    assert robot.events == ["opening", *(["open", "close"] if down is None else [])]
    assert robot.faults == []


def test_a_group_taken_again_as_it_opens_is_closed_first() -> None:
    begun, goes_on = threading.Event(), threading.Event()

    class Slow(Robot):
        def open(self) -> None:
            begun.set()
            assert goes_on.wait(LIMIT)
            super().open()

    robot = Slow(None)
    # Long enough for an open that does not wait to come first.
    robot.closes = lambda: time.sleep(0.05)
    with Poller(robot) as poller:
        assert begun.wait(LIMIT)
        poller.remove(robot)
        poller.add(robot)
        goes_on.set()
        assert robot.battery.refresh(timeout=LIMIT).value == 80.0
    assert robot.events == ["opening", "open", "close"] * 2
    assert robot.faults == []


def test_an_open_that_has_yet_to_be_called_is_not_once_it_is_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot, begin = Robot(None), Connection._begin_to_open
    is_back = threading.Event()

    def begin_late(connection: Connection) -> Any:
        monkeypatch.undo()
        poller.remove(robot)
        poller.add(robot)
        is_back.set()
        return begin(connection)

    monkeypatch.setattr(Connection, "_begin_to_open", begin_late)
    poller = Poller(robot)
    with poller:
        # A call from before that ends as the group is removed, with no value.
        assert is_back.wait(LIMIT)
        assert robot.battery.refresh(timeout=LIMIT).value == 80.0
    assert robot.events == ["opening", "open", "close"]
    assert robot.faults == []


def test_a_group_taken_again_as_its_fetches_begin_opens_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot, clock = Robot(None, open_timeout=0.05), ManualClock()
    robot.clock, robot.opens_in = clock, 1.0
    told: list[str] = []

    class Handler(logging.Handler):
        """Code of the program that runs just as the group has opened."""

        def emit(self, record: logging.LogRecord) -> None:
            told.append(record.getMessage())
            if "is open" in told[-1]:
                robot.opens_in = 0.0
                poller.remove(robot)
                poller.add(robot)

    log = logging.getLogger("aloy.polling")
    monkeypatch.setattr(log, "handlers", [Handler()])
    with Poller(robot, clock=clock) as poller:
        clock.advance(1.0)
        assert len(told) == 2
        assert robot.battery.latest().value == 80.0
    assert robot.events == ["opening", "open", "close"] * 2
    assert robot.faults == []


def test_an_open_that_works_after_the_block_is_closed_then(
    caplog: pytest.LogCaptureFixture,
) -> None:
    begun, goes_on = threading.Event(), threading.Event()

    class Slow(Robot):
        def open(self) -> None:
            begun.set()
            assert goes_on.wait(LIMIT)
            super().open()

    robot = Slow(None, close_timeout=0.05)
    with Poller(robot):
        assert begun.wait(LIMIT)
    assert robot.events == []
    assert lines(caplog) == [
        "WARNING group 'spot' is not closed after 0.05 s, since its open still runs. "
        "If that works, it is closed then"
    ]
    goes_on.set()
    wait_until(lambda: robot.events == ["opening", "open", "close"])
    assert robot.faults == []


@four_ways
async def test_an_open_cannot_wait_for_what_it_comes_before(world: World) -> None:
    tried: list[str] = []

    class Hasty(Robot):
        def begin(self) -> None:
            for call in (
                self.battery.get,
                self.battery.refresh,
                lambda: self.battery.wait_for(bool, timeout=1.0),
                lambda: poller.wait_until_ready(1.0),
            ):
                try:
                    call()
                except RuntimeError as error:
                    tried.append(str(error))

    robot = Hasty(world.clock)
    async with polling(world, robot) as poller:
        await world.advance(0)
        assert robot.battery.latest().value == 80.0
    assert tried == [
        *(
            f"the open of group 'spot' called {call} on source 'spot.battery', which "
            "is fetched once the group is open, and would wait for itself to end. Ask "
            "the client itself there"
            for call in ("get", "refresh", "wait_for")
        ),
        "the open of a group of this poller called wait_until_ready on it, and would "
        "wait for itself to end. Call it where the poller is started",
    ]


def test_an_open_can_wait_for_what_is_pushed() -> None:
    class Listens(SourceGroup):
        speed: Source[float] = pushed()

        def open(self) -> None:
            threading.Timer(0.01, self.speed.push, [2.0]).start()
            self.first = self.speed.wait_for(bool, timeout=LIMIT).value

        @polled(interval=10.0)
        def doubled(self) -> float:
            return 2 * self.first

    with Listens() as group:
        assert group.doubled.get(timeout=LIMIT).value == 4.0


@four_ways
async def test_a_group_can_have_one_of_the_two_or_no_source(world: World) -> None:
    done: list[str] = []

    class Opens(SourceGroup):
        if world.is_async:

            async def open(self) -> None:
                done.append("open")
        else:

            def open(self) -> None:
                done.append("open")

    class Closes(SourceGroup):
        if world.is_async:

            async def close(self) -> None:
                done.append("close")
        else:

            def close(self) -> None:
                done.append("close")

        @polled(interval=1.0)
        def one(self) -> int:
            done.append("one")
            return 1

    class Neither(Closes):
        close = None  # type: ignore[assignment]

    for group, does in (
        (Opens(), ["open"]),
        (Closes(), ["one", "close"]),
        (Neither(), ["one"]),
    ):
        poller = Poller(group, clock=world.clock)
        for _ in range(2):
            async with world.running(poller):
                await world.advance(0)
            assert done == does
            done.clear()


@pytest.mark.parametrize("opens_async", [False, True])
def test_one_of_the_two_can_be_async(opens_async: bool) -> None:
    done: list[str] = []

    class Half(SourceGroup):
        if opens_async:

            async def open(self) -> None:
                done.append(threading.current_thread().name)

            def close(self) -> None:
                done.append(threading.current_thread().name)
        else:

            def open(self) -> None:
                done.append(threading.current_thread().name)

            async def close(self) -> None:
                done.append(threading.current_thread().name)

        @polled(interval=10.0)
        def one(self) -> int:
            return 1

    with Half() as half:
        assert half.one.get(timeout=LIMIT).value == 1
    on_loop = [name == "aloy-polling-loop" for name in done]
    assert on_loop == [opens_async, not opens_async]
    assert "aloy-polling-loop" not in {each.name for each in threading.enumerate()}


def test_a_fetch_left_from_before_is_waited_for_with_no_close() -> None:
    class Opens(Robot):
        close = None

    robot = Opens(None)
    robot.reads.clear()
    poller = Poller(robot)
    with poller:
        wait_until(lambda: robot.reading == 1)
    robot.is_up = False
    with poller:
        assert robot.pose.refresh(timeout=LIMIT).value == "upright"
        assert robot.events == ["opening", "open"] * 2
        assert robot.reading == 1
        robot.reads.set()
        assert robot.battery.refresh(timeout=LIMIT).value == 80.0


@four_ways
async def test_on_fetch_hears_of_fetches_alone(world: World) -> None:
    heard: list[FetchEvent] = []
    robot = robot_of(world)
    robot.down = ConnectionError("no route")
    async with polling(world, robot, on_fetch=heard.append):
        await world.advance(0.5)
        assert heard == []
        robot.down = None
        await world.advance(0.5)
    assert {each.source for each in heard} == {robot.battery, robot.pose}


@pytest.mark.parametrize("made", [Robot, AsyncRobot])
def test_a_group_runs_its_connection_by_itself(made: type[Robot]) -> None:
    robot = made(None)
    for _ in range(2):
        with robot:
            assert robot.battery.refresh(timeout=LIMIT).value == 80.0
            assert robot.pose.refresh(timeout=LIMIT).value == "upright"
    assert robot.events == ["opening", "open", "close"] * 2
    assert robot.faults == []


@pytest.mark.parametrize("made", [Robot, AsyncRobot])
def test_a_poller_is_ready_once_its_groups_have_opened(made: type[Robot]) -> None:
    robot = made(None, open_timeout=LIMIT)
    down = ConnectionError("no route")
    robot.down = down
    robot.speed.push(0.0)
    with Poller(robot) as poller:
        assert not poller.wait_until_ready(0.05)
        assert robot.battery.latest().error is down
        robot.down = None
        assert poller.wait_until_ready(LIMIT)
        assert robot.battery.latest().value == 80.0


def test_a_task_that_open_starts_runs_until_close_ends_it() -> None:
    class Listens(SourceGroup):
        count: Source[int] = pushed()

        async def open(self) -> None:
            self.listener = asyncio.create_task(self.listen())

        async def close(self) -> None:
            self.was_done = self.listener.done()
            self.listener.cancel()

        async def listen(self) -> None:
            for each in itertools.count():
                self.count.push(each)
                await asyncio.sleep(0.001)

    group = Listens()
    with Poller(group):
        group.count.wait_for(lambda count: count > 3, timeout=LIMIT)
    assert group.was_done is False


@pytest.mark.parametrize("made", [Robot, AsyncRobot])
def test_groups_that_come_and_go_are_opened_and_closed_in_turn(
    made: type[Robot],
) -> None:
    robots = [made(None, name=f"spot-{each}") for each in range(4)]
    end = time.monotonic() + 0.5

    def come_and_go(robot: Robot, seed: int) -> None:
        for each in itertools.count(seed):
            if time.monotonic() > end:
                return
            poller.add(robot)
            if each % 3:
                robot.battery.get(timeout=LIMIT)
            time.sleep(each % 5 / 5000)
            poller.remove(robot)
            time.sleep(each % 4 / 5000)

    with Poller() as poller:
        threads = [
            threading.Thread(target=come_and_go, args=(robot, seed))
            for seed, robot in enumerate(robots)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    for robot in robots:
        turns = [each for each in robot.events if each in {"open", "close"}]
        assert turns == ["open", "close"] * (len(turns) // 2)
        assert len(turns) > 10
        assert robot.faults == []


def test_a_program_that_never_leaves_the_block_closes_its_groups() -> None:
    program = """
import asyncio, sys
from aloy.polling import Poller, SourceGroup, polled

class Robot(SourceGroup):
    def close(self): print("closed", self.name)
    @polled(interval=1.0)
    def battery(self): return 80.0

class AsyncRobot(Robot):
    async def close(self): print("closed", self.name)

pollers = [Poller(Robot(name="a")), Poller(AsyncRobot(name="b"))]
for poller in pollers:
    poller.__enter__()
    poller.wait_until_ready(60.0)

async def main():
    for robot in (Robot(name="c"), AsyncRobot(name="d")):
        pollers.append(Poller(robot))
        await pollers[-1].__aenter__()
        await pollers[-1].wait_until_ready_async(60.0)

asyncio.run(main())
"""
    ran = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=LIMIT
    )
    assert sorted(ran.stdout.split("\n")) == ["", "closed a", "closed b", "closed c"]
    # Its loop has gone, so nothing can run there.
    told = ran.stderr.split("\n")
    assert "group 'd' was not closed: its event loop has ended" in told


def test_a_mistake_in_either_is_told_as_the_class_is_made() -> None:
    def takes_host() -> None:
        class Takes(SourceGroup):
            def open(self, host: str) -> None: ...

    def takes_nothing() -> None:
        class Nothing(SourceGroup):
            def close() -> None: ...  # type: ignore[misc]

    def is_no_method() -> None:
        class Flag(SourceGroup):
            open = True

    def is_a_source() -> None:
        class Gate(SourceGroup):
            open: Source[bool] = pushed()

    for make, text in (
        (
            takes_host,
            r"Takes\.open\(self, host: .*gives it nothing but self\. Write it",
        ),
        (takes_nothing, r"Nothing\.close\(\) .*Write it as def close\(self\)"),
        (is_no_method, r"Flag\.open is True, and a poller calls it\. Write it as def"),
        (is_a_source, r"Gate declares a source called 'open'.*such as 'is_open'"),
    ):
        with pytest.raises(TypeError, match=text):
            make()


@pytest.mark.parametrize("name", ["open_timeout", "close_timeout"])
def test_a_limit_is_a_number_of_seconds(name: str) -> None:
    for wrong, kind in ((0, ValueError), (-1.0, ValueError), ("5", TypeError)):
        with pytest.raises(kind, match=name):
            SourceGroup(**{name: wrong})


def test_a_plain_method_that_returns_an_awaitable_is_told(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = ManualClock()

    async def connect() -> None: ...

    class Forgets(Robot):
        def open(self) -> Any:
            if self.down is not None:
                return connect()
            return super().open()

        def close(self) -> Any:
            super().close()
            return connect()

    robot = Forgets(clock)
    robot.down = ConnectionError()
    with Poller(robot, clock=clock):
        clock.advance(0)
        error = robot.battery.latest().error
        assert isinstance(error, TypeError)
        assert "the open of group 'spot' is a plain method that returned" in str(error)
        robot.down = None
        clock.advance(1.0)
    told = [each for each in caplog.records if each.name == "aloy.polling"]
    exc_info = told[-1].exc_info
    assert exc_info is not None
    assert "the close of group 'spot' is a plain method" in str(exc_info[1])
