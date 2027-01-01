"""Sources that a class declares, and pollers that run its instances."""

import asyncio
import copy
import gc
import pickle
import re
import threading
import time
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial, wraps
from typing import Any

import pytest

from aloy.polling import (
    Fetched,
    ManualClock,
    Poller,
    Source,
    SourceGroup,
    derive,
    derived,
    polled,
    pushed,
    snapshot,
)

from .worlds import HOUR, LIMIT, Upstream, World, four_ways, wait_until


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


class Robot(SourceGroup):
    """A device with one source of each kind."""

    speed: Source[float] = pushed(fresh_for=5.0)

    def __init__(self, upstream: Upstream, name: str | None = None) -> None:
        super().__init__(name=name)
        self.upstream = upstream

    @polled(interval=10.0, timeout=2.0)
    def battery(self) -> Any:
        """Give the charge, from 0 to 100."""
        return self.upstream()

    @derived(battery, speed)
    def range_left(self, battery: float, speed: float) -> float:
        return battery * speed


class AsyncRobot(Robot):
    @polled(interval=10.0, timeout=2.0)
    async def battery(self) -> Any:
        return await self.upstream()


def robot_of(world: World, name: str | None = None) -> Robot:
    return (AsyncRobot if world.is_async else Robot)(world.upstream(), name)


@four_ways
async def test_each_instance_has_sources_of_its_own(world: World) -> None:
    first, second = robot_of(world, "spot-1"), robot_of(world, "spot-2")
    second.upstream.fails = ConnectionError("no route")
    async with world.polling(first, second) as poller:
        await world.advance(0)
        first.speed.push(2.0)
        second.speed.push(3.0)
        assert first.range_left.latest().value == 2.0
        assert isinstance(second.range_left.latest().error, ConnectionError)
        second.upstream.fails = None
        await world.advance(10.0)
        assert (await world.call(first.range_left, "get")).value == 4.0
        assert second.range_left.latest().value == 6.0
        assert list(poller.health().sources) == [
            "spot-1.speed",
            "spot-1.battery",
            "spot-2.speed",
            "spot-2.battery",
        ]
    assert first.upstream.calls == second.upstream.calls == [0.0, 10.0]
    assert first.battery is first.battery is not second.battery
    assert first.range_left.name == "spot-1.range_left"


@four_ways
async def test_a_group_is_added_and_removed_whole(world: World) -> None:
    loose: Source[int] = Source()
    robot = robot_of(world)
    async with world.polling(loose) as poller:
        await world.advance(5.0)
        poller.add(robot)
        poller.add(robot)  # which it has
        assert repr(poller) == "<Poller of 3 sources, running>"
        await world.advance(10.0)
        assert robot.upstream.calls == [5.0, 15.0]
        poller.remove(robot)
        assert repr(poller) == "<Poller of 1 source, running>"
        await world.advance(20.0)
        assert robot.upstream.calls == [5.0, 15.0]
        assert robot.battery.latest().age == 20.0
        with pytest.raises(KeyError, match=r"no group 'A?s?y?n?c?Robot' to remove"):
            poller.remove(robot)
        # It can be run again, by the same poller or another.
        poller.add(robot)
        await world.advance(0)
        assert robot.upstream.calls == [5.0, 15.0, 35.0]


def test_a_stopped_poller_can_be_given_a_group(clock: ManualClock) -> None:
    kept, gone = Robot(Upstream(clock)), Robot(Upstream(clock))
    poller = Poller(gone, clock=clock)
    poller.add(kept)
    poller.remove(gone)
    with poller:
        clock.advance(0)
    with poller:
        clock.advance(0)
    assert (kept.upstream.calls, gone.upstream.calls) == ([0.0, 0.0], [])


def test_a_group_that_cannot_be_added_changes_nothing(clock: ManualClock) -> None:
    robot, loose = Robot(Upstream(clock)), Robot(Upstream(clock))
    with Poller(robot, clock=clock), Poller(loose, clock=clock) as second:
        with pytest.raises(RuntimeError, match=r"'Robot.speed' is run by another"):
            second.add(robot)
        assert repr(second) == "<Poller of 2 sources, running>"
        with pytest.raises(KeyError, match="no group 'Robot'"):
            second.remove(robot)
        clock.advance(10.0)
    assert robot.upstream.calls == loose.upstream.calls == [0.0, 10.0]


def test_what_was_claimed_is_given_up_if_a_later_one_is_not() -> None:
    robot = Robot(Upstream(ManualClock()))
    other = object()
    robot.battery._claim(other, robot.battery._held.clock)
    with Poller() as poller:
        with pytest.raises(RuntimeError, match=r"'Robot.battery' is run by another"):
            poller.add(robot)
        assert robot.battery._poller is other
        robot.battery._release()
        assert robot.speed._poller is None
        poller.add(robot)
        assert robot.speed._poller is robot.battery._poller is poller


class Site(SourceGroup):
    """Each of its fetches needs what another has fetched."""

    def __init__(self) -> None:
        super().__init__()
        self.tokens = 0

    @polled(interval=HOUR)
    def report(self) -> str:
        return f"report by {self.token.get().value}"

    @polled(interval=HOUR)
    async def status(self) -> str:
        return f"status by {(await self.token.get_async()).value}"

    @polled(interval=HOUR)
    def token(self) -> str:
        self.tokens += 1
        return f"token {self.tokens}"


@pytest.mark.parametrize("on_loop", [False, True])
def test_a_fetch_can_ask_for_another_of_its_group_at_once(on_loop: bool) -> None:
    """No fetch of a group begins before its other sources can be asked."""
    site, other = Site(), Site()
    join = site.token._join

    def join_late(*args: Any) -> None:
        # The last to be added, while a fetch of the others could begin.
        time.sleep(0.05)
        join(*args)

    site.token._join = join_late  # type: ignore[method-assign]

    def check() -> None:
        readings = site.report.latest(), site.status.latest()
        values = [each.value_or(each.error) for each in readings]
        assert values == ["report by token 1", "status by token 1"]

    async def main() -> None:
        async with Poller(other) as poller:
            assert await poller.wait_until_ready_async(LIMIT)
            await asyncio.to_thread(poller.add, site)
            assert await poller.wait_until_ready_async(LIMIT)
            check()

    if on_loop:
        return asyncio.run(main())
    with Poller(other) as poller:
        assert poller.wait_until_ready(LIMIT)
        poller.add(site)
        assert poller.wait_until_ready(LIMIT)
        check()


def test_removing_a_group_leaves_no_failure_behind() -> None:
    """A fetch that waits for another of the group is let go as it is dropped."""
    begun, free = threading.Event(), threading.Event()

    class Slow(SourceGroup):
        @polled(interval=HOUR)
        def token(self) -> str:
            assert free.wait(LIMIT)
            return "token"

        @polled(interval=HOUR)
        def report(self) -> str:
            begun.set()
            return self.token.get().value

    slow = Slow()
    detach = slow.token._detach

    def detach_late() -> None:
        # By now the call that waits for the token has been told that none comes.
        wait_until(lambda: slow.report._running is None)
        detach()

    slow.token._detach = detach_late  # type: ignore[method-assign]
    with Poller(slow) as poller:
        assert begun.wait(LIMIT)
        wait_until(lambda: len(slow.token._ears) == 1)
        poller.remove(slow)
        assert slow.report.latest().error is None
        free.set()


@pytest.mark.parametrize("name", ["battery", "speed", "range_left"])
def test_a_source_of_a_group_is_not_run_alone(clock: ManualClock, name: str) -> None:
    robot = Robot(Upstream(clock), "spot-3")
    source = getattr(robot, name)
    with pytest.raises(TypeError, match=f"'spot-3.{name}' is one of group 'spot-3'"):
        Poller(source)
    poller = Poller(robot, clock=clock)
    for change in (poller.add, poller.remove):
        with pytest.raises(TypeError, match=r"runs a group whole. Give it the group"):
            change(source)


def test_what_is_computed_from_a_group_is_not_run(clock: ManualClock) -> None:
    robot, loose = Robot(Upstream(clock), "spot-3"), Source[int](name="loose")
    both = derive(lambda *values: values, robot.battery, robot.speed, loose)
    with pytest.raises(TypeError, match=r"computed from: group 'spot-3', 'loose'$"):
        Poller(both)


def test_a_group_with_nothing_to_poll_runs_once_at_a_time() -> None:
    class Empty(SourceGroup):
        pass

    empty = Empty()
    for _ in range(2):
        already = pytest.raises(RuntimeError, match="its own with block already")
        with empty, already, empty:
            raise AssertionError("it runs already")


@four_ways
async def test_a_group_runs_itself(world: World) -> None:
    asked = threading.Event()

    class Lamp(SourceGroup):
        @polled(interval=HOUR)
        def lit(self) -> bool:
            asked.set()
            return True

    lamp = Lamp()
    for _ in range(2):
        asked.clear()
        if world.on_loop:
            async with lamp as entered:
                assert entered is lamp
                assert (await lamp.lit.refresh_async(timeout=LIMIT)).value
                with pytest.raises(RuntimeError, match="its own with block already"):
                    async with lamp:
                        raise AssertionError("it runs already")
                assert lamp.lit.health().state == "ok"
        else:
            with lamp as entered:
                assert entered is lamp
                assert lamp.lit.refresh(timeout=LIMIT).value
                with pytest.raises(RuntimeError, match="its own with block"), lamp:
                    raise AssertionError("it runs already")
                assert lamp.lit.health().state == "ok"
        assert asked.is_set()
        assert lamp.lit.health().state == "stopped"
        async with world.polling(lamp):
            for _ in range(2):
                with pytest.raises(RuntimeError, match="is run by another poller"):
                    if world.on_loop:
                        await lamp.__aenter__()
                    else:
                        lamp.__enter__()


# What a subclass does to it.


def test_what_is_derived_follows_a_source_that_a_subclass_replaces(
    clock: ManualClock,
) -> None:
    class FakeRobot(Robot):
        battery = pushed()

        @derived(Robot.range_left)
        def is_near(self, range_left: float) -> bool:
            return range_left < 5.0

    fake, real = FakeRobot(Upstream(clock)), Robot(Upstream(clock))
    with Poller(fake, real, clock=clock):
        clock.advance(0)
        for robot in (fake, real):
            robot.speed.push(2.0)
        fake.battery.push(50.0)
        assert fake.range_left.latest().value == 100.0
        assert fake.is_near.latest().value is False
        assert real.range_left.latest().value == 2.0
    assert fake.upstream.calls == []


def test_a_fetch_can_add_to_the_one_it_replaces(clock: ManualClock) -> None:
    class Doubled(Robot):
        @polled(interval=1.0)
        def battery(self) -> float:
            return 2 * float(Robot.battery.fetch(self))

        @derived(battery, Robot.speed)
        def range_left(self, battery: float, speed: float) -> float:
            return 1 + Robot.range_left.function(self, battery, speed)

        def tell(self) -> tuple[Any, ...]:
            # What is not replaced is the instance's own, by super() too.
            return super().speed, self.speed

    robot = Doubled(Upstream(clock))
    first, second = robot.tell()
    assert first is second
    robot.speed.push(3.0)
    with Poller(robot, clock=clock):
        clock.advance(1.0)
    assert robot.battery.latest().value == 4
    assert robot.range_left.latest().value == 13.0


def test_super_of_what_is_replaced_says_what_to_call() -> None:
    class Twice(Robot):
        speed = pushed()

        @polled(interval=1.0)
        def battery(self) -> Any:
            return super().battery

        @derived(battery, speed)
        def range_left(self, battery: float, speed: float) -> Any:
            return super().range_left

        def tell(self) -> Any:
            return super().speed

    twice = Twice(Upstream(ManualClock()))
    battery = (
        r"Twice replaces <polled Robot\.battery>.* call Robot\.battery\.fetch\(self"
    )
    with pytest.raises(AttributeError, match=battery):
        Twice.battery.fetch(twice)
    with pytest.raises(
        AttributeError, match=r"Robot\.range_left\.function\(self, \.\.\."
    ):
        Twice.range_left.function(twice, 1.0, 2.0)
    with pytest.raises(AttributeError, match=r"Use self\.speed, which is the one"):
        twice.tell()


def test_a_fetched_source_can_be_replaced_with_a_computed_one() -> None:
    class Smooth(Robot):
        raw: Source[float] = pushed()

        @derived(raw)
        def halved(self, raw: float) -> float:
            return raw / 2

        # In the class that this inherits from, it is above all of its inputs.
        @derived(halved)
        def battery(self, halved: float) -> float:
            return halved + 1

    robot = Smooth(Upstream(ManualClock()))
    robot.raw.push(10.0)
    robot.speed.push(3.0)
    assert robot.range_left.latest().value == 18.0


def test_a_source_can_be_replaced_with_something_else() -> None:
    class Mute(Robot):
        range_left = None

        def battery(self) -> str:
            return "no source"

    mute = Mute(Upstream(ManualClock()))
    assert (mute.battery(), mute.range_left) == ("no source", None)
    mute.range_left = 3
    assert list(Poller(mute).health().sources) == ["Mute.speed"]


def test_a_class_can_have_sources_from_several(clock: ManualClock) -> None:
    class Warm:
        """One that is no group itself."""

        unit = "K"

        def __init_subclass__(cls, unit: str = "C", **settings: Any) -> None:
            super().__init_subclass__(**settings)
            cls.unit = unit

        @polled(interval=1.0)
        def warmth(self) -> float:
            return 20.0

    class Damp(SourceGroup):
        damp: Source[float] = pushed()

    class House(Damp, Warm, unit="F"):
        @derived(Warm.warmth, Damp.damp)
        def feels(self, warmth: float, damp: float) -> float:
            return warmth + damp

    house = House()
    house.damp.push(0.5)
    with Poller(house, clock=clock):
        clock.advance(0)
        assert house.feels.latest().value == 20.5
    assert house.unit == "F"
    with pytest.raises(TypeError, match=r"which .*Warm is not. Write class Warm\(Sour"):
        _ = Warm().warmth


def test_an_abstract_source_has_to_be_declared() -> None:
    class Device(SourceGroup, ABC):
        @polled(interval=1.0)
        @abstractmethod
        def battery(self) -> float: ...

    class Lamp(Device):
        @polled(interval=5.0)
        def battery(self) -> float:
            return 1.0

    with pytest.raises(TypeError, match="abstract"):
        Device()  # type: ignore[abstract]
    assert "every 5.0 s" in repr(Lamp().battery)


@pytest.mark.parametrize("frozen", [False, True])
def test_a_dataclass_can_be_a_group(frozen: bool) -> None:
    @dataclass(frozen=frozen)
    class Lamp(SourceGroup):
        address: str
        name: str = "lamp"
        lit: Source[bool] = pushed()  # noqa: RUF009  # Each has its own all the same.

        def __post_init__(self) -> None:
            super().__init__(name=self.name)

    first, second = Lamp("a"), Lamp("a", "hall")
    first.lit.push(True)
    assert (first.lit.latest().value, second.lit.latest().status) == (True, "empty")
    assert second.lit.name == "hall.lit"
    # It has no hash, and a poller runs it all the same.
    with Poller(first) as poller:
        poller.add(second)
        poller.remove(first)
        assert list(poller.health().sources) == ["hall.lit"]


def test_a_declaration_is_refused_on_an_instance() -> None:
    @dataclass(slots=True)
    class Slotted(SourceGroup):
        lit: Source[bool] = pushed()  # noqa: RUF009

    class Late(SourceGroup):
        def __init__(self) -> None:
            super().__init__()
            self.lit = pushed()

    for make in (Slotted, Late):
        with pytest.raises(TypeError, match=r"'lit' of this .* belongs on the class\."):
            make()


# What it is made of.


def test_the_class_has_what_was_declared(clock: ManualClock) -> None:
    robot = Robot(Upstream(clock), "spot-3")
    assert repr(Robot.battery) == "<polled Robot.battery>"
    assert repr(Robot.speed) == "<pushed Robot.speed>"
    assert repr(Robot.range_left) == "<derived Robot.range_left>"
    assert Robot.battery.__doc__ == "Give the charge, from 0 to 100."
    assert Site.token.fetch(Site()) == "token 1"
    assert Robot.range_left.function(robot, 2.0, 3.0) == 6.0
    assert repr(robot) == "<Robot 'spot-3'>"
    assert robot.name == "spot-3"


def test_every_setting_reaches_the_source() -> None:
    class Lamp(SourceGroup):
        @polled(
            interval=10.0,
            timeout=2.0,
            idle_timeout=30.0,
            cooldown=1.0,
            fresh_for=15.0,
            expires_after=60.0,
        )
        def lit(self) -> bool:
            return True

        dimmed = pushed(fresh_for=5.0, expires_after=7.0)

    def settings(source: Source[Any]) -> list[Any]:
        names = "_interval _timeout _idle_after _cooldown _fresh_for _expires_after"
        return [getattr(source, name) for name in names.split()]

    lamp = Lamp()
    loose = Source(
        bool,
        interval=10.0,
        timeout=2.0,
        idle_timeout=30.0,
        cooldown=1.0,
        fresh_for=15.0,
        expires_after=60.0,
    )
    assert settings(lamp.lit) == settings(loose)
    assert settings(lamp.dimmed) == settings(Source(fresh_for=5.0, expires_after=7.0))


def test_a_source_of_no_group_can_be_an_input(clock: ManualClock) -> None:
    weather: Source[float] = Source(name="weather")

    class House(SourceGroup):
        warmth: Source[float] = pushed()

        @derived(warmth, weather)
        def difference(self, warmth: float, weather: float) -> float:
            return warmth - weather

    houses = [House(name=name) for name in ("north", "south")]
    weather.push(5.0)
    houses[0].warmth.push(20.0)
    houses[1].warmth.push(25.0)
    assert [house.difference.latest().value for house in houses] == [15.0, 20.0]
    # It is no source of the group, and another poller may run it.
    assert list(Poller(*houses, weather).health().sources) == [
        "north.warmth",
        "south.warmth",
        "weather",
    ]


def test_what_is_read_of_groups_is_read_as_of_any_source(clock: ManualClock) -> None:
    robots = [Robot(Upstream(clock), f"spot-{i}") for i in range(3)]
    total = derive(lambda *levels: sum(levels), *[each.battery for each in robots])
    with Poller(*robots, clock=clock):
        snap = snapshot(*[each.battery for each in robots], max_age=1.0)
        assert [snap[each.battery].value for each in robots] == [1, 1, 1]
        assert total.latest().value == 3


def test_a_method_can_be_wrapped(clock: ManualClock) -> None:
    def logged(method: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(method)
        def call(*args: Any) -> Any:
            calls.append(method.__name__)
            return method(*args)

        return call

    calls: list[str] = []
    often = polled(interval=1.0)

    class Lamp(SourceGroup):
        @often
        @logged
        def lit(self) -> int:
            return 1

        @often
        def dimmed(self) -> Fetched[int]:
            return Fetched(2, age=3.0)

        @derived(lit, dimmed)
        @logged
        def both(self, lit: int, dimmed: int) -> int:
            return lit + dimmed

        bound = often(partial(int, "7"))  # type: ignore[call-overload]

    lamp = Lamp()
    with Poller(lamp, clock=clock):
        clock.advance(0)
        assert lamp.both.latest().value == 3
        assert lamp.both.latest().age == 3.0
    assert calls == ["lit", "both"]


def test_a_group_that_is_dropped_is_freed() -> None:
    site = Site()
    with Poller() as poller:
        poller.add(site)
        assert poller.wait_until_ready(LIMIT)
        poller.remove(site)
        gone = weakref.ref(site)
        del site

        def is_freed() -> bool:
            gc.collect()
            return gone() is None

        # Once the thread that fetched it has let go.
        wait_until(is_freed)


# What is wrong with a class is said as it is made.


def test_a_setting_is_refused_where_it_is_written() -> None:
    with pytest.raises(ValueError, match="interval must be more than 0 seconds"):
        polled(interval=0.0)
    with pytest.raises(ValueError, match="cooldown must be at most the interval"):
        polled(interval=1.0, cooldown=2.0)
    with pytest.raises(ValueError, match="fresh_for must be more than 0 seconds"):
        pushed(fresh_for=-1.0)
    with pytest.raises(TypeError, match="interval"):
        polled(interval="10")  # type: ignore[arg-type]


def test_a_method_that_cannot_be_called_is_refused() -> None:
    often: Any = polled(interval=1.0)
    source: Any = Source()
    with pytest.raises(TypeError, match="'level' takes unit as well as self, and a"):

        @often
        def level(self: Any, unit: str) -> float: ...

    with pytest.raises(TypeError, match="'battery' takes unit, scale as well as self"):

        @often
        def battery(self: Any, unit: str, scale: float = 1.0) -> float: ...

    with pytest.raises(TypeError, match=r"takes no self.*Write it as def lit\(self\)"):

        @often
        def lit() -> bool: ...

    with pytest.raises(TypeError, match="values of 1 source: missing a required"):

        @derived(source)
        def missing(self: Any, a: int, b: int) -> int: ...

    with pytest.raises(TypeError, match="given one for each, in their order, after se"):

        @derived(source)
        def selfless(a: int) -> int: ...

    with pytest.raises(TypeError, match="'later' is an async function"):

        @derived(source)
        async def later(self: Any, a: int) -> int: ...

    for declare in (often, derived(source)):
        for wrong in (staticmethod(len), classmethod(len), pushed(), 3, property(len)):
            with pytest.raises(TypeError, match="goes right above a method that takes"):
                declare(wrong)


def test_derived_is_refused_what_is_no_source() -> None:
    wrong: Any = derived
    with pytest.raises(TypeError, match="derived needs the sources whose values"):
        wrong()
    with pytest.raises(TypeError, match="derived takes sources, but was given <func"):

        class Lamp(SourceGroup):
            def lit(self) -> bool: ...

            @wrong(lit)
            def dark(self, lit: bool) -> bool: ...


def test_a_class_that_cannot_work_is_refused() -> None:
    with pytest.raises(TypeError, match=r"Lamp\.lit is a Source, which every instance"):

        class Lamp(SourceGroup):
            lit: Source[bool] = Source()

    with pytest.raises(TypeError, match="declares a source called 'name'"):

        class Named(SourceGroup):
            name = pushed()

    with pytest.raises(TypeError, match="given a second name, 'level'"):

        class Twice(SourceGroup):
            lit = pushed()
            level = lit

    with pytest.raises(TypeError, match=r"Other\.far is derived from <polled Robot.ba"):

        class Other(SourceGroup):
            battery = pushed()

            @derived(Robot.battery)
            def far(self, battery: float) -> bool: ...

    with pytest.raises(TypeError, match=r"from 'battery', which .*Mute replaces with"):

        class Mute(Robot):
            battery = None  # type: ignore[assignment]

    circle = r"itself: (battery from range_left from battery|range_left from battery f)"
    with pytest.raises(TypeError, match=circle):

        class Circle(Robot):
            @derived(Robot.range_left)
            def battery(self, range_left: float) -> float: ...


def test_an_instance_says_what_is_wrong() -> None:
    class Forgets(SourceGroup):
        lit: Source[bool] = pushed()

        def __init__(self, early: bool) -> None:
            if early:
                self.lit.push(True)

    early: Any = Forgets
    message = r"Forgets has no sources yet. Its __init__ has to call super\(\)"
    for use in (
        lambda: early(True),
        lambda: early(False).lit,
        lambda: Poller(early(False)),
        lambda: early(False).__enter__(),
    ):
        with pytest.raises(RuntimeError, match=message):
            use()
    assert "with no sources yet" in repr(early(False))
    robot = Robot(Upstream(ManualClock()))
    with pytest.raises(RuntimeError, match="twice"):
        SourceGroup.__init__(robot)
    wrong: Any = Poller
    with pytest.raises(TypeError, match=r"was given the class\. Make one first"):
        wrong(Robot)
    with pytest.raises(TypeError, match="runs Source and SourceGroup objects"):
        wrong(3)


def test_a_source_is_not_set() -> None:
    robot: Any = Robot(Upstream(ManualClock()))
    source = robot.battery
    message = "'battery' is a source of this Robot, and cannot be set to 80.0. Give"
    with pytest.raises(AttributeError, match=re.escape(message)):
        robot.battery = 80.0
    with pytest.raises(AttributeError, match="It is computed, so push to what"):
        robot.range_left = 80.0
    assert robot.battery is source
    robot.upstream = None
    robot.name = "another"
    assert robot.battery.name == "Robot.battery"
    del robot.battery
    with pytest.raises(AttributeError, match=r"has no source for <polled Robot.batt"):
        _ = robot.battery


def test_a_group_does_not_pickle_or_copy() -> None:
    robot = Robot(Upstream(ManualClock()))
    for send in (pickle.dumps, copy.copy, copy.deepcopy):
        with pytest.raises(TypeError, match="Robot is a SourceGroup, which cannot be"):
            send(robot)
