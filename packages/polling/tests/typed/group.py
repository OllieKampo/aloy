"""What a type checker makes of a group of sources. Nothing runs this file."""

from typing import NamedTuple, assert_type

from aloy.polling import (
    Fetched,
    Poller,
    Reading,
    Source,
    SourceGroup,
    derived,
    polled,
    pushed,
    snapshot,
)


class Pose(NamedTuple):
    x: float
    y: float


class Robot(SourceGroup):
    speed: Source[float] = pushed(fresh_for=5.0)

    def __init__(self, level: float) -> None:
        super().__init__(name="spot-3")
        self.level = level

    @polled(interval=10.0, timeout=2.0)
    def battery(self) -> float:
        return self.level

    @polled(interval=0.05)
    async def pose(self) -> Pose:
        return Pose(1.0, 2.0)

    @polled(interval=1.0)
    async def fleet(self) -> Fetched[dict[str, int]]:
        return Fetched({"jobs": 1}, age=2.0)

    @polled(interval=1.0)
    def log(self) -> Fetched[str]:
        return Fetched("", age=2.0)

    @derived(battery, pose)
    def range_left(self, battery: float, pose: Pose) -> int:
        return round(battery * pose.x)

    @derived(speed)
    def is_fast(self, speed: float) -> bool:
        return speed > self.level

    @derived(range_left, is_fast, battery)
    def of_three(self, left: int, is_fast: bool, battery: float) -> str:
        return f"{left} {is_fast} {battery}"

    @derived(range_left, is_fast, battery, pose)
    def of_four(self, left: int, is_fast: bool, battery: float, pose: Pose) -> bytes:
        return b""

    @derived(range_left, is_fast, battery, pose, speed)
    def of_any_number(self, *values: object) -> complex:
        return 1j


class FastRobot(Robot):
    @polled(interval=1.0)
    def battery(self) -> float:
        return 2 * Robot.battery.fetch(self)

    @derived(Robot.battery)
    def is_low(self, battery: float) -> bool:
        return battery < 10.0


class FakeRobot(Robot):
    battery = pushed()


def mistakes() -> None:
    # Most of these raise as the class is made.
    class Mistaken(SourceGroup):
        @polled(interval=10.0)
        def battery(self) -> float:
            return 81.5

        @derived(battery)  # type: ignore[arg-type]
        def wrong_type(self, battery: str) -> int:
            return 1

        @derived(battery)  # type: ignore[arg-type]
        def too_few(self) -> int:
            return 1

        @polled(interval=10.0)  # type: ignore[arg-type]
        def too_many(self, unit: str) -> float:
            return 81.5

    mistaken = Mistaken()
    mistaken.battery = 3.0  # type: ignore[assignment]
    mistaken.batery = 3.0  # type: ignore[attr-defined]


async def uses(robot: Robot, fast: FastRobot) -> None:
    assert_type(robot.battery, Source[float])
    assert_type(robot.battery.latest(), Reading[float])
    assert_type(robot.pose, Source[Pose])
    assert_type(robot.fleet, Source[dict[str, int]])
    assert_type(robot.log, Source[str])
    assert_type(robot.speed, Source[float])
    assert_type(robot.range_left, Source[int])
    assert_type(robot.is_fast, Source[bool])
    assert_type(robot.of_three, Source[str])
    assert_type(robot.of_four, Source[bytes])
    assert_type(robot.of_any_number, Source[complex])
    assert_type(fast.battery, Source[float])
    assert_type(fast.is_low, Source[bool])
    assert_type(snapshot(robot.pose, robot.battery)[robot.pose], Reading[Pose])
    assert_type(Robot.battery.fetch(robot), float)
    assert_type(await Robot.pose.fetch(robot), Pose)
    assert_type(Robot.range_left.function(robot, 1.0, Pose(1.0, 2.0)), int)
    with robot as entered, Poller(fast, Source[int]()) as poller:
        assert_type(entered, Robot)
        poller.add(FakeRobot(1.0))
    async with robot as entered:
        assert_type(entered, Robot)
