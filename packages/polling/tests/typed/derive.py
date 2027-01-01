"""What a type checker makes of a derived source. Nothing runs this file."""

from functools import partial
from typing import Any, NamedTuple, assert_type

from aloy.polling import Reading, Source, derive


class Pose(NamedTuple):
    x: float
    y: float


def estimate_range(battery: float, pose: Pose) -> int:
    return round(battery * pose.x)


def scale(factor: int, level: float) -> float:
    return factor * level


class Robot:
    def describe(self, battery: float, pose: Pose) -> str:
        return f"{battery} {pose}"


def takes_any_number(*values: float) -> float:
    return sum(values)


def uses(
    battery: Source[float],
    pose: Source[Pose],
    state: Source[dict[str, int]],
    robot: Robot,
) -> None:
    left = derive(estimate_range, battery, pose)
    assert_type(left, Source[int])
    assert_type(left.latest(), Reading[int])
    assert_type(derive(partial(scale, 2), battery), Source[float])
    assert_type(derive(lambda message: message["charge"], state), Source[int])
    assert_type(
        derive(lambda b, p: (b, p.x), battery, pose), Source[tuple[float, float]]
    )
    assert_type(derive(robot.describe, battery, pose, name="robot"), Source[str])
    assert_type(derive(str, derive(round, battery)), Source[str])
    assert_type(derive(lambda a, b, c: [a, c], left, pose, left), Source[list[int]])
    assert_type(
        derive(lambda a, b, c, d: d, left, left, left, pose),
        Source[Pose],
    )
    five = derive(takes_any_number, battery, battery, battery, battery, battery)
    assert_type(five, Source[float])
    anything: Source[Any] = Source(name="anything")
    assert_type(derive(estimate_range, battery, anything), Source[int])

    derive(estimate_range, pose, battery)  # type: ignore[arg-type]
    derive(estimate_range, battery)  # type: ignore[arg-type]
    derive(estimate_range)  # type: ignore[call-overload]
    derive(battery, estimate_range)  # type: ignore[call-overload]
    left.push("far")  # type: ignore[arg-type]
