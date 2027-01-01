"""What a type checker makes of a source. mypy checks this file; nothing runs it."""

from datetime import UTC, datetime
from functools import partial
from typing import Any, assert_type

from aloy.polling import Fetched, ManualClock, Poller, Reading, Source


def read_level() -> float:
    return 81.5


async def read_level_async() -> float:
    return 81.5


def read_joint(name: str) -> int:
    return len(name)


def read_pose() -> Fetched[tuple[float, float]]:
    return Fetched((1.0, 2.0), age=0.5)


async def read_pose_async() -> Fetched[tuple[float, float]]:
    return Fetched((1.0, 2.0), age=0.5)


def read_named(name: str) -> Fetched[str]:
    return Fetched(name, age=0.5)


def read_anything() -> Any: ...


def comes_with_an_age() -> None:
    # The value is what is in the Fetched, and not the Fetched.
    assert_type(Source(read_pose, interval=1.0), Source[tuple[float, float]])
    assert_type(Source(read_pose_async, interval=1.0), Source[tuple[float, float]])
    assert_type(Source(partial(read_named, "r1"), interval=1.0), Source[str])
    assert_type(Source(lambda: Fetched(1.5, age=2), interval=1.0), Source[float])
    assert_type(Source(read_anything, interval=1.0), Source[Any])
    # It cannot change, so one of an int serves where a float is wanted.
    count: Fetched[int] = Fetched(1, age=0)
    number: Fetched[float] = count
    number.age = 1.0  # type: ignore[misc]
    Fetched(1)  # type: ignore[call-arg]


async def uses_async(source: Source[int]) -> None:
    assert_type(await source.get_async(max_age=1.0), Reading[int])
    assert_type(await source.refresh_async(timeout=None), Reading[int])
    reading = await source.wait_for_async(lambda count: count > 3, timeout=None)
    assert_type(reading, Reading[int])
    assert_type(await Poller(source).wait_until_ready_async(5.0), bool)
    async for reading in source.updates():
        assert_type(reading, Reading[int])
    async with source.updates(changed=True) as readings:
        assert_type(await anext(readings), Reading[int])


def uses() -> None:
    blocking = Source(read_level, interval=1.0)
    assert_type(blocking, Source[float])
    assert_type(blocking.latest(), Reading[float])

    # The value is what the coroutine returns, and not the coroutine.
    awaited = Source(read_level_async, interval=1.0)
    assert_type(awaited, Source[float])
    assert_type(awaited.latest().value, float)

    assert_type(Source(partial(read_joint, "elbow"), interval=1.0), Source[int])
    assert_type(Source(lambda: "ready", interval=1.0), Source[str])

    assert_type(blocking.get(max_age=1, timeout=0.5), Reading[float])
    assert_type(blocking.refresh(), Reading[float])
    blocking.get(1.0)  # type: ignore[call-arg]
    assert_type(blocking.wait_for(float.is_integer, timeout=1.0), Reading[float])
    blocking.wait_for(float.is_integer)  # type: ignore[call-arg]
    blocking.wait_for(str.isdigit, timeout=1.0)  # type: ignore[arg-type]

    pushed: Source[float] = Source(name="temperature", fresh_for=5.0, expires_after=9.0)
    pushed.push(21.5, at=datetime.now(UTC))
    pushed.push("21.5")  # type: ignore[arg-type]
    history: list[Reading[float]] = []
    with pushed.subscribe(history.append, changed=True) as subscription:
        subscription.close()
    pushed.subscribe(read_joint)  # type: ignore[arg-type]
    assert_type(Source[int](), Source[int])
    Source(interval=1.0)  # type: ignore[call-overload]
    Source(read_level)  # type: ignore[call-overload]

    clock = ManualClock()
    with Poller(blocking, awaited, clock=clock) as poller:
        assert_type(poller, Poller)
        assert_type(poller.wait_until_ready(timeout=1.0), bool)

    Poller(read_level)  # type: ignore[arg-type]
    Poller(blocking, clock=1.0)  # type: ignore[arg-type]
    Source(1.0, interval=1.0)  # type: ignore[call-overload]
