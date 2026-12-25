"""What a type checker makes of a source. mypy checks this file; nothing runs it."""

from functools import partial
from typing import assert_type

from aloy.polling import ManualClock, Poller, Reading, Source


def read_level() -> float:
    return 81.5


async def read_level_async() -> float:
    return 81.5


def read_joint(name: str) -> int:
    return len(name)


async def uses_async(source: Source[int]) -> None:
    assert_type(await source.get_async(max_age=1.0), Reading[int])
    assert_type(await source.refresh_async(timeout=None), Reading[int])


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

    clock = ManualClock()
    with Poller(blocking, awaited, clock=clock) as poller:
        assert_type(poller, Poller)

    Poller(read_level)  # type: ignore[arg-type]
    Poller(blocking, clock=1.0)  # type: ignore[arg-type]
    Source(1.0, interval=1.0)  # type: ignore[call-overload]
