"""What a type checker sees of tick. Checked by mypy, never run."""

from typing import assert_type

from aloy.concurrency import Channel, tick


def a_tick_is_a_channel_of_times() -> None:
    assert_type(tick(1), Channel[float])
    assert_type(tick(0.5).receive(), float)


async def a_task_can_wait_for_it() -> None:
    assert_type(await tick(0.5).receive_async(), float)


def a_test_can_pass_a_channel_in_its_place(heartbeat: Channel[float]) -> None:
    heartbeat.send(1.0)


def mismatches_are_refused() -> None:
    tick()  # type: ignore[call-arg]
    tick("1")  # type: ignore[arg-type]
