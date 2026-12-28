"""What a type checker sees of Channel. Checked by mypy, never run.

`just types` runs mypy over this folder in strict mode. Each expected error
is marked with its code, and strict mode fails on a mark that no longer
matches an error, so the refusals are checked as well as the types.
"""

from typing import Literal, assert_type

from aloy.concurrency import Channel


def values_come_back_as_the_type_that_was_sent() -> None:
    channel: Channel[str] = Channel(capacity=10)
    channel.send("a", timeout=1)
    assert_type(channel.receive(), str)
    assert_type(channel.receive(timeout=0.5), str)
    assert_type(channel.receive_many(10), list[str])
    assert_type(channel.closed, bool)
    assert_type(len(channel), int)
    assert_type(list(channel), list[str])
    for value in channel:
        assert_type(value, str)


async def the_calls_for_asyncio_have_the_same_types(channel: Channel[str]) -> None:
    await channel.send_async("a", timeout=1)
    assert_type(await channel.receive_async(timeout=0.5), str)
    assert_type(await channel.receive_many_async(10), list[str])
    async for value in channel:
        assert_type(value, str)
    await channel.send_async(1)  # type: ignore[arg-type]


def a_channel_can_name_its_type_when_it_is_made() -> None:
    assert_type(Channel[int](), Channel[int])
    assert_type(Channel[int](1, overflow="drop_oldest"), Channel[int])


def settings_can_come_from_variables(
    capacity: int | None, overflow: Literal["wait", "drop_oldest"]
) -> None:
    Channel[int](capacity)
    Channel[int](5, overflow=overflow)


def mismatches_are_refused(channel: Channel[str]) -> None:
    channel.send(1)  # type: ignore[arg-type]
    channel.receive(1.0)  # type: ignore[call-arg]
    Channel[int](1, overflow="drop")  # type: ignore[call-overload]


def dropping_needs_a_capacity(capacity: int | None) -> None:
    Channel[int](overflow="drop_oldest")  # type: ignore[call-overload]
    Channel[int](capacity, overflow="drop_oldest")  # type: ignore[call-overload]
