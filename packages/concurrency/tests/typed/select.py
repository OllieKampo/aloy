"""What a type checker sees of select. Checked by mypy, never run."""

from typing import Any, assert_type

from aloy.concurrency import CancelToken, Channel, select, tick


def the_value_has_the_type_that_every_channel_shares(
    first: Channel[str], second: Channel[str], stop: CancelToken
) -> None:
    source, value = select(first, second)
    assert_type(value, str)
    source, value = select(first, stop, timeout=1)
    assert_type(value, str)
    if source is first:
        assert_type(value, str)
    [*channels] = [first, second]
    source, value = select(*channels)
    assert_type(value, str)


def the_value_is_any_if_the_types_differ(
    commands: Channel[str], results: Channel[int], stop: CancelToken
) -> None:
    source, value = select(commands, results, tick(1.0), stop)
    assert_type(value, Any)
    if source is commands:
        takes_text(value)
    elif source is results:
        takes_a_number(value)


def ticks_and_tokens_alone_give_a_time(stop: CancelToken) -> None:
    _, due = select(tick(1.0), stop)
    assert_type(due, float)


def takes_text(value: str) -> None: ...


def takes_a_number(value: int) -> None: ...


def mismatches_are_refused(channel: Channel[str]) -> None:
    select([channel])  # type: ignore[call-overload]
    select(channel, 1.0)  # type: ignore[call-overload]
    _, value = select(channel)
    takes_a_number(value)  # type: ignore[arg-type]
