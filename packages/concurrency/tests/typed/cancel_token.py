"""What a type checker sees of CancelToken. Checked by mypy, never run."""

from typing import assert_type

from aloy.concurrency import CancelToken


def a_token_answers_with_plain_types(token: CancelToken) -> None:
    assert_type(CancelToken(timeout=2), CancelToken)
    assert_type(token.cancelled, bool)
    assert_type(token.remaining, float | None)
    assert_type(token.wait(1), bool)


async def a_task_has_the_same_answer(token: CancelToken) -> None:
    assert_type(await token.wait_async(1), bool)


def mismatches_are_refused(token: CancelToken) -> None:
    CancelToken(5.0)  # type: ignore[call-arg]
    CancelToken(timeout="5")  # type: ignore[arg-type]
    token.cancelled = True  # type: ignore[misc]
