"""CancelToken against the event that threads stop on today.

    just bench concurrency

- answers: one thread sets a token, and another waits for it and sets one of
  its own, which the first waits for. Each is made before the race and used
  once.
- many: one thread sets a token that eight threads wait on, and waits for each
  of them to set one of its own.
- answers of a task: a thread sets a token that an asyncio task waits for. The
  task sets one of its own, which the thread waits for.
- ask: a loop asks whether a token is set, as a worker does between jobs.
- make: a token is made, as for each request with a deadline.

The gate is ``threading.Event``: twice its speed with answers on Linux, with the
GIL and without it. The rest are reported whatever they show. An event has no deadline
and cannot be given to a ``select``. A task cannot wait for one, so the rival
there is ``asyncio.Event``, which a thread sets with ``call_soon_threadsafe``.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Coroutine
from typing import Any

import pytest

from aloy.concurrency import CancelToken

# How to make one, set it, wait for it and ask whether it is set.
Rival = tuple[
    Callable[[], Any],
    Callable[[Any], object],
    Callable[[Any], bool],
    Callable[[int], None],
]


def ask_token(times: int) -> None:
    token = CancelToken()
    for _ in range(times):
        assert not token.cancelled


def ask_event(times: int) -> None:
    event = threading.Event()
    for _ in range(times):
        assert not event.is_set()


Event = threading.Event
RIVALS: dict[str, Rival] = {
    "aloy": (CancelToken, CancelToken.cancel, CancelToken.wait, ask_token),
    "threading.Event": (Event, Event.set, Event.wait, ask_event),
}
ROUNDS = {"rounds": 9, "warmup_rounds": 1}


@pytest.mark.parametrize("rival", RIVALS)
@pytest.mark.parametrize(("threads", "times"), [(1, 2_000), (8, 200)])
def test_answers(benchmark: Any, threads: int, times: int, rival: str) -> None:
    make, set_, wait, _ = RIVALS[rival]

    def prepare() -> tuple[tuple[list[Any], list[list[Any]]], dict[str, Any]]:
        questions = [make() for _ in range(times)]
        return (questions, [[make() for _ in questions] for _ in range(threads)]), {}

    def race(questions: list[Any], answers: list[list[Any]]) -> None:
        def answer(mine: list[Any]) -> None:
            for question, answer in zip(questions, mine, strict=True):
                wait(question)
                set_(answer)

        workers = [threading.Thread(target=answer, args=(mine,)) for mine in answers]
        for worker in workers:
            worker.start()
        for question, *replies in zip(questions, *answers, strict=True):
            set_(question)
            for reply in replies:
                assert wait(reply)
        for worker in workers:
            worker.join()

    who = "answers" if threads == 1 else "many"
    benchmark.group = f"{who}, {times:,} times, {threads} waiting"
    benchmark.pedantic(race, setup=prepare, **ROUNDS)


def set_from_a_thread(loop: asyncio.AbstractEventLoop, event: asyncio.Event) -> None:
    loop.call_soon_threadsafe(event.set)


# How to make one that a task waits for, set it from a thread, and wait for it.
OnATask = tuple[
    Callable[[], Any],
    Callable[[asyncio.AbstractEventLoop, Any], object],
    Callable[[Any], Coroutine[Any, Any, bool]],
]
ON_A_TASK: dict[str, OnATask] = {
    "aloy": (CancelToken, lambda _, token: token.cancel(), CancelToken.wait_async),
    "threading.Event": (asyncio.Event, set_from_a_thread, asyncio.Event.wait),
}


@pytest.mark.parametrize("rival", RIVALS)
def test_answers_of_a_task(benchmark: Any, rival: str) -> None:
    make_answer, set_answer, wait_for_answer, _ = RIVALS[rival]
    make, set_, wait = ON_A_TASK[rival]

    async def race() -> None:
        questions = [(make(), make_answer()) for _ in range(1000)]
        loop = asyncio.get_running_loop()

        def ask() -> None:
            for question, answer in questions:
                set_(loop, question)
                assert wait_for_answer(answer)

        thread = threading.Thread(target=ask)
        thread.start()
        for question, answer in questions:
            await wait(question)
            set_answer(answer)
        thread.join()

    benchmark.group = "answers of a task, 1,000 times"
    benchmark.pedantic(lambda: asyncio.run(race()), **ROUNDS)


@pytest.mark.parametrize("rival", RIVALS)
def test_ask(benchmark: Any, rival: str) -> None:
    benchmark.group = "ask, 100,000 times"
    benchmark.pedantic(RIVALS[rival][3], args=(100_000,), **ROUNDS)


@pytest.mark.parametrize("rival", RIVALS)
def test_make(benchmark: Any, rival: str) -> None:
    make = RIVALS[rival][0]

    def many() -> None:
        for _ in range(10_000):
            make()

    benchmark.group = "make, 10,000 times"
    benchmark.pedantic(many, **ROUNDS)
