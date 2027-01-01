"""The public Channel: the compiled channel, with its documentation."""

from __future__ import annotations

from typing import Any, Self, TypeVar

from aloy.concurrency import _core
from aloy.concurrency._core import ChannelClosed, Pending

# Not `class Channel[T]`: stubtest reports the __type_params__ such a class
# gets at runtime as missing from its stub.
_T = TypeVar("_T")


class Channel(_core.Channel[_T]):
    """A queue between threads and asyncio tasks, which can be closed.

    Use it to hand jobs to workers, to collect their results, or to pass a
    stream from one thread or task to another. Each value goes to one
    receiver, in the order the values were sent.

    >>> import threading
    >>> jobs: Channel[int] = Channel(capacity=100)
    >>> results: Channel[int] = Channel()
    >>> def worker() -> None:
    ...     for job in jobs:  # ends once jobs is closed and empty
    ...         results.send(job * job)
    >>> threads = [threading.Thread(target=worker) for _ in range(4)]
    >>> for thread in threads:
    ...     thread.start()
    >>> for job in range(5):
    ...     jobs.send(job)  # waits while 100 are waiting
    >>> jobs.close()  # no more jobs, so the workers finish
    >>> for thread in threads:
    ...     thread.join()
    >>> results.close()
    >>> sorted(results)
    [0, 1, 4, 9, 16]

    A channel takes any number of values unless it is given a ``capacity``,
    which is at least 1. A sender then waits while the channel is full. With
    ``overflow="drop_oldest"`` a full channel drops the value that has waited
    longest instead, without saying so, and no sender ever waits. At a
    capacity of 1 it holds the newest value alone, which suits camera frames
    and sensor readings:

    >>> frames: Channel[str] = Channel(capacity=1, overflow="drop_oldest")
    >>> frames.send("frame 1")
    >>> frames.send("frame 2")
    >>> frames.receive()
    'frame 2'

    In an asyncio task, await the twin of a call: its name ends in ``_async``.
    The plain call would block every other task too, so it raises
    ``RuntimeError`` there, even if it would not have to wait. A call that
    never waits is allowed: any with ``timeout=0``, and ``send`` to a channel
    that is unbounded or drops. One channel serves threads and tasks at once,
    so it carries values into an event loop and out of it:

    >>> import asyncio
    >>> readings: Channel[float] = Channel()
    >>> def sensor() -> None:  # a blocking producer, on a thread of its own
    ...     for reading in (0.5, 0.7):
    ...         readings.send(reading)
    ...     readings.close()
    >>> async def publish() -> None:
    ...     threading.Thread(target=sensor).start()
    ...     async for reading in readings:  # other tasks run while it waits
    ...         print(reading)
    >>> asyncio.run(publish())
    0.5
    0.7

    To ask a thread or a task for something, send it a channel for the answer
    along with the request. An error can be an answer too: send it, and raise
    it where it arrives.

    >>> requests: Channel[tuple[str, Channel[int]]] = Channel()
    >>> def serve() -> None:  # on the one thread that may use a library
    ...     for word, answer in requests:
    ...         answer.send(len(word))
    >>> async def ask(word: str) -> int:
    ...     answer: Channel[int] = Channel()
    ...     requests.send((word, answer))
    ...     return await answer.receive_async()
    >>> threading.Thread(target=serve).start()
    >>> asyncio.run(ask("hello"))
    5
    >>> requests.close()

    Calls and their cost:

    - ``send(value, *, timeout=None)``: add a value, waiting while the channel
      is full. O(1).
    - ``receive(*, timeout=None)``: take the oldest value, waiting while the
      channel is empty. O(1).
    - ``receive_many(limit, *, timeout=None)``: wait for one value, then take
      whatever else is there, up to ``limit`` values, as a list. It never
      waits for a full batch, and makes room at once for as many more. O(1) per
      value.
    - ``for value in channel``: receive until the channel is closed and
      empty. Several threads can loop over one channel, and share its values.
    - ``send_async``, ``receive_async``, ``receive_many_async`` and ``async
      for value in channel``: the same for asyncio tasks, at the same cost. A
      task that never has to wait, since there always is a value or room, still
      lets others run about every 10 ms. With ``timeout=0`` it never does.
    - ``close()``: end the channel. What was sent before can still be
      received. Closing twice does no harm. O(1) per waiter.
    - ``channel.closed``: whether it has been closed. O(1).
    - ``len(channel)``: how many values are waiting. O(1). A channel is true
      even when it is empty. It cannot be searched with ``in``.

    Each ``timeout`` is in seconds, and the call raises ``TimeoutError`` once
    it has passed. Without one it waits for as long as it takes, and with 0
    it does not wait. A call that times out, that Ctrl-C ends or whose task is
    cancelled has sent or taken nothing, so no value is lost. The exception
    is a ``send`` that wakes an asyncio task, which runs Python code. If Ctrl-C
    comes just then, it raises though the value was sent. To drop a new value
    when the channel is full, send it with ``timeout=0`` and catch the
    ``TimeoutError``.

    ``send`` on a closed channel raises ``ChannelClosed``, a ``RuntimeError``,
    and so does one that was waiting for room when the channel closed.
    ``receive`` and ``receive_many`` raise it once the channel is closed and
    empty. A ``capacity`` or ``limit`` below 1, a negative ``timeout``, and
    ``overflow="drop_oldest"`` without a capacity raise ``ValueError``.

    To wait on several channels at once, or on a channel and a stop signal,
    use ``select``. For a channel that receives on a timer, use ``tick``.

    A channel is made to be shared between threads, on free-threaded builds
    too, and between tasks, also those of several event loops: every call is
    atomic. Which of several waiting receivers takes the next value is not
    promised. asyncio is the one kind of event loop supported, with uvloop. A
    channel stays in its process: it cannot be copied or pickled, and it
    equals only itself.
    """

    # What a traceback, a repr or a help page names is the public path.
    __module__ = "aloy.concurrency"
    __slots__ = ()
    # Refuses `value in channel`, which would loop over the channel, and so
    # take its values and then wait for more.
    __contains__ = None

    async def send_async(self, value: _T, *, timeout: float | None = None) -> None:
        """Add a value from an asyncio task, waiting while the channel is full.

        It is send() for a task: other tasks run while this one waits. timeout
        is in seconds. Raises TimeoutError once it has passed, and
        ChannelClosed if the channel is closed. The value is then not sent, and
        nor is it if the task is cancelled while it waits.

        Cost: O(1).
        """
        begun = self._begin_send(value, timeout)
        if type(begun) is Pending:
            await begun

    async def receive_async(self, *, timeout: float | None = None) -> _T:
        """Take the oldest value from an asyncio task, waiting for one.

        It is receive() for a task: other tasks run while this one waits.
        timeout is in seconds. Raises TimeoutError once it has passed, and
        ChannelClosed if the channel is closed and empty. Nothing has been
        taken then, nor if the task is cancelled while it waits.

        Cost: O(1).
        """
        begun: Any = self._begin_receive(timeout)
        value: _T = await begun if type(begun) is Pending else begun
        return value

    async def receive_many_async(
        self, limit: int, *, timeout: float | None = None
    ) -> list[_T]:
        """Take up to limit values from an asyncio task, waiting for the first.

        It is receive_many() for a task: other tasks run while this one waits.
        The list is never empty. timeout is in seconds. Raises TimeoutError
        once it has passed, and ChannelClosed if the channel is closed and
        empty. Nothing has been taken then, nor if the task is cancelled while
        it waits.

        Cost: O(k) for k values.
        """
        begun = self._begin_receive_many(limit, timeout)
        return await begun if type(begun) is Pending else begun

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> _T:
        try:
            begun: Any = self._begin_receive(None)
            value: _T = await begun if type(begun) is Pending else begun
        except ChannelClosed:
            raise StopAsyncIteration from None
        return value
