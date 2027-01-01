"""The public select_async: the compiled select, for asyncio tasks."""

from __future__ import annotations

from typing import Any, overload

from aloy.concurrency._cancel_token import CancelToken
from aloy.concurrency._channel import Channel
from aloy.concurrency._core import Pending, begin_select


# The same overloads as select has, for the reason given in _core.pyi.
@overload
async def select_async[T](
    *sources: Channel[T] | CancelToken, timeout: float | None = None
) -> tuple[Channel[T] | CancelToken, T]: ...
@overload
async def select_async(
    *sources: Channel[Any] | CancelToken, timeout: float | None = None
) -> tuple[Channel[Any] | CancelToken, Any]: ...
async def select_async(
    *sources: Channel[Any] | CancelToken, timeout: float | None = None
) -> tuple[Channel[Any] | CancelToken, Any]:
    """Receive from whichever channel is ready first, in an asyncio task.

    It is ``select`` for a task: other tasks run while this one waits. Use it
    where one task serves several queues, or has to notice a timer or a stop
    signal while it waits for work. The channels can be those that threads
    use, so a thread can feed the task or stop it.

    >>> import asyncio
    >>> from aloy.concurrency import CancelToken, Channel, tick
    >>> commands: Channel[str] = Channel()
    >>> stop = CancelToken()
    >>> async def serve() -> None:
    ...     heartbeat = tick(60.0)
    ...     while True:
    ...         source, value = await select_async(commands, heartbeat, stop)
    ...         if source is stop:
    ...             break
    ...         if source is commands:
    ...             print("command:", value)
    ...             stop.cancel()  # as any thread can
    ...         else:
    ...             print("still here")
    >>> commands.send("start")
    >>> asyncio.run(serve())
    command: start

    It returns ``(source, value)`` and chooses as ``select`` does. A token that
    is set comes first, with the value None. Then comes the channel that it has
    gone longest without choosing, a tick or not, so that none is starved. A
    tick's value is the time it was due, by ``time.monotonic()``. If something is
    always ready, other tasks still run about every 10 ms, unless timeout is 0.

    timeout is in seconds, and applies to this one call. It raises TimeoutError
    once that has passed. It raises ChannelClosed, a RuntimeError, once every
    channel is closed and empty, unless a token is set by then. A call that times
    out, or whose task is cancelled, has taken nothing, so no value is lost.

    Calling it with no source, or with anything else, raises TypeError. Unpack
    a list of channels, as in ``await select_async(*channels)``. Without a
    running asyncio event loop it raises RuntimeError.

    Any number of tasks and threads can select on the same channels, on
    free-threaded builds too, and each value goes to one of them. asyncio is
    the one kind of event loop supported, with uvloop. A tick is as late as
    asyncio's own timers are, which on Windows can be 16 ms.

    Cost: O(n) for n sources.
    """
    begun = begin_select(sources, timeout)
    return await begun if type(begun) is Pending else begun
