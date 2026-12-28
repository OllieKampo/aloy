"""The public Channel: the compiled channel, with its documentation."""

from __future__ import annotations

from typing import TypeVar

from aloy.concurrency import _core

# Not `class Channel[T]`: stubtest reports the __type_params__ such a class
# gets at runtime as missing from its stub.
_T = TypeVar("_T")


class Channel(_core.Channel[_T]):
    """A queue that passes values between threads, and that can be closed.

    Use it to hand jobs to worker threads, to collect their results, or to
    pass a stream from one thread to another. Each value goes to one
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

    Calls and their cost:

    - ``send(value, *, timeout=None)``: add a value, waiting while the channel
      is full. O(1).
    - ``receive(*, timeout=None)``: take the oldest value, waiting while the
      channel is empty. O(1).
    - ``receive_many(limit, *, timeout=None)``: wait for one value, then take
      whatever else is there, up to ``limit`` values, as a list. It never
      waits for a full batch. O(1) per value.
    - ``for value in channel``: receive until the channel is closed and
      empty. Several threads can loop over one channel, and share its values.
    - ``close()``: end the channel. What was sent before can still be
      received. Closing twice does no harm. O(1) per thread that waits.
    - ``channel.closed``: whether it has been closed. O(1).
    - ``len(channel)``: how many values are waiting. O(1). A channel is true
      even when it is empty. It cannot be searched with ``in``.

    Each ``timeout`` is in seconds, and the call raises ``TimeoutError`` once
    it has passed. Without one it waits for as long as it takes, and with 0
    it does not wait. A call that times out, or that Ctrl-C ends, has sent or
    taken nothing, so no value is lost. To drop a new value when the channel
    is full, send it with ``timeout=0`` and catch the ``TimeoutError``.

    ``send`` on a closed channel raises ``ChannelClosed``, a ``RuntimeError``,
    and so does one that was waiting for room when the channel closed.
    ``receive`` and ``receive_many`` raise it once the channel is closed and
    empty. A ``capacity`` or ``limit`` below 1, a negative ``timeout``, and
    ``overflow="drop_oldest"`` without a capacity raise ``ValueError``.

    To wait on several channels at once, or on a channel and a stop signal,
    use ``select``. For a channel that receives on a timer, use ``tick``.

    A channel is made to be shared between threads, on free-threaded builds
    too: every call is atomic. A call that waits blocks its thread, so do not
    make one from an asyncio task. Which of several waiting receivers takes
    the next value is not promised. A channel stays in its process: it cannot
    be copied or pickled, and it equals only itself.
    """

    # What a traceback, a repr or a help page names is the public path.
    __module__ = "aloy.concurrency"
    __slots__ = ()
    # Refuses `value in channel`, which would loop over the channel, and so
    # take its values and then wait for more.
    __contains__ = None
