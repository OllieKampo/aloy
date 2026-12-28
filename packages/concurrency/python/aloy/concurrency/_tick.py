"""The public tick: a channel that receives on a timer."""

from __future__ import annotations

from aloy.concurrency import _core
from aloy.concurrency._channel import Channel


class _Ticks(_core.Ticks, Channel[float]):
    """What tick returns: the compiled timer, as a public Channel."""

    __module__ = "aloy.concurrency"
    __slots__ = ()


def tick(interval: float) -> Channel[float]:
    """Make a channel that receives at a fixed rate, every interval seconds.

    Use it for a heartbeat or a report that a thread sends beside its other
    work, or to run a loop at a steady rate. For jobs on a timer that need a
    timeout, retries or their health reported, use ``aloy-polling``.

    >>> heartbeat = tick(0.01)
    >>> first = heartbeat.receive()  # waits until it is due
    >>> heartbeat.receive() > first
    True

    Each value is the time at which the tick was due, by ``time.monotonic()``.
    The first tick is due one interval after the call, and each of the others
    one interval after the last was due. A receiver that is late does not
    push the next one back, so the rate does not drift.

    Ticks are not saved up. A receiver that has fallen behind gets one, the
    latest to fall due, and those it missed are gone:

    >>> import time
    >>> time.sleep(0.05)
    >>> len(heartbeat)
    1

    It is a ``Channel``, with these differences:

    - ``receive()`` and ``for due in heartbeat``: wait until the next tick is
      due. Each tick goes to one receiver. O(1).
    - ``receive_many(limit)``: gives a list of one tick. O(1).
    - ``await receive_async()`` and ``async for due in heartbeat``: the same in
      an asyncio task, where the plain calls raise. It is as late as asyncio's
      own timers are, which on Windows can be 16 ms. A thread's wait is finer.
    - ``send(value)``: raises ``TypeError``, since a tick receives from the
      clock alone. In a test, pass a plain ``Channel`` in place of a tick, and
      send when you like.
    - ``close()``: ends it, and every loop over it, also on other threads. A
      tick that is due by then is gone. O(1) for each that waits.
    - ``len(heartbeat)``: 1 if a tick is due that nobody has received, or
      else 0. O(1).

    An ``interval`` that is not from 1e-6 to 1e9 seconds raises
    ``ValueError``.

    A tick can be shared between threads and tasks, on free-threaded builds
    too. No thread runs behind it: whoever waits sleeps until the next one is
    due. So there is nothing to stop, and a tick that is no longer wanted can
    simply be dropped.
    """
    return _Ticks(interval)
