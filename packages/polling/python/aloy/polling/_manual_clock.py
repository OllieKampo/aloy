"""The public ManualClock, which lets a test move a poller's time by hand."""

from __future__ import annotations

import asyncio
import functools
import math
import threading
from asyncio import _get_running_loop
from typing import final

from aloy.polling._clock import SECOND, HandClock, check_seconds, resolve
from aloy.polling._waits import refuse_to_block


@final
class ManualClock:
    """A clock for tests, on which time moves only when the test advances it.

    Give it to a ``Poller``, and code built on polling is tested with no real
    wait. ``advance`` runs every poll that falls due in the time it covers,
    in order and one at a time, and returns when they have finished.

    >>> from aloy.polling import ManualClock, Poller, Source
    >>> levels = iter([80, 79, 78])
    >>> battery = Source(lambda: next(levels), name="battery", interval=10.0)
    >>> clock = ManualClock()
    >>> with Poller(battery, clock=clock):
    ...     clock.advance(0)  # the first poll is due at once
    ...     first = battery.latest()
    ...     clock.advance(25.0)  # polls at 10 s and at 20 s
    ...     second = battery.latest()
    >>> first.value, second.value, second.age
    (80, 78, 5.0)

    A fake fetch takes time by sleeping on the clock, so a test reaches a
    timeout, or a poll that is skipped, without waiting for it:

    >>> def slow() -> int:
    ...     clock.sleep(3.0)
    ...     return 1
    >>> source = Source(slow, name="slow", interval=10.0, timeout=2.0)
    >>> with Poller(source, clock=clock):
    ...     clock.advance(5.0)
    ...     source.latest().error
    TimeoutError("the fetch of source 'slow' took longer than its timeout of 2.0 s")

    Calls and their cost:

    - ``advance(seconds)``: move time on, and run each poll that falls due
      and the callbacks that follow. Each costs a hand-over between threads,
      about 0.1 ms, and the fetch itself. A fetch that is asleep when the time
      is up stays asleep until a later call. ``advance(0)`` runs what is due
      now, such as the callbacks after a ``push``.
    - ``advance_async(seconds)``: the same, awaited. Use it on a running
      event loop, where ``advance`` raises ``RuntimeError``.
    - ``sleep(seconds)``: called by a blocking fetch, or by a callback on a
      thread, returns once the clock has moved that far.
      ``sleep_async(seconds)`` is awaited by an async fetch. Both raise
      ``RuntimeError`` elsewhere. O(log n) for n fetches asleep.

    ``get`` and ``refresh`` need no ``advance``: their fetch starts at once,
    unless the source is in its ``cooldown``, and they return when it has
    ended. The cooldown and their ``timeout`` are in this clock's time. So a
    test in which one waits makes the call in a task, and moves time on
    meanwhile. On threads, it makes the call in another thread and calls
    ``advance`` until that is done.

    >>> import asyncio
    >>> source = Source(slow, name="slow", interval=10.0)
    >>> async def test() -> None:
    ...     async with Poller(source, clock=clock):
    ...         call = asyncio.create_task(source.get_async(timeout=2.0))
    ...         await clock.advance_async(2.0)
    ...         print(call.result().status)
    >>> asyncio.run(test())
    empty

    ``advance`` waits for a fetch to end or to sleep on this clock, so a
    fetch that waits for anything else holds it up. An async fetch made of
    several tasks is asleep once any of them is. Time then moves on after ten
    more passes of the event loop, so its other tasks should wait only for
    each other and for the clock.

    Several pollers can share a clock. Any thread may use it, but one at a
    time may advance it. It holds a lock, so it does not pickle or copy.
    """

    def __init__(self) -> None:
        self._hand = HandClock()

    def advance(self, seconds: float) -> None:
        """Move time on, running each poll that falls due, and wait for them."""
        if _get_running_loop() is not None:
            refuse_to_block("clock.advance")
        with self._hand.moving(seconds) as moves:
            for _ in moves:
                self._hand.wait_for_quiet()

    async def advance_async(self, seconds: float) -> None:
        """Move time on, as ``advance`` does, without blocking the event loop."""
        with self._hand.moving(seconds) as moves:
            # A task that has just been made can then make its call first.
            await self._hand.settle()
            for _ in moves:
                await self._hand.wait_for_quiet_async()
            # What waited for a source can go on with what it was given.
            await self._hand.settle()

    def sleep(self, seconds: float) -> None:
        """Make the blocking fetch that calls this take ``seconds``."""
        hand = self._hand
        sleeper = hand.sleeper("sleep")
        if _get_running_loop() is not None:
            refuse_to_block("clock.sleep")
        woken = threading.Event()
        nap = hand.nap(sleeper, self._after(seconds), woken.set, hand.leave)
        if nap is not None:
            woken.wait()
            if nap.called_off:
                raise RuntimeError("the poller stopped while this was asleep")

    async def sleep_async(self, seconds: float) -> None:
        """Make the async fetch that awaits this take ``seconds``."""
        hand, loop = self._hand, asyncio.get_running_loop()
        sleeper = hand.sleeper("sleep_async")
        woken = loop.create_future()
        wake = functools.partial(hand.on_loop, loop, functools.partial(resolve, woken))
        # The rest of the fetch may be about to sleep too, so time is let go
        # only once it has had its turn.
        leave = functools.partial(hand.leave_by, loop)
        nap = hand.nap(sleeper, self._after(seconds), wake, leave)
        if nap is None:
            await asyncio.sleep(0)
        else:
            try:
                await woken
            finally:
                hand.cut_short(nap)

    def _after(self, seconds: float) -> int:
        check_seconds("the time to sleep", seconds)
        if not 0 <= seconds < math.inf:
            raise ValueError(f"a fetch sleeps for 0 or more seconds, not {seconds!r}")
        return self._hand.now() + round(seconds * SECOND)

    def __repr__(self) -> str:
        return f"<ManualClock at {self._hand.now() / SECOND} s>"

    def __reduce__(self) -> str:
        raise TypeError("a ManualClock cannot be pickled or copied. Make a new one")
