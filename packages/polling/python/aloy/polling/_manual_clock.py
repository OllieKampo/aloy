"""The public ManualClock, which lets a test move a poller's time by hand."""

from __future__ import annotations

import asyncio
import functools
import threading
from typing import final

from aloy.polling._clock import SECOND, HandClock, resolve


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

    - ``advance(seconds)``: move time on, and run each poll that falls due.
      Each costs a hand-over between threads, about 0.1 ms, and the fetch
      itself. A fetch that is asleep when the time is up stays asleep until a
      later call.
    - ``advance_async(seconds)``: the same, awaited. Use it on a running
      event loop, where ``advance`` raises ``RuntimeError``.
    - ``sleep(seconds)``: called by a blocking fetch, returns once the clock
      has moved that far. ``sleep_async(seconds)`` is awaited by an async
      one. Both raise ``RuntimeError`` outside a fetch. O(log n) for n
      fetches asleep.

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
        if _on_a_loop():
            raise RuntimeError(
                "advance would block the event loop that is running here, and the "
                "polls may need it. Use `await clock.advance_async(...)`"
            )
        with self._hand.moving(seconds) as moves:
            for _ in moves:
                self._hand.wait_for_quiet()

    async def advance_async(self, seconds: float) -> None:
        """Move time on, as ``advance`` does, without blocking the event loop."""
        with self._hand.moving(seconds) as moves:
            for _ in moves:
                await self._hand.wait_for_quiet_async()

    def sleep(self, seconds: float) -> None:
        """Make the blocking fetch that calls this take ``seconds``."""
        hand = self._hand
        sleeper = hand.sleeper("sleep")
        if _on_a_loop():
            raise RuntimeError(
                "sleep would block the event loop that this async fetch runs on. "
                "Use `await clock.sleep_async(...)`"
            )
        woken = threading.Event()
        nap = hand.nap(sleeper, seconds, woken.set, hand.leave)
        if nap is not None:
            woken.wait()
            if nap.called_off:
                raise RuntimeError("the poller stopped while this fetch was asleep")

    async def sleep_async(self, seconds: float) -> None:
        """Make the async fetch that awaits this take ``seconds``."""
        hand, loop = self._hand, asyncio.get_running_loop()
        sleeper = hand.sleeper("sleep_async")
        woken = loop.create_future()
        wake = functools.partial(hand.on_loop, loop, functools.partial(resolve, woken))
        # The rest of the fetch may be about to sleep too, so time is let go
        # only once it has had its turn.
        leave = functools.partial(loop.call_soon, hand.leave)
        nap = hand.nap(sleeper, seconds, wake, leave)
        if nap is None:
            await asyncio.sleep(0)
        else:
            try:
                await woken
            finally:
                hand.cut_short(nap)

    def __repr__(self) -> str:
        return f"<ManualClock at {self._hand.now() / SECOND} s>"

    def __reduce__(self) -> str:
        raise TypeError("a ManualClock cannot be pickled or copied. Make a new one")


def _on_a_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True
