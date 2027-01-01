"""How a read call waits: on a thread or an event loop, by either clock."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import threading
from collections.abc import Callable
from typing import NoReturn, Protocol, Self

from aloy.polling._clock import (
    INSIDE,
    OUTSIDE,
    SECOND,
    Clock,
    HandClock,
    Nap,
    Sleeper,
    check_seconds,
    fetch_here,
    resolve,
)


class Wait:
    """A call that waits until it is woken or its time is up.

    It is entered before what it waits for is asked for, so that a wake which
    comes first is not lost. It can wait again after each wake.

    A manual clock counts the caller as it does a fetch: time stands still
    but while it waits. So what it was woken for is still so as it returns.
    """

    # What a predicate sees of the call that runs it, as code sees its fetch.
    running = True
    source = None

    def __init__(self, clock: Clock, timeout: float | None) -> None:
        self._clock = clock
        here = fetch_here.get()
        self.sleeper = None if here is None else here.sleeper
        self._outside = False
        if isinstance(clock, HandClock) and (
            self.sleeper is None
            or self.sleeper.clock is not clock
            or self.sleeper.ended
        ):
            self.sleeper = Sleeper(clock, None)
            self._outside = True
            clock.enter()
        self._until = None if timeout is None else clock.now() + round(timeout * SECOND)
        self._lock = threading.Lock()
        self._woken = False
        self._ring: Callable[[], object] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        if self._outside:
            assert self.sleeper is not None
            self.sleeper.clock.end(self.sleeper)

    def run(self, do: Callable[[], object]) -> object:
        """Call a function of the caller's, which cannot advance the clock."""
        token = fetch_here.set(fetch_here.get() or self)
        try:
            return do()
        finally:
            fetch_here.reset(token)

    @property
    def over(self) -> bool:
        """Whether the time is up."""
        return self._until is not None and self._clock.now() >= self._until

    def ends_before(self, then: int) -> bool:
        """Return whether the time is up before that moment."""
        return self._until is not None and self._until < then

    def end_at(self, until: int | None) -> None:
        """Set when the next wait is up, in the clock's nanoseconds."""
        self._until = until

    def wake(self) -> None:
        """End the wait, or the next one if there is none. Any thread can."""
        with self._lock:
            self._woken = True
            ring = self._ring
        if ring is not None:
            # The event loop of what waits may have closed, with it.
            with contextlib.suppress(RuntimeError):
                ring()

    def block(self) -> bool:
        """Wait on this thread, and return whether it was woken in time."""
        bell = threading.Event()
        clock = self._clock
        if isinstance(clock, HandClock):
            nap = self._begin_nap(clock, bell.set, clock.leave)
            if nap is not None:
                try:
                    bell.wait()
                finally:
                    clock.cut_short(nap)
        elif self._begin(bell.set):
            bell.wait(self._left())
        return self._end()

    async def pause(self) -> bool:
        """Wait on the running event loop, and return as ``block`` does."""
        loop = asyncio.get_running_loop()
        bell = loop.create_future()
        clock = self._clock
        try:
            if isinstance(clock, HandClock):
                ring = functools.partial(resolve, bell)
                wake: Callable[[], object]
                leave: Callable[[], object]
                if self._outside:
                    wake = functools.partial(loop.call_soon_threadsafe, ring)
                    leave = clock.leave
                else:
                    # The rest of the fetch has its turn before time moves on.
                    wake = functools.partial(clock.on_loop, loop, ring)
                    leave = functools.partial(clock.leave_by, loop)
                nap = self._begin_nap(clock, wake, leave)
                if nap is None:
                    await asyncio.sleep(0)
                else:
                    try:
                        await bell
                    finally:
                        clock.cut_short(nap)
            elif self._begin(functools.partial(_ring_on, loop, bell)):
                left = self._left()
                timer = None if left is None else loop.call_later(left, resolve, bell)
                try:
                    await bell
                finally:
                    if timer is not None:
                        timer.cancel()
            else:
                # One that is woken each time it comes back must not keep the
                # rest of the loop from running.
                await asyncio.sleep(0)
        finally:
            woken = self._end()
        return woken

    def _left(self) -> float | None:
        if self._until is None:
            return None
        left = max(0, self._until - self._clock.now()) / SECOND
        return min(left, threading.TIMEOUT_MAX)

    def _begin(self, ring: Callable[[], object]) -> bool:
        with self._lock:
            if not self._woken:
                self._ring = ring
            return not self._woken

    def _begin_nap(
        self, hand: HandClock, wake: Callable[[], object], leave: Callable[[], object]
    ) -> Nap | None:
        """Wait as a fetch sleeps, so that time can move on."""
        assert self.sleeper is not None
        with self._lock:
            if self._woken:
                return None
            rank = OUTSIDE if self._outside else INSIDE
            nap = hand.nap(self.sleeper, self._until, wake, leave, rank)
            if nap is not None:
                self._ring = functools.partial(hand.wake, nap)
            return nap

    def _end(self) -> bool:
        with self._lock:
            woken, self._woken = self._woken, False
            self._ring = None
            return woken


class Waker(Protocol):
    """What is told that something has ended: a wait, or a share in one."""

    def wake(self) -> None:
        """Say that it has ended."""

    def ends_before(self, then: int) -> bool:
        """Return whether the caller will wait no more by that moment."""


class Share:
    """One of several things that a wait is for, the last of which wakes it.

    Each is made before the first can end.
    """

    def __init__(self, wait: Wait, left: set[Share]) -> None:
        self._wait, self._left = wait, left
        left.add(self)

    def wake(self) -> None:
        """Say that it has ended, which can be said again."""
        with self._wait._lock:
            self._left.discard(self)
            is_last = not self._left
        if is_last:
            self._wait.wake()

    def ends_before(self, then: int) -> bool:
        """Return whether the wait does."""
        return self._wait.ends_before(then)


def _ring_on(loop: asyncio.AbstractEventLoop, bell: asyncio.Future[None]) -> None:
    if asyncio._get_running_loop() is loop:
        resolve(bell)
        return
    loop.call_soon_threadsafe(resolve, bell)


def check_timeout(value: float) -> None:
    """Refuse a time that no caller can wait."""
    check_seconds("timeout", value)
    if not 0 <= value <= 1e9:
        raise ValueError(
            f"timeout must be from 0 to 1e+09 seconds, but was {value!r}. "
            "Pass None to wait without a limit"
        )


def check_max_age(value: float) -> None:
    """Refuse an age that no reading can have."""
    check_seconds("max_age", value)
    if not value >= 0:
        raise ValueError(
            f"max_age must be 0 or more seconds, but was {value!r}. "
            "Pass the oldest that will do, as in max_age=5.0"
        )


def refuse_to_block(call: str) -> NoReturn:
    """Say what to call in place of ``call``, where an event loop is running."""
    raise RuntimeError(
        f"{call} would block the event loop that is running here. "
        f"Use `await {call}_async(...)`"
    )
