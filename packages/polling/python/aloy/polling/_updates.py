"""The stream of a source's readings that ``Source.updates`` returns."""

from __future__ import annotations

import asyncio
import functools
import weakref
from types import TracebackType
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar, final

from aloy.polling._reading import Reading, is_change, same_error
from aloy.polling._waits import Wait

if TYPE_CHECKING:
    from aloy.polling._source import Source

# Not `class Updates[T]`, for the reason that _reading.py gives.
_T = TypeVar("_T")


@final
class Updates(Generic[_T]):  # noqa: UP046
    """What ``source.updates()`` returns: an async iterator over its readings.

    >>> import asyncio
    >>> from aloy.polling import Source
    >>> door: Source[str] = Source(name="door")
    >>> door.push("open")
    >>> async def next_state() -> str:
    ...     async with door.updates() as readings:
    ...         async for reading in readings:
    ...             if reading.value != "open":
    ...                 return reading.value
    ...     return "unknown"  # the poller has stopped
    >>> async def main() -> str:
    ...     state = asyncio.create_task(next_state())
    ...     await asyncio.sleep(0.01)
    ...     door.push("shut")
    ...     return await state
    >>> asyncio.run(main())
    'shut'

    - ``anext(readings)``: the newest reading, once there is one that it has
      not given. One that is cancelled loses nothing. O(1).
    - ``aclose()``: end it, also for a task that waits for the next. Leaving
      its ``async with`` block does so. One that is dropped needs no closing.

    One task at a time can wait for the next, so give each its own. It belongs
    to its source, so it does not pickle or copy.
    """

    # It keeps only the reading that it gave last, and the source knows of it
    # only while a task waits for the next.

    def __init__(self, source: Source[_T], changed: bool) -> None:
        self._source = source
        self._changed = changed
        self._last: Reading[_T] | None = None
        # How many readings had come to the source by then.
        self._news = 0
        # How often a poller had stopped running the source as this began.
        self._stops = self._count_stops()
        self._closed = False
        # A task is waiting for the next, with this once it may be woken.
        self._busy = False
        self._wait: Wait | None = None
        # What the source knows an open stream by.
        self._key = object()
        self._open()

    def __aiter__(self) -> Self:
        return self

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """End the stream, also for a task that is waiting for its next reading."""
        self._close()
        if self._wait is not None:
            self._wait.wake()

    async def __anext__(self) -> Reading[_T]:
        """Return the newest reading, once there is one that was not given."""
        if self._busy:
            raise RuntimeError(
                f"another task is waiting for the next reading of this "
                f"{self._source.name!r} stream. Give each task its own, from "
                "source.updates()"
            )
        self._busy = True
        try:
            # A source that always has news must not keep the loop from the rest.
            await asyncio.sleep(0)
            while not self._closed:
                reading = await self._next()
                if reading is not None:
                    return reading
            raise StopAsyncIteration
        finally:
            self._busy = False

    async def _next(self) -> Reading[_T] | None:
        """Wait for a reading, until the stream ends or its clock is another."""
        source = self._source
        clock = source._holds().clock
        with Wait(clock, None) as wait:

            def hear(ended: object) -> bool:
                wait.wake()
                return False

            self._wait = wait
            source._listen(hear)
            self._open()
            try:
                while not self._closed and source._holds().clock is clock:
                    # Asked first, since a last reading may come before the end.
                    over = self._is_over()
                    reading = self._take(wait)
                    if reading is not None:
                        return reading
                    if over:
                        self._close()
                    else:
                        await wait.pause()
                return None
            finally:
                self._wait = None
                source._ignore(hear)

    def _open(self) -> None:
        """Keep the source awake, unless this has ended."""
        if self._closed or self._is_over():
            return
        for root in self._source._roots():
            if root._idle_after is None:
                continue
            if self._key not in root._streams:
                # One that is dropped is no longer open.
                let_go = functools.partial(_let_go, root, self._key)
                root._streams[self._key] = weakref.ref(self, let_go)
            root._touch()

    def _close(self) -> None:
        self._closed = True
        for root in self._source._roots():
            _let_go(root, self._key)

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return f"<Updates of {self._source.name!r}, {state}>"

    def __reduce__(self) -> str:
        raise TypeError(
            "a stream of readings cannot be pickled or copied. Call "
            "source.updates() for another"
        )

    def _count_stops(self) -> int:
        return sum([root._stops for root in self._source._roots()])

    def _is_over(self) -> bool:
        return self._count_stops() != self._stops or not self._source._is_run()

    def _take(self, wait: Wait) -> Reading[_T] | None:
        """Return what the source holds if that is news, or say when it will be."""
        source, last = self._source, self._last
        held = source._holds()
        reading = source._read(held)
        status: str = reading.status
        if status == "empty":
            # It can be that of a function that raised, whose inputs grow older.
            status = source._offer(held).status
        wait.end_at(source._changes_at(held, status))
        if held.news == self._news and (
            last is None
            or (reading.status == last.status and same_error(last, reading))
        ):
            return None
        self._news = held.news
        if source._leaves_out(last, reading):
            return None
        if self._changed and last is not None and not is_change(last, reading):
            return None
        self._last = reading
        return reading


def _let_go(source: Source[Any], key: object, _: object = None) -> None:
    """Keep a source awake no longer for a stream that is closed or dropped.

    Python can call this at any moment, so it takes no lock.
    """
    if source._streams.pop(key, None) is not None:
        source._leave()
