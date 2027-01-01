"""How a group opens its connection before its fetches, and closes it after."""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from typing import Any, cast, final

from aloy.polling._clock import NEVER, fetch_here, start_thread
from aloy.polling._lanes import Fetch, Lane, LoopLane
from aloy.polling._source import Held, Source, is_async

log = logging.getLogger("aloy.polling")

# The longest wait before another try to open a group, in seconds.
LONGEST = 30.0


@final
class Door(Source[None]):  # type: ignore[misc]  # Final for programs, not here.
    """What a poller runs to open a group: a source whose fetch is ``open``.

    So that has what a fetch has: a timeout, a schedule, a thread or a task, a
    manual clock to sleep on, and a later poller that waits for it to end.
    """

    _FAILS = "group %r could not be opened, and is tried again until it is: %r"
    _RECOVERS = "group %r is open. Its failures to open in a row were %d"

    def __init__(
        self, connection: Connection, name: str, open: Callable[[], Any], timeout: float
    ) -> None:
        super().__init__(open, interval=NEVER, timeout=timeout, name=name)
        self._connection = self.connection = connection

    def _change(self, held: Held, came_of: object) -> None:
        super()._change(held, came_of)
        self._retry = None
        if held.error is not None:
            # A poller that lets go of the group gives up on this fetch first.
            stay = self.connection.stay
            assert stay is not None
            self._retry = stay.wait
            stay.wait = min(LONGEST, 2 * stay.wait)
            began = cast("Fetch", came_of).began[0]
            for source in self.connection.run:
                source._fail_to_open(held.error, began, self)

    def _took_too_long(self, fetch: Fetch) -> TimeoutError:
        connection = self.connection
        if connection.closing is not None:
            return TimeoutError(
                f"group {self._name!r} cannot open again yet, since it has still not "
                f"closed after its last run. Its close_timeout is "
                f"{connection.close_timeout} s"
            )
        return TimeoutError(
            f"the open of group {self._name!r} took longer than its open_timeout of "
            f"{self._timeout} s"
        )

    def _opened_late(self) -> None:
        """Note that ``open`` has worked after all, though its time was up."""
        with self._lock:
            if self._held.error is None:
                return
            self._held = self._held._replace(error=None)
            self._note(self._held)
        self._report()


class Stay:
    """One run of a group by a poller, from when it takes it to when it lets go."""

    def __init__(
        self,
        lane: Lane,
        loop: LoopLane | None,
        lanes: Sequence[tuple[Lane, list[Source[Any]]]],
    ) -> None:
        # What runs the door, and what runs each of the group's sources.
        self.lane = lane
        self.lanes = lanes
        # Where async methods run, if the group has one.
        self.loop = loop
        # The group's open is running.
        self.opening = False
        # How long after it fails to try again, in seconds.
        self.wait = 1.0
        # Its sources are fetched.
        self.is_in = False
        # What closes the group, if the poller lets go of it while that runs.
        self.late: Closing | None = None


class Connection:
    """A group's ``open`` and ``close``, and whether it is open now."""

    def __init__(
        self,
        name: str,
        run: Sequence[Source[Any]],
        open: Callable[[], Any] | None,
        close: Callable[[], Any] | None,
        open_timeout: float,
        close_timeout: float,
    ) -> None:
        self.name = name
        # The sources that wait for it to be open.
        self.run = run
        self.open, self.close = open, close
        self.close_timeout = close_timeout
        # With no open, a run of the group still waits for its last close.
        first = close if open is None else open
        assert first is not None
        does = self._open_async if is_async(first) else self._open
        self.door = Door(self, name, does, open_timeout)
        self.needs_loop = is_async(first) or (close is not None and is_async(close))
        # Held to change what follows, and never while a method is called.
        self.lock = threading.Lock()
        self.stay: Stay | None = None
        self.is_open = False
        self.closing: Closing | None = None

    # What a poller calls.

    def enter(self, stay: Stay) -> None:
        """Note that a poller has taken the group."""
        with self.lock:
            self.stay = stay

    def release(self, waits: bool) -> Closing | None:
        """Close the group, once no fetch of it runs, and return what does so.

        The poller has given up on the group's fetches, and has yet to let go of
        its sources. It ``waits`` for this if it is stopping.
        """
        with self.lock:
            stay, self.stay = self.stay, None
            was_open, self.is_open = self.is_open, False
            if stay is None or self.close is None:
                return None
            if not (was_open or stay.opening):
                return None
            self.closing = closing = Closing(self, stay, self.close, waits)
            if not was_open:
                # It may yet open, on a thread that nothing can stop.
                stay.late = closing
                return closing
        closing.hold_door()
        closing.start()
        return closing

    # What the lanes call, holding no lock.

    def ended(self, source: Source[Any]) -> None:
        """Note that a fetch has ended, or what opens the group has."""
        if source is self.door:
            self._let_in()
            return
        with self.lock:
            closing = self.closing
        if closing is not None:
            closing.look()

    def knock(self, waits: Callable[[], bool]) -> bool:
        """Open the group now, and return ``False`` if there is no telling when.

        That is for a call, unless a try has failed just now and it ``waits`` for
        nothing more.
        """
        with self.lock:
            stay = self.stay
        if stay is None:
            return True
        lane, door = stay.lane, self.door
        with lane.lock:
            # It is open by the time that the lane knows of no fetch of the door.
            if self.is_open or lane.stopped or door not in lane.keys:
                return True
            fetch = lane.fetches.get(door)
            if fetch is not None:
                # A try fails under this lock, and tells each call that it has.
                with door._lock:
                    if fetch.hangs:
                        return False
                    if not fetch.over:
                        return True
            if waits():
                lane._want(door)
            return True

    def _let_in(self) -> None:
        """Fetch the group's sources, if it is open."""
        with self.lock:
            stay = self.stay
            if not self.is_open or stay is None or stay.is_in:
                return
            stay.is_in = True
        self.door._opened_late()
        for source in self.run:
            if source._fetch is None:
                source._has_opened(self.door)
        for lane, sources in stay.lanes:
            with lane.lock:
                # A poller may have let go of the group since, and taken it again.
                if self.stay is stay:
                    lane.let_in(sources)

    # What the door fetches.

    def _open(self) -> None:
        stay = self._begin_to_open()
        if stay is None:
            return
        opened = False
        try:
            if self.open is not None:
                self._check("open", self.open())
            opened = True
        finally:
            self._has_ended(stay, opened)

    async def _open_async(self) -> None:
        stay = self._begin_to_open()
        if stay is None:
            return
        opened = False
        try:
            if self.open is not None:
                await self.open()
            opened = True
        finally:
            self._has_ended(stay, opened)

    def _check(self, method: str, value: object) -> None:
        """Refuse what an ``async def`` that is not written as one returns."""
        if inspect.isawaitable(value):
            if inspect.iscoroutine(value):
                value.close()
            raise TypeError(
                f"the {method} of group {self.name!r} is a plain method that returned "
                f"an awaitable, {value!r}. Write it as an async def that awaits the "
                "call"
            )

    def _begin_to_open(self) -> Stay | None:
        here = cast("Fetch", fetch_here.get())
        with self.lock:
            stay = self.stay
            # The poller may have let go of the group just now. And the last try may
            # have opened it though its time was up, and so be followed by this.
            if stay is None or here.over or self.is_open:
                return None
            stay.opening = True
            return stay

    def _has_ended(self, stay: Stay, opened: bool) -> None:
        """Note how ``open`` ended, and close the group if nothing is to run it."""
        with self.lock:
            stay.opening = False
            if stay is self.stay:
                self.is_open = opened
                return
            late = stay.late
        if late is not None and opened:
            late.hold_door(cast("Fetch", fetch_here.get()))
            late.start()
        elif late is not None:
            late.finish()


class Closing:
    """One call of a group's ``close``, and the wait for its last fetches."""

    def __init__(
        self,
        connection: Connection,
        stay: Stay,
        close: Callable[[], Any],
        is_awaited: bool,
    ) -> None:
        self.connection = connection
        # A poller waits for it, and is the one to say that it takes too long. The
        # program may end just after that.
        self.is_awaited = is_awaited
        self.stay = stay
        self.close = close
        self.is_async = is_async(close)
        self.limit = connection.close_timeout
        self.until = time.monotonic() + self.limit
        # When the block that it holds up is left all the same. An async close is
        # cut off by then, which takes a moment.
        self.patience = self.until + 0.1 * self.is_async
        # No fetch of the group is running any more.
        self.quiet: Future[None] = Future()
        self.done: Future[None] = Future()
        self.lock = threading.Lock()
        self.has_begun = self.is_overdue = False
        # A manual clock stands still for it.
        self.stops_time = False
        # It keeps the group from being opened meanwhile, as a fetch of the door.
        self.fetch: Fetch | None = None
        self.task: asyncio.Task[None] | None = None
        if self.is_async:
            assert stay.loop is not None
            stay.loop.note_closing(self)

    def hold_door(self, opened: Fetch | None = None) -> None:
        """Keep the group from being opened until this is done.

        ``opened`` is the fetch of the door that has opened it just now. One that
        a later poller has standing for that then stands for this.
        """
        door, lane = self.connection.door, self.stay.lane
        self.fetch = fetch = Fetch(door, lane)
        fetch.ends = lane.now() + self.limit
        fetch.over = True
        with door._lock:
            door._running = fetch
            if opened is not None and opened.heir is not None:
                fetch.heir, opened.heir = opened.heir, None
                fetch.heir.left = fetch

    def start(self) -> None:
        """Close the group as soon as no fetch of it runs."""
        with self.lock:
            self.has_begun = True
        self.look()
        try:
            if self.is_async:
                assert self.stay.loop is not None
                self.stay.loop.call(self._begin)
            else:
                start_thread(self._run, "aloy-polling-close")
        except RuntimeError as error:
            log.warning("group %r was not closed: %s", self.connection.name, error)
            self.finish()

    def look(self) -> None:
        """See whether a fetch of the group still runs."""
        with self.lock:
            # Under the lock, so that either this or the end of the last fetch sees
            # what the other has done.
            if not self.has_begun or self.quiet.done():
                return
            if self._last_fetch() is not None:
                return
            by_hand = self.stay.lane.by_hand
            if by_hand is not None:
                by_hand.enter()
                self.stops_time = True
            self.quiet.set_result(None)

    def finish(self) -> None:
        """Let the group be opened again, and those who wait for this go on."""
        connection, lane = self.connection, self.stay.lane
        with connection.lock:
            connection.closing = None
        if self.fetch is not None:
            lane.end(self.fetch)
        with self.lock:
            self.quiet.cancel()
        if self.stops_time:
            assert lane.by_hand is not None
            lane.by_hand.leave()
        if self.stay.loop is not None:
            self.stay.loop.note_closing(self, done=True)
        self.done.set_result(None)

    def wait(self) -> None:
        """Block until it is done, or its time is up."""
        try:
            self.done.result(max(0, self.patience - time.monotonic()))
        except TimeoutError:
            self._is_late()

    async def wait_async(self) -> None:
        """Do so on the event loop."""
        done = asyncio.wrap_future(self.done)
        await asyncio.wait([done], timeout=max(0, self.patience - time.monotonic()))
        if not self.done.done():
            self._is_late()

    def _is_late(self) -> None:
        with self.lock:
            if self.is_overdue or self.done.done():
                return
            self.is_overdue = True
        name = self.connection.name
        last = self._last_fetch()
        if not self.has_begun:
            log.warning(
                "group %r is not closed after %s s, since its open still runs. If that "
                "works, it is closed then",
                name,
                self.limit,
            )
        elif last is not None:
            log.warning(
                "group %r is not closed after %s s, since a fetch of %r still runs. "
                "It closes once that ends",
                name,
                self.limit,
                last.name,
            )
        else:
            log.warning("group %r is still closing after %s s", name, self.limit)

    def _last_fetch(self) -> Source[Any] | None:
        """Return a source of the group that is being fetched, if one is."""
        for source in self.connection.run:
            if source._running is not None:
                return source
        return None

    def _run(self) -> None:
        try:
            try:
                self.quiet.result(max(0, self.until - time.monotonic()))
            except TimeoutError:
                if not self.is_awaited:
                    self._is_late()
                self.quiet.result()
            self.connection._check("close", self.close())
        except BaseException:
            log.exception("the close of group %r raised", self.connection.name)
        finally:
            self.finish()

    def _begin(self) -> None:
        self.task = asyncio.get_running_loop().create_task(self._run_async())

    async def _run_async(self) -> None:
        name, has_called = self.connection.name, False
        try:
            quiet = asyncio.wrap_future(self.quiet)
            left = max(0, self.until - time.monotonic())
            if not (await asyncio.wait([quiet], timeout=left))[0]:
                if not self.is_awaited:
                    self._is_late()
                await quiet
            has_called = True
            try:
                async with asyncio.timeout(self.limit) as limit:
                    await self.close()
            except TimeoutError:
                if not limit.expired():
                    raise
                said = "the close of group %r was cut off at %s s"
                log.warning(said, name, self.limit)
        except asyncio.CancelledError:
            assert self.task is not None
            if not self.task.cancelling():
                # It comes of what close awaited, such as a task that it cancelled.
                log.exception("the close of group %r raised", name)
                return
            why = "its event loop has ended"
            if has_called:
                log.warning("the close of group %r was cut off: %s", name, why)
            else:
                log.warning("group %r was not closed: %s", name, why)
            raise
        except Exception:
            log.exception("the close of group %r raised", name)
        finally:
            self.finish()
