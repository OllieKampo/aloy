"""The public Poller, which keeps its sources fetched while it runs."""

from __future__ import annotations

import asyncio
import atexit
import itertools
import threading
from asyncio import _get_running_loop
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    contextmanager,
    nullcontext,
)
from functools import partial
from types import TracebackType
from typing import Any, Self, final

from aloy.polling._callbacks import LoopCaller, ThreadCaller
from aloy.polling._clock import REAL_CLOCK, Clock, fetch_here
from aloy.polling._connection import Closing, Connection, Door, Stay
from aloy.polling._group import Members, SourceGroup, members_of
from aloy.polling._health import Health, SourceHealth
from aloy.polling._hook import FetchEvent
from aloy.polling._lanes import Lane, LoopLane, ThreadLane
from aloy.polling._manual_clock import ManualClock
from aloy.polling._source import Ear, NoFetcher, Source, is_async
from aloy.polling._waits import Wait, check_timeout, refuse_to_block


@final
class Poller:
    """Keeps any number of sources fetched, each at its own rate, while it runs.

    It runs for as long as its ``with`` or ``async with`` block does. Sources
    are read as usual inside the block, from any thread or task, and keep
    their last values after it.

    >>> from aloy.polling import ManualClock, Poller, Source
    >>> battery = Source(lambda: 81.5, name="battery", interval=10.0)
    >>> load = Source(lambda: 0.4, name="load", interval=1.0, timeout=0.5)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(battery, load, clock=clock):
    ...     clock.advance(2.5)
    ...     battery.latest().age, load.latest().age
    (2.5, 0.5)

    Every source is polled as the block starts, and then once each interval,
    but for one with no fetch function, which only holds what is pushed. One
    that was fetched shortly before waits for its ``cooldown`` first.
    One poller runs both kinds of fetch, in either kind of program:

    - A blocking fetch, a plain ``def``, runs on one of the poller's own
      threads. There are as many as there are fetches running at once, up to
      one for each such source and one more, so a fetch that hangs holds up
      no other source. Leaving the block does not wait for it, unless it is of
      a ``SourceGroup`` with a ``close``: it is left to end by itself, and its
      result is ignored. A poller that runs its source next does not fetch that
      again until then.
    - An ``async def`` fetch runs on an event loop, as a task. ``async with``
      uses the loop that is running, and ``with`` a private one on a thread
      of its own. A client that belongs to one loop is therefore best made
      by the ``open`` of a ``SourceGroup``. A fetch that takes too long
      is cancelled. Leaving the block cancels those that are running and
      waits for them to end.

    >>> import asyncio
    >>> async def read_queue() -> int:
    ...     await clock.sleep_async(0.1)  # ask the server
    ...     return 12
    >>> queue = Source(read_queue, interval=5.0)
    >>> async def main() -> int:
    ...     async with Poller(queue, battery, clock=clock):
    ...         await clock.advance_async(1.0)
    ...         return queue.latest().value
    >>> asyncio.run(main())
    12

    A program that needs data before it begins its work waits for it first:

    >>> with Poller(battery, load) as poller:
    ...     poller.wait_until_ready(timeout=5.0)
    True

    - ``Poller(*sources, clock=None, on_fetch=None)``: each is a ``Source`` or a
      ``SourceGroup``, all of whose sources it runs. One source of a group raises
      ``TypeError``, so give it the group. So does one that ``derive`` made, so
      give it what that is computed from. ``clock``
      is a ``ManualClock``, for a test that moves time by hand. ``on_fetch`` is
      called with a ``FetchEvent`` for each fetch that finishes, for a
      program's metrics. It is called as a callback is, and like one it must be
      quick: when 1,000 events wait for it, it loses the oldest.
    - ``wait_until_ready(timeout)``: block until every source has a value,
      fresh or stale, and return ``True``, or ``False`` if one still has none
      after ``timeout`` seconds or when the poller stops. The ``latest()`` of
      that one says why in its ``error``. ``None`` waits for as long as it
      takes. A source that is added meanwhile is not waited for. O(n) for n
      sources.
    - ``wait_until_ready_async(timeout)``: the same, awaited. Use it on a
      running event loop, where the other raises ``RuntimeError``.
    - ``health()``: how every source is doing, as a ``Health``, for a probe or a
      dashboard. It is no read of any source. O(n).
    - ``add(source)``: run a source or a group as well. If the poller is running,
      that begins at once. One that it has already is left as it is. O(log n) for
      each source.
    - ``remove(source)``: run a source or a group no longer, or raise ``KeyError``
      if the poller does not have it. Calls that wait for the source return as they
      do when the poller stops, and its ``updates()`` end. A fetch that is
      running is not waited for: a blocking one is left to end, an async one is
      cancelled, and what comes of it is ignored. A group is closed after that,
      and is opened again if it is added again. Callbacks stay subscribed,
      and are called again once a poller runs the source. O(n).
    - Starting costs O(n) for n sources, and each poll O(log n).

    Any thread or task can add and remove, as can a fetch or a callback. So
    one poller serves devices that come and go:

    >>> with Poller(load, clock=clock) as poller:
    ...     poller.add(battery)  # it connects
    ...     clock.advance(3.0)
    ...     poller.remove(battery)  # it is gone
    ...     clock.advance(60.0)
    ...     battery.latest().age, load.latest().age
    (63.0, 0.0)

    A poller that has stopped can start again, on threads or on any event
    loop. Its sources keep what they hold meanwhile.

    What code asked for with ``source.subscribe`` is called back on one more
    thread, or on the loop of ``async with``, and so is ``on_fetch``. Leaving
    the block waits for the calls that are left, so a callback that hangs holds
    it up, and so it does the end of a program that never leaves the block.

    The ``aloy.polling`` logger has one warning when a source starts to fail, and
    one line when it recovers, however many fetches fail in between. A poll that
    works logs nothing.

    One poller at a time runs a source: a second raises ``RuntimeError``.
    Share the sources between threads, and enter and leave the poller in one.
    It owns threads and tasks, so it does not pickle or copy.
    """

    def __init__(
        self,
        *sources: Source[Any] | SourceGroup,
        clock: ManualClock | None = None,
        on_fetch: Callable[[FetchEvent], object] | None = None,
    ) -> None:
        run = [each for source in sources for each in _run_of(source)]
        if clock is not None and not isinstance(clock, ManualClock):
            raise TypeError(
                f"clock must be a ManualClock, but was {clock!r}. "
                "Leave it out to poll in real time"
            )
        if on_fetch is not None:
            _check_hook(on_fetch)
        self._on_fetch = on_fetch
        # Each has a rank, by which those that are due at one moment go first.
        self._ranks = itertools.count()
        self._sources = dict(zip(dict.fromkeys(run), self._ranks, strict=False))
        self._groups = {
            members_of(each) for each in sources if isinstance(each, SourceGroup)
        }
        self._clock: Clock = REAL_CLOCK if clock is None else clock._hand
        # Held to change any of what follows, and never while a fetch or a
        # callback is waited for, since either may add a source.
        self._lock = threading.Lock()
        self._running = False
        # Those that it runs now, each with what fetches it. It takes others
        # and gives them up until it is to stop.
        self._run: dict[Source[Any], Lane | None] = {}
        self._taking = False
        self._threads: ThreadLane | None = None
        self._loop: LoopLane | None = None
        self._caller: ThreadCaller | LoopCaller | None = None
        # What is being closed, groups that were removed included.
        self._closings: list[Closing] = []
        # The loop lane's stay on the loop of an `async with` block.
        self._stay: AbstractAsyncContextManager[None] | None = None

    def __enter__(self) -> Self:
        self._start(ThreadCaller(self._clock, self._on_fetch))
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop()

    async def __aenter__(self) -> Self:
        loop = asyncio.get_running_loop()
        self._start(LoopCaller(self._clock, self._on_fetch, loop))
        try:
            assert self._loop is not None
            self._stay = self._loop.running()
            await self._stay.__aenter__()
        except BaseException:
            self._stop(waits=False)
            raise
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        stay, self._stay = self._stay, None
        self._stop_taking()
        self._close_groups()
        try:
            try:
                if stay is not None:
                    await stay.__aexit__(None, None, None)
            finally:
                self._stop_fetching()
            for closing in self._closings:
                await closing.wait_async()
            if isinstance(self._caller, LoopCaller):
                await self._caller.close()
        finally:
            self._stop(waits=False)

    def add(self, source: Source[Any] | SourceGroup) -> None:
        """Run a source or a group as well, from now on if the poller is running."""
        run = _run_of(source)
        groups = [members_of(source)] if isinstance(source, SourceGroup) else []
        with self._lock:
            if self._has(source):
                return
            ranked = dict(zip(run, self._ranks, strict=False))
            if self._taking:
                claimed: list[Source[Any]] = []
                try:
                    for each in [*run, *_doors_of(groups)]:
                        each._claim(self, self._clock)
                        claimed.append(each)
                    self._take(ranked, groups)
                    self._open_lanes()
                except BaseException:
                    self._let_go(claimed)
                    raise
            self._sources |= ranked
            self._groups.update(groups)

    def remove(self, source: Source[Any] | SourceGroup) -> None:
        """Run it no longer, without waiting for a fetch that is running."""
        run = _run_of(source)
        groups = [members_of(source)] if isinstance(source, SourceGroup) else []
        with self._lock:
            if not self._has(source):
                kind, name = "source", getattr(source, "name", None)
                if isinstance(source, SourceGroup):
                    kind, name = "group", members_of(source).name
                raise KeyError(
                    f"this poller has no {kind} {name!r} to remove. It runs those "
                    f"that it was made with or given by poller.add({kind})"
                )
            for each in run:
                del self._sources[each]
            self._groups.difference_update(groups)
            if self._taking:
                self._let_go([*run, *_doors_of(groups)])

    def _has(self, source: Source[Any] | SourceGroup) -> bool:
        if isinstance(source, SourceGroup):
            # Which can have no source that a poller runs.
            return members_of(source) in self._groups
        return source in self._sources

    def wait_until_ready(self, timeout: float | None) -> bool:
        """Block until every source has a value, and return whether each does."""
        if _get_running_loop() is not None:
            refuse_to_block("poller.wait_until_ready")
        with self._until_ready("wait_until_ready", timeout) as (wait, is_ready):
            while (ready := is_ready()) is None:
                if not wait.block():
                    return is_ready() is True
            return ready

    async def wait_until_ready_async(self, timeout: float | None) -> bool:
        """Do as ``wait_until_ready`` does, without blocking the event loop."""
        with self._until_ready("wait_until_ready_async", timeout) as (wait, is_ready):
            while (ready := is_ready()) is None:
                if not await wait.pause():
                    return is_ready() is True
            return ready

    def health(self) -> Health:
        """Return how every source is doing, which is no read of any."""
        with self._lock:
            sources = list(self._sources)
        ready = all(not source._is_empty(source._held) for source in sources)
        named: dict[str, SourceHealth] = {}
        # How many had each name before.
        seen: Counter[str] = Counter()
        for source in sources:
            name = source._name
            while name in named:
                seen[source._name] += 1
                name = f"{source._name} ({seen[source._name] + 1})"
            named[name] = source.health()
        return Health(ready=ready, sources=named)

    @contextmanager
    def _until_ready(
        self, call: str, timeout: float | None
    ) -> Iterator[tuple[Wait, Callable[[], bool | None]]]:
        """Give a wait for each source to have a value, and what tells if so.

        That is to be asked before each wait, and gives ``None`` if there is
        something to wait for.
        """
        if timeout is not None:
            check_timeout(timeout)
        here = fetch_here.get()
        if here is not None and here.running and here.source in self._run:
            opens = isinstance(here.source, Door)
            what = "the open of a group" if opens else "a fetch"
            raise RuntimeError(
                f"{what} of this poller called {call} on it, and would wait for "
                "itself to end. Call it where the poller is started"
            )
        with self._lock:
            sources = list(self._sources)
        empty: set[Source[Any]] = set()
        ears: dict[Source[Any], Ear] = {}

        def hear(source: Source[Any], ended: object) -> bool:
            if ended is not None and source._held.at is None:
                return False
            # It has a value, or the poller no longer runs it.
            empty.discard(source)
            if ended is None or not empty:
                wait.wake()
            return True

        def is_ready() -> bool | None:
            # A value can expire while the others are waited for.
            is_waiting = False
            missing: list[Source[Any]] = []
            for source in sources:
                with source._lock:
                    has_value = not source._is_empty(source._held)
                    if has_value or source not in self._sources:
                        continue
                    if source._poller is not self or source._fetcher is None:
                        return False
                    is_waiting = True
                    if source in empty:
                        continue
                    ears[source] = ear = partial(hear, source)
                    empty.add(source)
                    source._ears[ear] = None
                missing.append(source)
            for source in missing:
                source._touch()
            return None if is_waiting else True

        with Wait(self._clock, timeout) as wait:
            try:
                yield wait, is_ready
            finally:
                for source, ear in ears.items():
                    source._ignore(ear)

    def _start(self, caller: ThreadCaller | LoopCaller) -> None:
        """Take the sources, and start what fetches them and calls back."""
        with self._lock:
            if self._running:
                raise RuntimeError(
                    "this poller is running already. Read its sources anywhere, add "
                    "others with poller.add(source), or run them with a second Poller"
                )
            self._running = True
        try:
            with self._lock:
                for source in [*self._sources, *_doors_of(self._groups)]:
                    source._claim(self, self._clock)
                    self._run[source] = None
                self._caller = caller
                caller.open()
                if isinstance(caller, LoopCaller):
                    # Even with no use for it yet: any thread may add a source.
                    self._loop = LoopLane(self._clock)
                self._take(self._sources, self._groups)
                caller.begin()
                self._open_lanes()
                self._taking = True
        except BaseException:
            self._stop(waits=False)
            raise
        # For a program that ends without leaving the block.
        atexit.register(self._stop)

    def _take(
        self, ranked: Mapping[Source[Any], int], groups: Iterable[Members]
    ) -> None:
        """Fetch sources that are claimed, and call back for them."""
        assert self._caller is not None
        for source in ranked:
            source._attach(self._caller)
            lane: Lane | None = None
            if source._fetch is None:
                with source._lock:
                    source._join(NoFetcher())
            else:
                lane = self._lane_of(source)
            self._run[source] = lane
        doors: dict[Source[Any], int] = {}
        for connection in _connections_of(groups):
            door, run = connection.door, connection.run
            self._run[door] = lane = self._lane_of(door)
            if connection.needs_loop:
                self._loop = self._loop or LoopLane(self._clock)
            lanes = [
                (each, [source for source in run if self._run[source] is each])
                for each in (self._threads, self._loop)
                if each is not None
            ]
            connection.enter(Stay(lane, self._loop, lanes))
            doors[door] = min((ranked[source] for source in run), default=0)
        # A fetch may ask for another of these, so none starts until all are taken.
        with _held(self._threads), _held(self._loop):
            for source, rank in ranked.items():
                taken = self._run[source]
                if taken is not None:
                    taken.take(source, rank, shut=source._connection is not None)
            for each, rank in doors.items():
                taken = self._run[each]
                assert taken is not None
                taken.take(each, rank)

    def _lane_of(self, source: Source[Any]) -> Lane:
        """Return what fetches a source, made if this is the first of its kind."""
        if source._is_async:
            self._loop = self._loop or LoopLane(self._clock)
            return self._loop
        self._threads = self._threads or ThreadLane(self._clock)
        return self._threads

    def _open_lanes(self) -> None:
        """Start to fetch, on whichever threads are needed for the first time."""
        if self._threads is not None:
            self._threads.open()
        if self._loop is not None and isinstance(self._caller, ThreadCaller):
            self._loop.open()

    def _let_go(self, sources: Sequence[Source[Any]]) -> None:
        """Undo ``_take``, and give up the sources."""
        # A fetch of one may be waiting for another. What comes of it is ignored
        # by the time that the wait ends.
        for source in sources:
            lane = self._run.pop(source, None)
            if lane is not None:
                lane.drop(source)
        for source in sources:
            source._part()
            source._detach()
            if self._caller is not None:
                self._caller.forget(source)
            if isinstance(source, Door):
                self._close_group(source, waits=False)
        for source in sources:
            source._release()

    def _close_groups(self) -> None:
        """Close every group that is open, each once its last fetch has ended."""
        for source in self._run:
            if isinstance(source, Door):
                self._close_group(source, waits=True)

    def _close_group(self, door: Door, waits: bool) -> None:
        self._closings = [each for each in self._closings if not each.done.done()]
        closing = door.connection.release(waits)
        if closing is not None:
            self._closings.append(closing)

    def _stop(self, waits: bool = True) -> None:
        """Stop, and wait for groups to be closed unless an event loop runs here."""
        with self._lock:
            if not self._running:
                return
        atexit.unregister(self._stop)
        # Ctrl-C can cut short the wait for an async fetch to be cancelled, or
        # for a callback. The sources are free all the same.
        loop = self._loop
        try:
            self._stop_fetching()
            if waits:
                for closing in self._closings:
                    closing.wait()
                if loop is not None:
                    loop.join()
        finally:
            caller, self._caller = self._caller, None
            try:
                if isinstance(caller, ThreadCaller):
                    caller.close()
                elif caller is not None:
                    caller.abandon()
            finally:
                with self._lock:
                    for source in self._run:
                        source._release()
                    self._run = {}
                    self._running = False

    def _stop_taking(self) -> None:
        """Leave the sources as they are, whatever is added or removed.

        What comes of any fetch is ignored from now on. One may be waiting for
        what another gives, and would fail as that wait is ended.
        """
        with self._lock:
            self._taking = False
            for lane in (self._threads, self._loop):
                if lane is not None:
                    lane.halt()

    def _stop_fetching(self) -> None:
        """Bring no more readings, and release every call that waits for one."""
        self._stop_taking()
        self._close_groups()
        threads, self._threads = self._threads, None
        loop, self._loop = self._loop, None
        for source, lane in self._run.items():
            if lane is None:
                source._part()
        try:
            if threads is not None:
                threads.close()
        finally:
            try:
                if loop is not None:
                    loop.close()
            finally:
                for source in self._run:
                    source._detach()

    def __repr__(self) -> str:
        count = len(self._sources)
        state = "running" if self._running else "stopped"
        return f"<Poller of {count} source{'' if count == 1 else 's'}, {state}>"

    def __reduce__(self) -> str:
        raise TypeError(
            "a Poller cannot be pickled or copied. Make one where it is needed"
        )


def _connections_of(groups: Iterable[Members]) -> Iterator[Connection]:
    """Return those of the groups that have something to open or close."""
    for group in groups:
        if group.connection is not None:
            yield group.connection


def _doors_of(groups: Iterable[Members]) -> list[Source[Any]]:
    """Return what to run beside the sources of these groups."""
    return [connection.door for connection in _connections_of(groups)]


def _held(lane: Lane | None) -> AbstractContextManager[object]:
    return nullcontext() if lane is None else lane.lock


def _run_of(source: object) -> Sequence[Source[Any]]:
    """Return what to run for what a poller was given."""
    if isinstance(source, SourceGroup):
        return members_of(source).run
    if isinstance(source, type) and issubclass(source, SourceGroup):
        raise TypeError(
            f"a Poller runs an instance of {source.__qualname__}, but was given the "
            f"class. Make one first, as in {source.__name__}()"
        )
    if not isinstance(source, Source):
        raise TypeError(
            f"a Poller runs Source and SourceGroup objects, but was given {source!r}. "
            "Wrap a fetch function as Source(read_battery, interval=10.0)"
        )
    if source._group is not None:
        raise TypeError(
            f"source {source.name!r} is one of group {source._group!r}, and a Poller "
            "runs a group whole. Give it the group"
        )
    if source._roots() != (source,):
        names = ", ".join(
            dict.fromkeys(
                repr(root.name) if root._group is None else f"group {root._group!r}"
                for root in source._roots()
            )
        )
        raise TypeError(
            f"source {source.name!r} is computed, and a Poller runs what is fetched or "
            f"pushed. Give it what that is computed from: {names}"
        )
    return (source,)


def _check_hook(on_fetch: Any) -> None:
    if not callable(on_fetch):
        raise TypeError(
            f"on_fetch must be a function of a FetchEvent, but was {on_fetch!r}. "
            "Pass one, as in Poller(battery, on_fetch=record)"
        )
    if is_async(on_fetch):
        raise TypeError(
            f"on_fetch is an async function, {on_fetch!r}, and is called with "
            "nothing to await it. Pass a plain one, which can put the event on a "
            "queue for a task"
        )
