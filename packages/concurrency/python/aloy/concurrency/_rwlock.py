"""The public RWLock: the compiled lock, with its documentation."""

from __future__ import annotations

from types import TracebackType

from aloy.concurrency import _core


class RWLock(_core.RWLock):
    """A lock that many can hold to read, or one alone to write.

    Use it for something that is read far more often than it is changed, where
    a read takes a while or itself waits, such as a file, an index or a cache
    that is too large to copy.

    >>> import threading
    >>> lock = RWLock()
    >>> prices = {"tea": 3, "cake": 5}
    >>> def total() -> int:
    ...     with lock.read():  # beside other readers
    ...         return sum(prices.values())
    >>> def raise_prices() -> None:
    ...     with lock.write():  # alone, so nobody sees half of the change
    ...         for name in prices:
    ...             prices[name] += 1
    >>> thread = threading.Thread(target=raise_prices)
    >>> thread.start()
    >>> thread.join()
    >>> total()
    10

    It pays when reads would hold each other up. With the GIL, that is when they
    wait, as for a file, since only one thread runs Python at a time anyway. On a
    free-threaded build, it is also when each takes more than about a
    microsecond. For shorter reads, or if writes are common, a
    ``threading.Lock`` is often faster, which depends on the machine. For
    settings, or anything else that is small enough to copy, use an
    ``AtomicRef``, whose readers never wait.

    Calls and their cost:

    - ``with lock.read():`` holds the lock to read. It waits while somebody
      writes, or waits to write. O(r) for r readers at the time.
    - ``with lock.write():`` holds the lock to write. It waits until nobody
      else has the lock. O(r) as well.
    - ``async with lock.read_async():`` and ``async with lock.write_async():``
      do the same in an asyncio task, on the same lock, while other tasks run.
      ``with lock.read():`` raises ``RuntimeError`` there, since it would block
      them too, unless it is given ``timeout=0``.

    Each takes a ``timeout`` in seconds, as in ``lock.read(timeout=0.5)``. Once
    that has passed, the ``with`` statement raises ``TimeoutError`` and its
    block does not run. With 0 it does not wait. A ``timeout`` that is
    negative, or longer than 1e9 seconds, raises ``ValueError``.

    Neither side can starve the other. A writer that waits holds back new
    readers, and once a writer has finished, the readers that wait by then go
    before the next writer.

    A thread or task cannot take a lock that it holds already, not even to read
    twice. That raises ``RuntimeError`` each time, since it would wait for itself
    as soon as a writer came in between. So take the lock once, around everything
    that needs it. To go from reading to writing, let go, take it to write, and
    look again, since another may have written in between.

    A lock is let go at the latest once what ``read()`` or ``write()`` returned is
    thrown away. So Ctrl-C leaves no ``RWLock`` held, whenever it comes. In an
    ``async with``, the error can keep the lock held until it has been dealt with.

    A lock is made to be shared between threads and tasks, on free-threaded
    builds too. It guards what a program agrees that it guards, and stops nobody
    who does not ask for it. An ``RWLock`` equals only itself, and stays in its
    process: it cannot be copied or pickled.
    """

    # What a traceback, a repr or a help page names is the public path.
    __module__ = "aloy.concurrency"
    __slots__ = ()

    def read_async(self, *, timeout: float | None = None) -> AsyncGuard:
        """Hold the lock to read in a task: `async with lock.read_async():`.

        It is read() for asyncio: other tasks run while this one waits. The
        async with statement raises TimeoutError and RuntimeError as with does.

        Cost: O(r) for r readers at the time.
        """
        return AsyncGuard(self, False, timeout)

    def write_async(self, *, timeout: float | None = None) -> AsyncGuard:
        """Hold the lock to write in a task: `async with lock.write_async():`.

        It is write() for asyncio: other tasks run while this one waits. The
        async with statement raises TimeoutError and RuntimeError as with does.

        Cost: O(r) for r readers at the time.
        """
        return AsyncGuard(self, True, timeout)


class AsyncGuard(_core.AsyncGuard):
    """What ``read_async()`` and ``write_async()`` return, for ``async with``."""

    __slots__ = ()

    async def __aenter__(self) -> None:
        """Wait until the task has the lock."""
        begun = self._begin_enter()
        if begun is not None:
            await begun

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Let go of the lock."""
        self._exit()
