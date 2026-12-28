"""The public RWLock: the compiled lock, with its documentation."""

from __future__ import annotations

from aloy.concurrency import _core


class RWLock(_core.RWLock):
    """A lock that many threads can hold to read, or one alone to write.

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

    For a read that takes less than a few microseconds a ``threading.Lock`` is
    faster, however many read. For settings, or anything else that is small
    enough to copy, use an ``AtomicRef``, whose readers never wait.

    Calls and their cost:

    - ``with lock.read():`` holds the lock to read. It waits while somebody
      writes, or waits to write. O(r) for r readers at the time.
    - ``with lock.write():`` holds the lock to write. It waits until nobody
      else has the lock. O(r) as well.

    Each takes a ``timeout`` in seconds, as in ``lock.read(timeout=0.5)``. Once
    that has passed, the ``with`` statement raises ``TimeoutError`` and its
    block does not run. With 0 it does not wait. A ``timeout`` that is
    negative, or longer than 1e9 seconds, raises ``ValueError``.

    Neither side can starve the other. A writer that waits holds back new
    readers, and once a writer has finished, the readers that wait by then go
    before the next writer.

    A thread cannot take a lock that it holds already, not even to read twice.
    That raises ``RuntimeError`` each time, since it would wait for itself as
    soon as a writer came in between. So take the lock once, around everything
    that needs it. To go from reading to writing, let go, take it to write, and
    look again, since another may have written in between.

    The lock guards what a program agrees that it guards, and stops nobody who
    does not ask for it. An ``RWLock`` equals only itself, and stays in its
    process: it cannot be copied or pickled.
    """

    # What a traceback, a repr or a help page names is the public path.
    __module__ = "aloy.concurrency"
    __slots__ = ()
