"""The public CancelToken: the compiled token, with its documentation."""

from __future__ import annotations

from aloy.concurrency import _core
from aloy.concurrency._core import Pending


class CancelToken(_core.CancelToken):
    """A stop signal for threads and asyncio tasks, with an optional time limit.

    Use it to tell every worker to stop, or to give all the steps of a
    request one deadline. A value sent to a ``Channel`` reaches one receiver,
    and a token reaches everyone.

    >>> import threading
    >>> stop = CancelToken()
    >>> def worker() -> None:
    ...     while not stop.wait(60.0):  # wakes at once when stop is set
    ...         print("a minute has passed")
    >>> threads = [threading.Thread(target=worker) for _ in range(4)]
    >>> for thread in threads:
    ...     thread.start()
    >>> stop.cancel()  # on any thread
    >>> for thread in threads:
    ...     thread.join()

    With a ``timeout`` in seconds the token sets itself, so it is a deadline.
    Pass one token down through a request, and each step can see how long is
    left:

    >>> deadline = CancelToken(timeout=5.0)
    >>> deadline.cancelled
    False
    >>> 0.0 < deadline.remaining <= 5.0
    True

    Calls and their cost:

    - ``cancel()``: set the token, which wakes every thread and task that
      waits on it. Setting it again does no harm. A signal's handler can call
      it too, so a program can stop cleanly on SIGTERM. O(1) for each of them.
    - ``token.cancelled``: whether it is set, by ``cancel()`` or by its
      timeout. O(1).
    - ``token.remaining``: the seconds left until its timeout sets it, such as
      for the timeout of an outbound call. It is 0.0 once the token is set,
      and ``None`` while it is not and has no timeout. O(1).
    - ``wait(timeout=None)``: wait until the token is set, and return whether
      it is. With a ``timeout`` in seconds, the answer is ``False`` once that
      has passed. It does not raise ``TimeoutError``. O(1).
    - ``await wait_async(timeout=None)``: the same in an asyncio task, while
      other tasks run. ``wait`` raises ``RuntimeError`` there, since it would
      block them too, unless it is given ``timeout=0``. O(1).

    To await the end of a thread in a task, have the thread set a token as the
    last thing it does. Await that, and then call ``thread.join()``, which waits
    only for the thread to leave.

    A token is set once and stays set. It cannot be cleared, so nobody can miss
    it. A ``timeout`` that is negative, or longer than 1e9 seconds, raises
    ``ValueError``. 0 makes a token that is set from the start.

    A token is made to be shared between threads and tasks, on free-threaded
    builds too: every call is atomic. No thread runs behind a timeout, so a
    token that is no longer wanted can simply be dropped. A token stays in its
    process: it cannot be copied or pickled, and it equals only itself.
    """

    # What a traceback, a repr or a help page names is the public path.
    __module__ = "aloy.concurrency"
    __slots__ = ()

    async def wait_async(self, timeout: float | None = None) -> bool:
        """Wait in an asyncio task until the token is set. Returns whether it is.

        It is wait() for a task: other tasks run while this one waits. timeout
        is in seconds, and the answer is False once it has passed.

        Cost: O(1).
        """
        begun = self._begin_wait(timeout)
        return await begun if type(begun) is Pending else begun
