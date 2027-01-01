"""Channels with select, atomics and locks, for threads and asyncio.

Every public name is listed in ``__all__`` and documented with a runnable
example. The compiled module ``_core`` is private.

>>> import aloy.concurrency
>>> isinstance(aloy.concurrency.__version__, str)
True
"""

# Waking a task needs `_task`, and is no time for an import.
from aloy.concurrency import _task as _task
from aloy.concurrency._atomic import AtomicInt, AtomicRef
from aloy.concurrency._cancel_token import CancelToken
from aloy.concurrency._channel import Channel
from aloy.concurrency._concurrent_map import ConcurrentMap
from aloy.concurrency._core import ChannelClosed, __version__, select
from aloy.concurrency._rwlock import RWLock
from aloy.concurrency._select import select_async
from aloy.concurrency._tick import tick

__all__ = [
    "AtomicInt",
    "AtomicRef",
    "CancelToken",
    "Channel",
    "ChannelClosed",
    "ConcurrentMap",
    "RWLock",
    "__version__",
    "select",
    "select_async",
    "tick",
]
