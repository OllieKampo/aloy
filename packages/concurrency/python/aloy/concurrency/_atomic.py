"""The public AtomicInt and AtomicRef: the compiled types, documented."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from typing import Self

    from typing_extensions import disjoint_base as _compiled

from aloy.concurrency import _core

# As for Channel, stubtest is why this is no `class AtomicRef[T]`.
_T = TypeVar("_T")

if not TYPE_CHECKING:

    def _compiled(documented):
        """Give the docstring of a class to its compiled base, and return that.

        Python calls a method faster on an object of the very class that
        defines it than on one of a subclass. For ``add`` that is a tenth of
        the time.
        """
        base = documented.__base__
        base.__doc__ = documented.__doc__
        return base


@_compiled
class AtomicInt(_core.AtomicInt):
    """An integer that threads can change at the same time and lose nothing.

    Use it to count across threads, such as for requests served or jobs left,
    or to hand out numbers. ``count += 1`` on a plain ``int`` reads and writes
    in two steps, and loses what other threads add in between. A lock around it
    works too, and takes two to four times as long.

    >>> import threading
    >>> served = AtomicInt()
    >>> def handle_requests() -> None:
    ...     for _ in range(1000):
    ...         served.add(1)
    >>> threads = [threading.Thread(target=handle_requests) for _ in range(4)]
    >>> for thread in threads:
    ...     thread.start()
    >>> for thread in threads:
    ...     thread.join()
    >>> served.value
    4000

    Each change returns a value, which belongs to that very change:

    >>> ticket = served.add(1)  # nobody else gets this number
    >>> ticket
    4001
    >>> served.set(0)  # read and reset, with nothing lost between the two
    4001

    Calls and their cost:

    - ``AtomicInt(value=0)``: holds a number of 64 bits, from ``-2**63`` to
      ``2**63 - 1``. A larger one raises ``OverflowError``.
    - ``count.value``: the number it holds. It is read-only: ``count.value += 1``
      raises ``AttributeError``. O(1).
    - ``add(delta, /)``: add a number, which may be negative, and return the new
      value. If that does not fit in 64 bits it raises ``OverflowError``, and
      nothing changes. O(1).
    - ``set(value)``: replace the value, and return the one it replaced. O(1).
    - ``compare_and_set(expected, new)``: set the value to ``new`` if it is
      ``expected``, and return whether it was. O(1).
    - ``update(fn)``: replace the value with ``fn(value)``, and return the new
      one, such as ``peak.update(lambda now: max(now, size))`` for the highest
      so far. ``fn`` is called again if another thread has changed the value
      meanwhile, so it must do nothing but work out the new one. If it raises,
      nothing changes. O(1) and the cost of ``fn``, for each try.

    Every call is atomic, on free-threaded builds too, and none of them waits,
    so an asyncio task can use it as well. Two calls are two steps: another
    thread can come between ``count.value`` and ``count.set(...)``.

    An ``AtomicInt`` holds a number and is not one. It equals only itself, and
    ``count == 5``, ``count > 5`` and ``count += 1`` raise ``TypeError``. It is
    always true, also at 0. It stays in its process: it cannot be copied or
    pickled. On free-threaded 3.14 and 3.15, one that several threads have added
    to at the very same moment is freed by the garbage collector, and no longer
    as soon as nothing refers to it. So after ``gc.disable()`` it stays.
    """


class AtomicRef(_core.AtomicRef[_T]):
    """A reference to one object, which threads can replace in one atomic step.

    Use it for something that is read often and replaced now and then, such as
    a program's settings, a routing table or a loaded model. A reader gets the
    whole of the old object or the whole of the new one, never waits while a
    new one is made, and pays about as much as for any attribute. For an object
    too large to copy, use an ``RWLock``. Threads that do little but replace it
    are faster with a ``threading.Lock`` around an attribute, since ``update``
    starts over whenever another thread got in first.

    >>> config = AtomicRef({"debug": False, "limit": 10})
    >>> config.value["limit"]
    10
    >>> config.update(lambda old: {**old, "debug": True})
    {'debug': True, 'limit': 10}
    >>> config.value["debug"]
    True

    Replace the object, and do not change it in place, since others may be
    reading it. A frozen dataclass or a tuple makes sure of that. A reader that
    needs two parts of it takes ``ref.value`` once, and gets both from that.

    Calls and their cost:

    - ``ref.value``: the object it holds. It is read-only: ``ref.value = new``
      raises ``AttributeError``. O(1).
    - ``set(value)``: replace the object, and return the one it replaced. O(1).
    - ``update(fn)``: replace the object with ``fn(object)``, and return the
      new one. ``fn`` is called again if another thread has replaced the object
      meanwhile, so it must do nothing but make the new one. If it raises,
      nothing changes. An ``async def`` function raises ``TypeError``, so await
      what the new object needs first. O(1) and the cost of ``fn``, for each try.
    - ``compare_and_set(expected, new)``: replace the object with ``new`` if it
      is ``expected``, and return whether it was. O(1). It has to be the very
      object that ``ref.value`` returned, and not one that equals it, so for a
      number use an ``AtomicInt``.

    Every call is atomic, on free-threaded builds too, and none of them waits,
    so an asyncio task can use it as well. An ``AtomicRef`` equals only itself,
    whatever it holds, and is always true. It stays in its process: it cannot
    be copied or pickled.
    """

    # What a traceback, a repr or a help page names is the public path.
    __module__ = "aloy.concurrency"

    if TYPE_CHECKING:

        @property
        def value(self) -> _T: ...

    else:
        # The compiled class replaces what is in this slot. src/atomic.rs says
        # why it is here.
        __slots__ = {
            "value": "The object it holds. To replace it, call set() or update().\n\n"
            "Cost: O(1)."
        }

    def __new__(cls, value: _T) -> Self:
        self = super().__new__(cls, value)
        _SLOT.__set__(self, value)
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "value":
            raise AttributeError(_READ_ONLY)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if name == "value":
            raise AttributeError(_READ_ONLY)
        super().__delattr__(name)


_SLOT: Any = AtomicRef.__dict__["value"]
_READ_ONLY = (
    "the value of an AtomicRef is read-only; call ref.set(new) to replace it, or "
    "ref.update(fn) to make the new value from the old one in one atomic step"
)
