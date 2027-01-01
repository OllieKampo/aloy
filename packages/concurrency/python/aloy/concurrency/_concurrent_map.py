"""The public ConcurrentMap: a dict, a lock, and a note of which keys are busy."""

from __future__ import annotations

from collections import abc
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from reprlib import recursive_repr
from threading import Condition, RLock, get_ident
from time import sleep
from types import CoroutineType
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn, Self, TypeVar, cast, overload

# As for Channel, stubtest is why this is no `class ConcurrentMap[K, V]`.
_K = TypeVar("_K")
_V = TypeVar("_V")

# How often a thread that waits for a key looks again before it sleeps. Most
# functions end sooner than a thread can go to sleep and be woken.
_LOOKS = 20

# How long it then sleeps before it looks once more, if nobody wakes it. A wait for
# a lock hides Ctrl-C until it ends on Windows, and now and then without the GIL.
_NAP = 0.05


class _Missing:
    """Stands for a default that was not given, since None may be one."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "..."


_MISSING: Any = _Missing()

# What get_or_insert finds for a key with no value.
_ABSENT: Any = object()


class KeysView(abc.KeysView[_K]):
    """The map's keys, read from one snapshot as they iterate."""

    __slots__ = ()
    _mapping: ConcurrentMap[_K, Any]

    def __reversed__(self) -> Iterator[_K]:
        return reversed(self._mapping)


class ItemsView(abc.ItemsView[_K, _V]):
    """The map's (key, value) pairs, read from one snapshot as they iterate."""

    __slots__ = ()
    _mapping: ConcurrentMap[_K, _V]

    def __iter__(self) -> Iterator[tuple[_K, _V]]:
        return iter(self._mapping.copy().items())

    def __reversed__(self) -> Iterator[tuple[_K, _V]]:
        return reversed(self._mapping.copy().items())


class ValuesView(abc.ValuesView[_V]):
    """The map's values, read from one snapshot as they iterate."""

    __slots__ = ()
    _mapping: ConcurrentMap[Any, _V]

    def __iter__(self) -> Iterator[_V]:
        return iter(self._mapping.copy().values())

    def __reversed__(self) -> Iterator[_V]:
        return reversed(self._mapping.copy().values())

    def __contains__(self, value: object) -> bool:
        return value in self._mapping.copy().values()


class ConcurrentMap(MutableMapping[_K, _V]):
    """A dict for threads to share, which can change a value in one atomic step.

    Use it to count or to group by key across threads, or for sessions,
    connections and caches that are made when first asked for. On a plain dict,
    ``hits[page] += 1`` reads and writes in two steps, and loses what another
    thread adds in between. Likewise, two threads that both find a key missing
    both make its value.

    >>> import threading
    >>> hits: ConcurrentMap[str, int] = ConcurrentMap()
    >>> def serve() -> None:
    ...     for _ in range(1000):
    ...         hits.update_value("home", lambda count: count + 1, default=0)
    >>> threads = [threading.Thread(target=serve) for _ in range(4)]
    >>> for thread in threads:
    ...     thread.start()
    >>> for thread in threads:
    ...     thread.join()
    >>> hits["home"]
    4000

    >>> def connect() -> str:
    ...     print("connecting")
    ...     return "a connection"
    >>> connections: ConcurrentMap[str, str] = ConcurrentMap()
    >>> connections.get_or_insert("db", connect)
    connecting
    'a connection'
    >>> connections.get_or_insert("db", connect)
    'a connection'

    It has every call of a dict, and two of its own:

    - ``update_value(key, fn, *, default=...)``: replace the value with
      ``fn(value)``, and return the new one. A missing key starts from
      ``default``, and raises ``KeyError`` without one. O(1) and the cost of
      ``fn``, which runs once.
    - ``get_or_insert(key, make)``: return the value, which a missing key gets
      from ``make()``. However many threads ask, ``make`` runs once. O(1) and
      the cost of ``make``.

    While a function runs, other threads that want to change that key wait.
    Changes to other keys and all reads go on, and find the old value or none.
    If the function raises, the map is unchanged, and a thread that waited for
    ``make`` calls its own. A function may read the map. If it changes the map,
    at any key, that raises ``RuntimeError``, since two such functions could wait
    for each other. So does a signal's handler or a ``__del__`` that runs on its
    thread meanwhile. A function must not wait for a thread that changes its key,
    either, as can happen if functions of two maps change each other's map.

    An ``async def`` function raises ``TypeError``, since a coroutine can be
    awaited only once. Store a task, with ``lambda: asyncio.create_task(...)``,
    which many tasks can await. One that fails stays in the map until it is
    removed. Await ``asyncio.shield(task)``, so that a caller that is cancelled
    does not cancel it for the others.

    The other calls do what a dict's do, and cost the same, except that:

    - ``for key in map``, ``items()``, ``values()`` and ``==`` read a snapshot,
      so the map may change during a loop. O(n), also to start the loop.
    - ``map.copy()`` and ``map | other`` return a plain dict, for instance for
      ``json.dumps``. Use ``copy()`` and not ``dict(map)``, which looks up one
      key after another and raises ``KeyError`` if one goes meanwhile. O(n).
    - ``update(...)``, ``map |= other`` and ``clear()`` change one key after
      another, so another thread can see some changed and some not yet.

    Every other call is atomic, on free-threaded builds too. Two calls are two
    steps, so ``map[key] += 1`` loses changes here as well.

    For short functions, a plain dict and a ``threading.Lock`` around each
    change take a quarter of the time. Use the map where a function can be slow,
    since it holds up one key and a lock holds up them all, or where the two
    calls say best what you mean. For one number use an ``AtomicInt``, and for
    settings that are replaced as a whole an ``AtomicRef``.

    An asyncio task may use the map as it would a dict. It holds up its event
    loop only while a thread runs a function on the same key.

    A map cannot be hashed because it changes. It stays in its process: it cannot
    be pickled or copied, except by ``copy()``. Type checkers take the types of
    its keys and values, as in ``ConcurrentMap[str, int]``.
    """

    # What a traceback, a repr or a help page names is the public path.
    __module__ = "aloy.concurrency"
    __slots__ = ("_busy", "_data", "_ended", "_lock", "_waiting")
    # Mapping already sets this, but where type checkers cannot see it.
    __hash__: ClassVar[None] = None  # type: ignore[assignment]

    @overload
    def __init__(self, /) -> None: ...
    @overload
    def __init__(self: ConcurrentMap[str, _V], /, **kwargs: _V) -> None: ...
    @overload
    def __init__(self, items: Mapping[_K, _V] | Iterable[tuple[_K, _V]], /) -> None: ...
    @overload
    def __init__(
        self: ConcurrentMap[str, _V],
        items: Mapping[str, _V] | Iterable[tuple[str, _V]],
        /,
        **kwargs: _V,
    ) -> None: ...
    def __init__(self, items: Any = (), /, **kwargs: Any) -> None:
        # Reads look here without a lock. It changes only under the lock.
        self._data: dict[_K, _V] = _as_dict(items, kwargs)
        # The keys that a function is at work on, and on which thread.
        self._busy: dict[_K, int] = {}
        # One that a thread may take again, since a value that goes can have a
        # __del__ that changes the map.
        self._lock = RLock()
        self._ended = Condition(self._lock)
        self._waiting = 0

    @overload
    @classmethod
    def fromkeys[T](
        cls, iterable: Iterable[T], value: None = None, /
    ) -> ConcurrentMap[T, Any | None]: ...
    @overload
    @classmethod
    def fromkeys[T, S](
        cls, iterable: Iterable[T], value: S, /
    ) -> ConcurrentMap[T, S]: ...
    @classmethod
    def fromkeys(
        cls, iterable: Iterable[Any], value: Any = None, /
    ) -> ConcurrentMap[Any, Any]:
        """Make a map whose keys come from an iterable, each with one value.

        >>> ConcurrentMap.fromkeys(["a", "b"], 0)
        ConcurrentMap({'a': 0, 'b': 0})

        Cost: O(n).
        """
        return cast("type[ConcurrentMap[Any, Any]]", cls)(
            dict.fromkeys(iterable, value)
        )

    def update_value(
        self, key: _K, fn: Callable[[_V], _V], *, default: _V = _MISSING
    ) -> _V:
        """Replace the value with fn(value) in one step, and return the new one.

        >>> stock = ConcurrentMap(tea=3)
        >>> stock.update_value("tea", lambda count: count - 1)
        2
        >>> stock.update_value("cake", lambda count: count + 5, default=0)
        5

        A missing key starts from default, and raises KeyError without one. fn
        runs once. Other changes to the key wait for it, and if it raises,
        nothing changes. It raises RuntimeError if fn changes the map, and
        TypeError if fn is an async def function.

        Cost: O(1), and that of fn.
        """
        # Threads that use other keys wait for the lock as well. So it is held for
        # as short as can be, and attributes are looked up first.
        lock, busy, data = self._lock, self._busy, self._data
        looks, mine, thread = _LOOKS, False, get_ident()
        try:
            while True:
                with lock:
                    # list() copies in one step, as keys are let go with no lock.
                    if busy and (not looks or thread in list(busy.values())):
                        self._wait_for(key)
                    if key not in busy:
                        busy[key] = thread
                        mine = True
                        break
                while looks and key in busy:
                    looks -= 1
                    sleep(0)
            # Not before the key is busy. A signal's handler or a __del__ can run on
            # this thread at any moment, and the lock does not keep it out.
            value = data.get(key, _MISSING)
            known = value is not _MISSING
            if not known:
                value = default
                if value is _MISSING:
                    raise _no_value(key)
            new = fn(value)
            if isinstance(new, CoroutineType):
                new.close()  # or Python warns that nobody awaited it
                raise TypeError(
                    "the function returned a coroutine, which can be awaited only "
                    "once; pass one that returns the value itself, or a task, for "
                    "instance from asyncio.create_task()"
                )
            if known:
                # This takes no lock, since the map's keys stay as they are.
                data[key] = new
            else:
                with lock:
                    data[key] = new
            return new
        finally:
            # Nor does this, since Ctrl-C can end a wait for the lock, and the key
            # has to be let go all the same.
            if mine:
                try:
                    del busy[key]
                except BaseException:  # Ctrl-C, in a __hash__ of the key's own
                    busy.pop(key, None)
                    raise
                if self._waiting:
                    with lock:
                        self._ended.notify_all()

    def get_or_insert(self, key: _K, make: Callable[[], _V]) -> _V:
        """Return the value of a key, which a missing one gets from make().

        >>> sessions: ConcurrentMap[str, list[str]] = ConcurrentMap()
        >>> sessions.get_or_insert("ada", list).append("signed in")
        >>> sessions.get_or_insert("ada", list)
        ['signed in']

        make runs once, however many threads ask, and the others wait for it. If
        it raises, the key stays missing, and a thread that waited calls its own
        make. It raises RuntimeError if make changes the map, and TypeError if
        make is an async def function.

        Cost: O(1), and that of make.
        """
        value: _V = self._data.get(key, _ABSENT)
        if value is not _ABSENT:
            return value
        # Another thread may have made it by the time that this one has the key.
        return self.update_value(
            key, lambda value: make() if value is _ABSENT else value, default=_ABSENT
        )

    def _wait_for(self, key: _K) -> None:
        """Wait until no function is at work on a key. The caller has the lock."""
        busy = self._busy
        if get_ident() in list(busy.values()):
            raise RuntimeError(
                "a function that a ConcurrentMap is running tried to change the map, "
                "and could wait for itself; have it only read the map, and make the "
                "other change before or after the call"
            )
        self._waiting += 1
        try:
            while key in busy:
                self._ended.wait(_NAP)
        finally:
            self._waiting -= 1

    def __getitem__(self, key: _K) -> _V:
        return self._data[key]

    def __setitem__(self, key: _K, value: _V) -> None:
        with self._lock:
            if self._busy:
                self._wait_for(key)
            self._data[key] = value

    def __delitem__(self, key: _K) -> None:
        with self._lock:
            if self._busy:
                self._wait_for(key)
            del self._data[key]

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[_K]:
        return iter(self.copy())

    def __reversed__(self) -> Iterator[_K]:
        return reversed(self.copy())

    def keys(self) -> KeysView[_K]:
        """Return the keys, as a set-like view.

        >>> sorted(ConcurrentMap(a=1, b=2).keys() & {"b", "c"})
        ['b']

        Cost: O(n) to iterate, from a snapshot.
        """
        return KeysView(self)

    def items(self) -> ItemsView[_K, _V]:
        """Return the (key, value) pairs, as a set-like view.

        >>> list(ConcurrentMap(a=1, b=2).items())
        [('a', 1), ('b', 2)]

        Cost: O(n) to iterate, from a snapshot.
        """
        return ItemsView(self)

    def values(self) -> ValuesView[_V]:
        """Return the values, as a view.

        >>> list(ConcurrentMap(a=1, b=2).values())
        [1, 2]

        Cost: O(n) to iterate, from a snapshot.
        """
        return ValuesView(self)

    @overload
    def get(self, key: _K, /, default: None = None) -> _V | None: ...
    @overload
    def get(self, key: _K, /, default: _V) -> _V: ...
    @overload
    def get[T](self, key: _K, /, default: T) -> _V | T: ...
    def get(self, key: _K, /, default: Any = None) -> Any:
        """Return the value of a key, or default if it is missing.

        Cost: O(1).
        """
        return self._data.get(key, default)

    @overload
    def pop(self, key: _K, /, default: _Missing = ...) -> _V: ...
    @overload
    def pop(self, key: _K, /, default: _V) -> _V: ...
    @overload
    def pop[T](self, key: _K, /, default: T) -> _V | T: ...
    def pop(self, key: _K, /, default: Any = _MISSING) -> Any:
        """Remove a key and return its value, or default if it is missing.

        Without a default, a missing key raises KeyError.

        Cost: O(1).
        """
        with self._lock:
            if self._busy:
                self._wait_for(key)
            if default is _MISSING:
                return self._data.pop(key)
            return self._data.pop(key, default)

    def popitem(self) -> tuple[_K, _V]:
        """Remove the key that was added last, and return it with its value.

        An empty map raises KeyError.

        Cost: O(1).
        """
        with self._lock:
            while self._busy and self._data:
                key = next(reversed(self._data))
                self._wait_for(key)
                # Another thread can have changed the map during a wait.
                if self._data and key is next(reversed(self._data)):
                    break
            return self._data.popitem()

    def clear(self) -> None:
        """Remove every key that the map has now, one after another.

        Cost: O(n).
        """
        for key in self:
            self.pop(key, None)

    if not TYPE_CHECKING:  # These have the types that the base classes give them.

        def setdefault(self, key, default=None, /):
            """Return the value of a key, which a missing one gets from default.

            To make a value only if it is needed, use get_or_insert().

            Cost: O(1).
            """
            value = self._data.get(key, _ABSENT)
            if value is not _ABSENT:
                return value
            with self._lock:
                if self._busy:
                    self._wait_for(key)
                return self._data.setdefault(key, default)

        def update(self, items=(), /, **kwargs):
            """Set many keys, one after another, as dict.update does.

            Cost: O(n) for n items.
            """
            for key, value in _as_dict(items, kwargs).items():
                self[key] = value

        @recursive_repr("ConcurrentMap({...})")  # for a map that holds itself
        def __repr__(self):
            return f"ConcurrentMap({self.copy()!r})"

    def copy(self) -> dict[_K, _V]:
        """Return a plain dict of what the map holds at one moment.

        >>> ConcurrentMap(a=1).copy()
        {'a': 1}

        Cost: O(n).
        """
        # Without the lock, a key whose own __eq__ runs during the copy could
        # let another thread change the dict halfway.
        with self._lock:
            # Without the GIL, dict.copy() waits for a lock that it holds itself, if
            # keys have been removed. Python ends that, on a busy machine after 0.1 s.
            return dict(self._data)

    def __or__[L, W](self, other: Mapping[L, W], /) -> dict[_K | L, _V | W]:
        if not isinstance(other, Mapping):
            return NotImplemented
        return {**self.copy(), **_as_dict(other, {})}

    def __ror__[L, W](self, other: Mapping[L, W], /) -> dict[_K | L, _V | W]:
        if not isinstance(other, Mapping):
            return NotImplemented
        return {**_as_dict(other, {}), **self.copy()}

    def __ior__(  # type: ignore[misc]  # | gives a plain dict, and |= changes the map
        self, other: Mapping[_K, _V] | Iterable[tuple[_K, _V]], /
    ) -> Self:
        self.update(other)
        return self

    def __reduce__(self) -> NoReturn:
        raise TypeError(
            "a ConcurrentMap cannot be copied or pickled, since a change to one would "
            "not reach the other; pass the map itself to a thread, or use map.copy(), "
            "which returns a plain dict"
        )


def _as_dict(items: Any, kwargs: dict[str, Any]) -> dict[Any, Any]:
    if isinstance(items, ConcurrentMap):
        items = items.copy()
    return dict(items, **kwargs)


def _no_value(key: object) -> KeyError:
    error = KeyError(key)
    error.add_note("The key is missing. To start from a value, pass default=.")
    return error
