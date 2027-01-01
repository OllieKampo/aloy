"""Sources that a class declares, so that each instance has its own."""

from __future__ import annotations

import functools
import graphlib
import inspect
from collections.abc import Callable, Coroutine, Mapping, Sequence
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    NamedTuple,
    Protocol,
    Self,
    TypeVar,
    cast,
    overload,
)

from aloy.polling._connection import Connection
from aloy.polling._derive import Derived, check_function, signature_of
from aloy.polling._fetched import Fetched
from aloy.polling._source import Source, name_of, positive_seconds

if TYPE_CHECKING:
    from aloy.polling._poller import Poller

# Not `class Declared[T]`, for the reason that _reading.py gives.
_T_co = TypeVar("_T_co", covariant=True)
_F_co = TypeVar("_F_co", bound=Callable[..., Any], covariant=True)
_A = TypeVar("_A")


class Declared(Generic[_T_co]):  # noqa: UP046
    """A source that each instance of a class is to have.

    On the class, the attribute is this. An instance keeps its source in its own
    ``__dict__`` under the same name, where Python looks first.
    """

    # What the program made it with.
    _how: ClassVar[str]
    # The attribute that it is, and of which class.
    _name = _owner = ""

    def __set_name__(self, owner: type, name: str) -> None:
        if self._name not in ("", name):
            raise TypeError(
                f"{self!r} is given a second name, {name!r}, and a source has one. "
                f"Declare another with {self._how}, or use {self._name!r}"
            )
        self._name, self._owner = name, owner.__qualname__

    @overload
    def __get__(self, group: None, owner: type) -> Self: ...
    @overload
    def __get__(self, group: object, owner: type) -> Source[_T_co]: ...
    def __get__(self, group: object, owner: type) -> Self | Source[_T_co]:
        if group is None:
            return self
        if not isinstance(group, SourceGroup):
            raise TypeError(
                f"{self!r} declares a source of a SourceGroup, which "
                f"{owner.__qualname__} is not. Write class "
                f"{owner.__name__}(SourceGroup)"
            )
        members_of(group)
        cls = type(group)
        if getattr(cls, self._name, None) is not self:
            # This was reached by super().
            raise AttributeError(
                f"{cls.__qualname__} replaces {self!r}, so its instances have no "
                f"source for that. {self._instead()}"
            )
        source = group.__dict__.get(self._name)
        if source is None:
            raise AttributeError(
                f"this {cls.__qualname__} has no source for {self!r}, which was "
                "deleted, or put on the class once that was made. Declare it inside "
                "the class"
            )
        return cast("Source[_T_co]", source)

    def _instead(self) -> str:
        """Say what to use in place of ``super()``, once this is replaced."""
        return f"Use self.{self._name}, which is the one that they have"

    def __repr__(self) -> str:
        return f"<{self._how} {self._owner}.{self._name}>"


class Polled(Declared[_T_co], Generic[_T_co, _F_co]):  # noqa: UP046
    """What ``polled`` makes of a method, which is the fetch of each source."""

    _how = "polled"

    def __init__(self, method: _F_co, policy: Mapping[str, Any]) -> None:
        _wear(self, method)
        self._fetch = method
        self._policy = policy

    @property
    def fetch(self) -> _F_co:
        """The method as it was written, to call with an instance."""
        return self._fetch

    def _instead(self) -> str:
        return f"To add to its method, call {self._owner}.{self._name}.fetch(self)"

    def _make(self, group: SourceGroup, name: str) -> Source[Any]:
        fetch = functools.partial(self._fetch, group)
        return Source(fetch, name=name, **self._policy)


class Computed(Declared[_T_co], Generic[_T_co, _F_co]):  # noqa: UP046
    """What ``derived`` makes of a method, which computes each source's value."""

    _how = "derived"

    def __init__(self, method: _F_co, inputs: Sequence[Input[Any]]) -> None:
        _wear(self, method)
        self._function = method
        self._inputs = inputs

    @property
    def function(self) -> _F_co:
        """The method as it was written, to call with an instance and the values."""
        return self._function

    def _instead(self) -> str:
        called = f"{self._owner}.{self._name}.function(self, ...)"
        return f"To add to its method, call {called} with the values"


class Pushed(Declared[_T_co]):
    """What ``pushed`` makes, for sources that fetch nothing."""

    _how = "pushed"

    def __init__(self, policy: Mapping[str, Any]) -> None:
        self._policy = policy

    def _make(self, group: SourceGroup, name: str) -> Source[Any]:
        return Source(name=name, **self._policy)


# What a source can be derived from. To a type checker, one that `pushed` declares
# is the Source that its annotation says.
Input = Declared[_A] | Source[_A]


class Poll(Protocol):
    """Turns a method into a source, whose type is that of what it returns."""

    @overload
    def __call__[R](
        self, method: Callable[[Any], Coroutine[Any, Any, Fetched[R]]], /
    ) -> Polled[R, Callable[[Any], Coroutine[Any, Any, Fetched[R]]]]: ...
    @overload
    def __call__[R](
        self, method: Callable[[Any], Coroutine[Any, Any, R]], /
    ) -> Polled[R, Callable[[Any], Coroutine[Any, Any, R]]]: ...
    @overload
    def __call__[R](
        self, method: Callable[[Any], Fetched[R]], /
    ) -> Polled[R, Callable[[Any], Fetched[R]]]: ...
    @overload
    def __call__[R](
        self, method: Callable[[Any], R], /
    ) -> Polled[R, Callable[[Any], R]]: ...


def polled(
    *,
    interval: float,
    timeout: float | None = None,
    idle_timeout: float | None = None,
    cooldown: float | None = None,
    fresh_for: float | None = None,
    expires_after: float | None = None,
) -> Poll:
    """Turn a method of a ``SourceGroup`` into a source that it fetches.

    The method is a ``def`` or an ``async def`` that takes ``self`` alone, and
    returns the value. The settings are those of a ``Source``.

    >>> from aloy.polling import ManualClock, Poller, SourceGroup, polled
    >>> class Robot(SourceGroup):
    ...     @polled(interval=10.0, timeout=2.0)
    ...     def battery(self) -> float:
    ...         return 81.5  # ask the robot
    >>> robot = Robot(name="spot-3")
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(robot, clock=clock):
    ...     clock.advance(0)
    >>> robot.battery
    <Source 'spot-3.battery', every 10.0 s, fresh>

    On the class, ``Robot.battery`` is what was declared. Its ``fetch`` is the
    method as it was written, for a test, or for a subclass that adds to it:

    >>> Robot.battery.fetch(robot)
    81.5

    What a fetch needs, such as a client or an address, it finds on ``self``. A
    method that takes anything else raises ``TypeError``, as does a setting that
    a ``Source`` would refuse, both as the class is made. Any thread or task can
    read the source. To make one is O(1) for each instance.
    """
    policy: dict[str, Any] = {
        "interval": interval,
        "timeout": timeout,
        "idle_timeout": idle_timeout,
        "cooldown": cooldown,
        "fresh_for": fresh_for,
        "expires_after": expires_after,
    }
    # What is wrong with these is said here, and not once an instance is made.
    Source(_fetch_nothing, **policy)

    def declare(method: Any) -> Any:
        _check_method(method, "polled(interval=10.0)")
        _check_takes_self_alone(method)
        return Polled(method, policy)

    return declare


@overload
def derived[A, R](
    a: Input[A], /
) -> Callable[[Callable[[Any, A], R]], Computed[R, Callable[[Any, A], R]]]: ...
@overload
def derived[A, B, R](
    a: Input[A], b: Input[B], /
) -> Callable[[Callable[[Any, A, B], R]], Computed[R, Callable[[Any, A, B], R]]]: ...
@overload
def derived[A, B, C, R](
    a: Input[A], b: Input[B], c: Input[C], /
) -> Callable[
    [Callable[[Any, A, B, C], R]], Computed[R, Callable[[Any, A, B, C], R]]
]: ...
@overload
def derived[A, B, C, D, R](
    a: Input[A], b: Input[B], c: Input[C], d: Input[D], /
) -> Callable[
    [Callable[[Any, A, B, C, D], R]], Computed[R, Callable[[Any, A, B, C, D], R]]
]: ...
@overload
def derived[R](
    a: Input[Any],
    b: Input[Any],
    c: Input[Any],
    d: Input[Any],
    e: Input[Any],
    /,
    *more: Input[Any],
) -> Callable[[Callable[..., R]], Computed[R, Callable[..., R]]]: ...
def derived(*sources: Input[Any]) -> Any:
    """Turn a method of a ``SourceGroup`` into a source computed from others.

    It is given the value of each source, in their order, and returns the value
    of the new one, as the function that ``derive`` takes. Use it for the parts
    of one message, or for what several sources say together.

    >>> from aloy.polling import ManualClock, Poller, SourceGroup, derived, polled
    >>> class Robot(SourceGroup):
    ...     @polled(interval=1.0)
    ...     def state(self) -> dict[str, float]:
    ...         return {"charge": 0.5, "speed": 1.5}  # ask the robot, once for both
    ...     @derived(state)
    ...     def charge(self, state: dict[str, float]) -> float:
    ...         return state["charge"]
    ...     @derived(state)
    ...     def moves(self, state: dict[str, float]) -> bool:
    ...         return state["speed"] > 0
    >>> robot = Robot()
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(robot, clock=clock):
    ...     clock.advance(0)
    ...     robot.charge.latest().value, robot.moves.latest().value
    (0.5, True)

    The sources are named as they are in the class, above this. One of a class
    that this inherits from is ``Robot.state``, and one outside any group is
    itself, which its own poller runs. If a subclass declares another ``state``,
    this is computed from that.

    The method must be quick, and change nothing, since it runs for the first read
    after an input has changed, on the thread or task that reads. ``derive`` says
    more. To make one for an instance and to read it cost O(n) for the n sources
    that it is computed from. Parameters that do not match the sources raise
    ``TypeError``, and so does an ``async def``, as the class is made. On the
    class, ``Robot.charge.function`` is the method as it was written.
    """
    if not sources:
        raise TypeError(
            "derived needs the sources whose values to give the method, as in "
            "@derived(battery, pose)"
        )
    for source in sources:
        if not isinstance(source, Declared | Source):
            raise TypeError(
                f"derived takes sources, but was given {source!r}. Name what polled, "
                "derived or pushed has declared above it in the class, as in "
                "@derived(battery, pose)"
            )

    def declare(method: Any) -> Any:
        _check_method(method, "derived(battery, pose)")
        check_function(method, name_of(method), len(sources), after_self=True)
        return Computed(method, sources)

    return declare


def pushed(
    *, fresh_for: float | None = None, expires_after: float | None = None
) -> Any:
    """Declare a source of a ``SourceGroup`` whose values are all pushed.

    Use it for what arrives unasked, such as the messages of a sensor. The
    annotation says what type its values have.

    >>> from aloy.polling import Source, SourceGroup, pushed
    >>> class Greenhouse(SourceGroup):
    ...     warmth: Source[float] = pushed(fresh_for=5.0)
    ...     def on_message(self, payload: str) -> None:
    ...         self.warmth.push(float(payload))
    >>> north, south = Greenhouse(name="north"), Greenhouse(name="south")
    >>> north.on_message("21.5")
    >>> north.warmth.latest().value, south.warmth.latest().status
    (21.5, 'empty')

    The settings are those of a ``Source``, and one that it would refuse raises as
    the class is made. Without ``fresh_for``, a value never turns stale. Any thread
    or task can push and read. To make one is O(1) for each instance.
    """
    policy: dict[str, Any] = {"fresh_for": fresh_for, "expires_after": expires_after}
    Source(**policy)
    return Pushed(policy)


# The methods of a group that its poller calls as it starts and stops.
_CONNECTS = ("open", "close")


class Plan(NamedTuple):
    """What a class declares, in the order in which to make it."""

    declared: Mapping[str, Declared[Any]]
    # What a poller runs, and then what is computed, each after its inputs. Those
    # are given by name, but for a source that is of no group.
    rooted: Sequence[tuple[str, Polled[Any, Any] | Pushed[Any]]]
    computed: Sequence[tuple[str, Computed[Any, Any], Sequence[str | Source[Any]]]]


class Members:
    """What a group is to those that run it."""

    def __init__(
        self, name: str, run: Sequence[Source[Any]], connection: Connection | None
    ) -> None:
        self.name = name
        # The sources that a poller runs, which are those not computed.
        self.run = run
        # What opens and closes it, if its class has a method for either.
        self.connection = connection
        # What runs it for the time of its own `with` block.
        self.poller: Poller | None = None


class SourceGroup:
    """A base class whose methods declare the sources of one device or service.

    Use it for a kind of device that there are several of, or to keep what a
    service reads beside the client it reads it with. Each instance has sources
    of its own, and a ``Poller`` runs any number of instances.

    >>> from aloy.polling import ManualClock, Poller, SourceGroup, derived, polled
    >>> class Robot(SourceGroup):
    ...     def __init__(self, name: str, charge: float) -> None:
    ...         super().__init__(name=name)
    ...         self.charge = charge  # in place of a client, say
    ...     @polled(interval=10.0, timeout=2.0)
    ...     def battery(self) -> float:
    ...         return self.charge  # ask the robot
    ...     @polled(interval=0.5)
    ...     async def speed(self) -> float:
    ...         return 1.5
    ...     @derived(battery, speed)
    ...     def distance_left(self, battery: float, speed: float) -> float:
    ...         return battery * speed
    >>> fleet = {name: Robot(name, 40.0) for name in ("spot-1", "spot-2")}
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(*fleet.values(), clock=clock) as poller:
    ...     clock.advance(4.0)
    ...     reading = fleet["spot-2"].distance_left.latest()
    ...     reading.value, reading.age, list(poller.health().sources)
    (60.0, 4.0, ['spot-1.battery', 'spot-1.speed', 'spot-2.battery', 'spot-2.speed'])

    - ``polled(interval=...)`` declares a source that a method fetches,
      ``derived(...)`` one that a method computes from others, and ``pushed()``
      one whose values are pushed.
    - ``robot.battery`` is the source, and ``robot.battery.latest().value`` its
      value. It is a ``Source`` as any other for who reads it. To set it raises
      ``AttributeError``, since a value is given to it with ``push``.
    - ``SourceGroup(name=None, open_timeout=10.0, close_timeout=5.0)``: a class
      with an ``__init__`` of its own has to call ``super().__init__()``, which
      makes the sources. Each is called after the group and the method, as in
      ``spot-1.battery``. ``name`` is by default that of the class, and the group's
      ``name`` afterwards.
    - ``open(self)`` and ``close(self)``, if the class has them, begin and end its
      connection. A poller calls them as it starts and stops, or adds and removes
      the group. They and the fetches are ``def``, and run on threads, or ``async
      def``, and run on the event loop, where an async client has to be made.

    For one group alone, ``with robot:`` and ``async with robot:`` run it on a
    poller of its own. Use a ``Poller`` to wait until it is ready, for its health,
    or for a test's clock.

    >>> with Robot("spot-3", 20.0) as robot:
    ...     robot.battery.get(timeout=5.0).value
    20.0

    A poller runs all sources of a group, or none: ``Poller(robot.battery)``
    raises ``TypeError``. ``poller.add(robot)`` and ``poller.remove(robot)`` are
    for devices that come and go.

    A subclass can declare another source under the same name, and what is derived
    from it follows. So a device for a test has no upstream:

    >>> from aloy.polling import pushed
    >>> class FakeRobot(Robot):
    ...     battery = pushed()  # of the same type as the one it replaces
    >>> fake = FakeRobot("fake", 0.0)
    >>> fake.battery.push(10.0)
    >>> with Poller(fake, clock=clock):
    ...     clock.advance(0)
    ...     fake.distance_left.latest().value
    15.0

    Nothing of a group is fetched until its ``open`` has returned. The poller's block
    does not wait for that, so a device that is down holds up no other. While
    ``open`` raises, or takes longer than ``open_timeout``, each source of the group
    has a reading with that error. It is called again after 1 s, and the wait doubles
    with each call that fails, up to 30 s. A ``get`` or a ``refresh`` calls it at once.

    >>> class Lamp(SourceGroup):
    ...     def open(self) -> None:
    ...         print("connects")
    ...         self.levels = [0.5]
    ...     def close(self) -> None:
    ...         print("disconnects")
    ...     @polled(interval=10.0)
    ...     def level(self) -> float:
    ...         return self.levels[-1]
    >>> with Lamp() as lamp:
    ...     lamp.level.get(timeout=5.0).value
    connects
    0.5
    disconnects

    ``close`` is called once for each ``open`` that returned, when no fetch of the
    group is running any more, so a client is never closed while in use. Leaving the
    block waits for that, for ``close_timeout`` seconds at most. If a fetch takes
    longer, or an ``open`` on a thread, a warning is logged, and ``close`` is called
    once it has ended. ``poller.remove`` does not wait. A call that a fetch makes with
    ``asyncio.to_thread`` goes on when the fetch is cancelled, and ``close`` does not
    wait for it, so use a ``def`` for a client that may not be closed while in use.

    What ``close`` raises is logged. An ``open`` that raises has to undo what it did,
    and cannot read the group's own fetched sources. A fetch that fails does not open
    the group again.

    To make an instance costs what its sources do. Any thread or task can read
    them, and an instance's other attributes are the program's own to guard. A
    group belongs to its program, so it does not pickle or copy.
    """

    _aloy_plan: ClassVar[Plan] = Plan({}, (), ())
    # None until the sources are made.
    _aloy_members: Members | None = None
    name: str

    def __init__(
        self,
        *,
        name: str | None = None,
        open_timeout: float = 10.0,
        close_timeout: float = 5.0,
    ) -> None:
        if self._aloy_members is not None:
            raise RuntimeError(
                f"{type(self).__qualname__} called SourceGroup.__init__ twice, and its "
                "sources are made already. Call super().__init__() once"
            )
        open_timeout = positive_seconds("open_timeout", open_timeout)
        close_timeout = positive_seconds("close_timeout", close_timeout)
        name = type(self).__name__ if name is None else name
        plan = self._aloy_plan
        sources: dict[str, Source[Any]] = {
            attribute: each._make(self, f"{name}.{attribute}")
            for attribute, each in plan.rooted
        }
        run = tuple(sources.values())
        for attribute, step, inputs in plan.computed:
            sources[attribute] = Derived(
                functools.partial(step._function, self),
                [
                    each if isinstance(each, Source) else sources[each]
                    for each in inputs
                ],
                f"{name}.{attribute}",
            )
        connection = None
        opens, closes = (getattr(self, method, None) for method in _CONNECTS)
        if opens is not None or closes is not None:
            connection = Connection(
                name, run, opens, closes, open_timeout, close_timeout
            )
        for source in sources.values():
            source._group = name
        for source in run:
            source._connection = connection
        # Not by setattr, which refuses a source, and a frozen dataclass anything.
        self.__dict__.update(
            sources, name=name, _aloy_members=Members(name, run, connection)
        )

    def __init_subclass__(cls, **settings: Any) -> None:
        super().__init_subclass__(**settings)
        cls._aloy_plan = _plan_of(cls)

    def __enter__(self) -> Self:
        poller = self._aloy_begin()
        try:
            poller.__enter__()
        except BaseException:
            self._aloy_end()
            raise
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._aloy_end().__exit__(kind, error, trace)

    async def __aenter__(self) -> Self:
        poller = self._aloy_begin()
        try:
            await poller.__aenter__()
        except BaseException:
            self._aloy_end()
            raise
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self._aloy_end().__aexit__(kind, error, trace)

    def _aloy_begin(self) -> Poller:
        """Return the poller to run this alone, which one block has at a time."""
        # Here, since that module needs this one.
        from aloy.polling._poller import Poller

        members = members_of(self)
        if members.poller is not None:
            raise RuntimeError(
                f"{self!r} is run by its own with block already. Read its sources "
                "anywhere, and leave that block before another begins"
            )
        members.poller = Poller(self)
        return members.poller

    def _aloy_end(self) -> Poller:
        members = members_of(self)
        poller, members.poller = members.poller, None
        assert poller is not None
        return poller

    if not TYPE_CHECKING:
        # Kept from type checkers, which would let any attribute be set.
        def __setattr__(self, attribute: str, value: object) -> None:
            declared = self._aloy_plan.declared.get(attribute)
            if declared is None:
                if isinstance(value, Declared):
                    raise TypeError(
                        f"{attribute!r} of this {type(self).__qualname__} is set to "
                        f"what {value._how} declares, which belongs on the class. Move "
                        "it there from __init__, or leave slots=True out of a "
                        "dataclass, which takes it off"
                    )
                super().__setattr__(attribute, value)
            # A dataclass sets each of its fields to what the class has for it.
            elif value is not declared:
                way = (
                    "It is computed, so push to what it is computed from"
                    if isinstance(declared, Computed)
                    else f"Give it a value with {attribute}.push(...)"
                )
                raise AttributeError(
                    f"{attribute!r} is a source of this {type(self).__qualname__}, and "
                    f"cannot be set to {value!r}. {way}. For another source, declare "
                    "one under that name in a subclass"
                )

    def __repr__(self) -> str:
        members = self._aloy_members
        name = "with no sources yet" if members is None else repr(members.name)
        return f"<{type(self).__qualname__} {name}>"

    def __reduce__(self) -> str:
        raise TypeError(
            f"a {type(self).__qualname__} is a SourceGroup, which cannot be pickled or "
            "copied. Make one where it is needed"
        )


def members_of(group: SourceGroup) -> Members:
    """Return what there is of a group to run, once it is made."""
    if group._aloy_members is None:
        raise RuntimeError(
            f"this {type(group).__qualname__} has no sources yet. Its __init__ has to "
            "call super().__init__() first, which makes them"
        )
    return group._aloy_members


def _plan_of(cls: type[SourceGroup]) -> Plan:
    """Find what a class declares, and what it has from those it inherits from."""
    declared: dict[str, Declared[Any]] = {}
    for each in reversed(cls.__mro__):
        for attribute, value in vars(each).items():
            if isinstance(value, Declared):
                declared[attribute] = value
            elif isinstance(value, Source):
                raise TypeError(
                    f"{each.__qualname__}.{attribute} is a Source, which every "
                    "instance would share. Declare one for each with polled or "
                    "pushed, or keep a shared one outside the class"
                )
            else:
                declared.pop(attribute, None)
    for method in _CONNECTS:
        if method in declared:
            raise TypeError(
                f"{cls.__qualname__} declares a source called {method!r}, which is "
                "what a group calls the method that does so to its connection. Give "
                f"the source another name, such as 'is_{method}'"
            )
        _check_connects(cls, method)
    if "name" in declared:
        raise TypeError(
            f"{cls.__qualname__} declares a source called 'name', which is what the "
            "group itself is called. Give the source another, such as 'device_name'"
        )
    inputs = {
        attribute: [_input_of(cls, attribute, each, declared) for each in step._inputs]
        for attribute, step in declared.items()
        if isinstance(step, Computed)
    }
    graph = {
        attribute: [each for each in those if isinstance(each, str)]
        for attribute, those in inputs.items()
    }
    try:
        order = list(graphlib.TopologicalSorter(graph).static_order())
    except graphlib.CycleError as error:
        raise TypeError(
            f"{cls.__qualname__} derives a source from itself: "
            f"{' from '.join(error.args[1][::-1])}"
        ) from None
    rooted: list[tuple[str, Polled[Any, Any] | Pushed[Any]]] = []
    computed: list[tuple[str, Computed[Any, Any], Sequence[str | Source[Any]]]] = []
    for attribute, source in declared.items():
        if isinstance(source, Polled | Pushed):
            rooted.append((attribute, source))
    for attribute in order:
        step = declared[attribute]
        if isinstance(step, Computed):
            computed.append((attribute, step, inputs[attribute]))
    return Plan(declared, rooted, computed)


def _input_of(
    cls: type[SourceGroup],
    attribute: str,
    given: Input[Any],
    declared: Mapping[str, Declared[Any]],
) -> str | Source[Any]:
    """Return the name of what a source is derived from, or a loose source."""
    if isinstance(given, Source):
        return given
    name = given._name
    if not any(vars(each).get(name) is given for each in cls.__mro__):
        raise TypeError(
            f"{cls.__qualname__}.{attribute} is derived from {given!r}, which is no "
            f"source of {cls.__qualname__}. Name one of its own, or of a class that it "
            "inherits from. To join two groups, use derive with their sources"
        )
    if name not in declared:
        raise TypeError(
            f"{cls.__qualname__}.{attribute} is derived from {name!r}, which "
            f"{cls.__qualname__} replaces with what is no source. Declare one, or "
            f"replace {attribute!r} too"
        )
    return name


def _wear(declared: Any, method: Callable[..., Any]) -> None:
    """Give a declaration the name and the docstring of its method."""
    functools.update_wrapper(declared, method)


def _fetch_nothing() -> None:
    """Stand for a method whose settings are checked before it is known."""


def _check_method(method: Any, how: str) -> None:
    if not callable(method) or isinstance(method, staticmethod | classmethod):
        raise TypeError(
            f"@{how} goes right above a method that takes self, but was given "
            f"{method!r}"
        )


def _check_connects(cls: type[SourceGroup], name: str) -> None:
    """Refuse an ``open`` or a ``close`` that a poller could not call."""
    method = getattr(cls, name, None)
    if method is None:
        return
    signature = signature_of(method) if callable(method) else None
    if not callable(method):
        raise TypeError(
            f"{cls.__qualname__}.{name} is {method!r}, and a poller calls it. Write it "
            f"as def {name}(self), or give the attribute another name"
        )
    if signature is None:
        return
    try:
        signature.bind(None)
    except TypeError:
        raise TypeError(
            f"{cls.__qualname__}.{name}{signature} is called by a poller, which gives "
            f"it nothing but self. Write it as def {name}(self), with the rest kept on "
            "the instance, or give the method another name"
        ) from None


def _check_takes_self_alone(method: Callable[..., Any]) -> None:
    """Refuse a method that a poll could not call."""
    signature = signature_of(method)
    if signature is None:
        return
    parameters = signature.parameters.values()
    any_number = {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
    named = [each.name for each in parameters if each.kind not in any_number]
    if len(named) > 1:
        raise TypeError(
            f"the polled method {name_of(method)!r} takes {', '.join(named[1:])} as "
            "well as self, and a poll has nothing to give for that. Keep it on the "
            "instance, where the method finds it on self"
        )
    if not parameters:
        raise TypeError(
            f"the polled method {name_of(method)!r} takes no self, and is called with "
            f"its instance. Write it as def {name_of(method)}(self)"
        )
