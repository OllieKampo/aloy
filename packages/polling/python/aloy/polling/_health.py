"""How sources are doing: the records that ``health()`` hands out."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, final

from aloy.polling._reading import comparable

if TYPE_CHECKING:
    # Not at run time, when mypy's stubtest takes it for something else.
    _State = Literal["starting", "ok", "failing", "idle", "stopped"]


class Vitals(NamedTuple):
    """What a source notes as its state or a failure changes it.

    It is replaced whole, as ``Held`` is.
    """

    since: datetime
    state: _State = "stopped"
    failures: int = 0
    last_error: BaseException | None = None
    # When the last poll was due before its fetch ran out of time, if that has
    # yet to end. Each interval from then on is a poll missed, and a failure.
    stuck: int | None = None


@final
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SourceHealth:
    """How a source is doing: its state, and its latest failure.

    ``source.health()`` returns one, and ``poller.health()`` one for each
    source. It is fixed when it is handed out, so ask again to learn how
    things stand now.

    >>> from aloy.polling import ManualClock, Poller, Source
    >>> def read_battery() -> float:
    ...     raise ConnectionError("no route to the robot")
    >>> battery = Source(read_battery, interval=10.0)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(battery, clock=clock):
    ...     clock.advance(25.0)
    ...     health = battery.health()
    >>> health.state, health.consecutive_failures, health.last_error
    ('failing', 3, ConnectionError('no route to the robot'))
    >>> battery.health().state
    'stopped'

    - ``state``: one of these.

      - ``"starting"``: its first fetch has not finished or, if it has none,
        nothing has been pushed to it.
      - ``"ok"``: its latest fetch succeeded, or it was pushed to since.
      - ``"failing"``: its latest fetch failed. It is polled as before.
      - ``"idle"``: it is asleep, since nothing has read it for as long as its
        ``idle_timeout``. It falls asleep at a poll, so one whose fetch is stuck
        is failing until that ends.
      - ``"stopped"``: no poller is running it.

    - ``since``: when it entered that state, as a UTC ``datetime``.
    - ``consecutive_failures``: how many fetches have failed since one last
      succeeded, or since a push. A blocking fetch that ran out of time and
      still runs holds up the polls after it, and each of those counts too.
    - ``last_error``: the exception from the latest fetch that failed, kept
      once the source has recovered, or ``None`` if none has failed.
    - ``last_duration``: how long the latest fetch took, in seconds, or
      ``None`` if none has finished. One that ran out of time took that long.

    The state says nothing of the value, which can be good while the source
    is failing and expired while it is ``"ok"``: read that with ``latest()``.

    A poller makes these, and a test makes its own, from ``state`` and
    ``since`` at least. One pickles, copies and hashes if its error does. Two
    are equal if their members are, where errors are compared by type and
    arguments. It can be shared between threads. Every member costs O(1).
    """

    state: Literal["starting", "ok", "failing", "idle", "stopped"]
    since: datetime
    consecutive_failures: int = 0
    last_error: BaseException | None = None
    last_duration: float | None = None

    def _members(self) -> object:
        failures = self.consecutive_failures, self.last_error
        return comparable((self.state, self.since, failures, self.last_duration))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SourceHealth):
            return NotImplemented
        return self._members() == other._members()

    def __hash__(self) -> int:
        # An error's arguments may not hash, and equal records still agree.
        return hash((self.state, self.since, type(self.last_error)))


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class Health:
    """How a poller's sources are doing, for a service's probes and dashboards.

    ``poller.health()`` returns one. It is fixed when it is handed out.

    >>> from aloy.polling import ManualClock, Poller, Source
    >>> def read_pose() -> str:
    ...     raise ConnectionError("no route to the robot")
    >>> battery = Source(lambda: 81.5, name="battery", interval=10.0)
    >>> pose = Source(read_pose, name="pose", interval=1.0)
    >>> clock = ManualClock()  # leave this out to poll in real time
    >>> with Poller(battery, pose, clock=clock) as poller:
    ...     clock.advance(0.0)
    ...     health = poller.health()
    >>> health.ready, health.ok
    (False, False)
    >>> {name: each.state for name, each in health.sources.items()}
    {'battery': 'ok', 'pose': 'failing'}
    >>> health.as_dict()["sources"]["pose"]["last_error"]
    {'type': 'ConnectionError', 'message': 'no route to the robot'}

    - ``ready``: whether every source has a value to serve, fresh or stale, as
      ``wait_until_ready`` asks. It is for a readiness probe: it stays true
      while an upstream is down, for as long as there is a value.
    - ``ok``: whether no source is failing. It is for a dashboard or an alert:
      it turns false at the first fetch that fails. O(n) for n sources.
    - ``sources``: a ``SourceHealth`` for each source, by name, in the order in
      which the poller took them. A second source of one name is
      ``"name (2)"``. It is a dict, so copy it before changing it.
    - ``as_dict()``: all of it as plain values that ``json.dumps`` takes: each
      ``since`` as an ISO 8601 string, and each error as its ``type`` and
      ``message``. O(n).

    A poller makes these, and a test makes its own from ``ready`` and
    ``sources``. One pickles and copies if its errors do, and two are equal if
    their members are. It does not hash, since ``sources`` is a dict. It can be
    shared between threads.
    """

    ready: bool
    sources: Mapping[str, SourceHealth]

    @property
    def ok(self) -> bool:
        """Whether no source is failing."""
        return all(each.state != "failing" for each in self.sources.values())

    def as_dict(self) -> dict[str, Any]:
        """Return the same as plain values, for JSON."""
        return {
            "ready": self.ready,
            "ok": self.ok,
            "sources": {name: _plain(each) for name, each in self.sources.items()},
        }


def _plain(health: SourceHealth) -> dict[str, Any]:
    error = health.last_error
    return {
        "state": health.state,
        "since": health.since.isoformat(),
        "consecutive_failures": health.consecutive_failures,
        "last_error": None
        if error is None
        else {"type": type(error).__name__, "message": str(error)},
        "last_duration": health.last_duration,
    }
