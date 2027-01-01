"""What a type checker makes of health. mypy checks this file; nothing runs it."""

from datetime import UTC, datetime
from typing import Any, Literal, assert_type

from aloy.polling import FetchEvent, Health, Poller, Source, SourceHealth


def uses(source: Source[float], poller: Poller) -> None:
    health = source.health()
    assert_type(health, SourceHealth)
    assert_type(health.state, Literal["starting", "ok", "failing", "idle", "stopped"])
    assert_type(health.since, datetime)
    assert_type(health.consecutive_failures, int)
    assert_type(health.last_error, BaseException | None)
    assert_type(health.last_duration, float | None)

    overall = poller.health()
    assert_type(overall, Health)
    assert_type(overall.ready, bool)
    assert_type(overall.ok, bool)
    assert_type(overall.sources["battery"], SourceHealth)
    assert_type(overall.as_dict(), dict[str, Any])


def makes() -> None:
    """Make some as a test does. None can be changed."""
    made = SourceHealth(state="ok", since=datetime.now(UTC))
    made.state = "failing"  # type: ignore[misc]
    SourceHealth(state="fine", since=datetime.now(UTC))  # type: ignore[arg-type]
    overall = Health(ready=True, sources={"battery": made})
    overall.sources["pose"] = made  # type: ignore[index]


def record(event: FetchEvent) -> None:
    assert_type(event.source, Source[Any])
    assert_type(event.started, datetime)
    assert_type(event.duration, float)
    assert_type(event.error, BaseException | None)


def hooks(source: Source[float]) -> None:
    events: list[FetchEvent] = []
    Poller(source, on_fetch=record)
    Poller(source, on_fetch=events.append)
    Poller(source, on_fetch=record_name)  # type: ignore[arg-type]


def record_name(name: str) -> None: ...
