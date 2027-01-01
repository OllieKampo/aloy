"""What a type checker makes of a snapshot. Nothing runs this file."""

from typing import Any, assert_type

from aloy.polling import Reading, Snapshot, Source, derive, snapshot, snapshot_async


async def uses(battery: Source[float], pose: Source[tuple[int, int]]) -> None:
    snap = snapshot(battery, pose)
    assert_type(snap, Snapshot)
    assert_type(snap[battery], Reading[float])
    assert_type(snap[pose], Reading[tuple[int, int]])
    assert_type(snap[pose].value, tuple[int, int])
    assert_type(snap[derive(round, battery)], Reading[int])
    assert_type(snap.oldest_age, float)
    assert_type(snap.skew, float)
    assert_type(list(snap.values()), list[Reading[Any]])
    for source, reading in snap.items():
        assert_type(source, Source[Any])
        assert_type(reading, Reading[Any])
    assert_type(snapshot(battery, max_age=1.0, timeout=0.5), Snapshot)
    assert_type(await snapshot_async(battery, pose, max_age=1), Snapshot)
    Snapshot({battery: battery.latest(), pose: pose.latest()})
