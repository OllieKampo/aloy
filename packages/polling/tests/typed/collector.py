"""What a type checker makes of a collector. Nothing runs this file."""

from typing import assert_type

from aloy.polling import Collector, Reading, Source, derive


def uses(battery: Source[float]) -> None:
    with Collector(battery, max_len=1000, max_age=600) as history:
        assert_type(history, Collector[float])
        assert_type(history.readings(), list[Reading[float]])
        assert_type([reading.value for reading in history.drain()], list[float])
    assert_type(Collector(derive(round, battery), max_len=5), Collector[int])
    Collector(battery, max_age=600.0, changed=True).close()
