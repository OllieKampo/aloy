"""What a source that starts to fail, or recovers, writes in the log."""

import itertools
import logging
import threading
from collections.abc import Iterator

import pytest

from aloy.polling import ManualClock, Poller, Source

from .worlds import HOUR, LIMIT, World, four_ways, wait_until

FAILS = "source 'battery' has started to fail: ConnectionError('no route')"


@pytest.fixture(autouse=True)
def every_level(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    with caplog.at_level(logging.DEBUG, logger="aloy.polling"):
        yield


def lines(log: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    """Take what has been logged since the last call."""
    taken = [(each.levelname, each.getMessage()) for each in log.records]
    assert all(each.name == "aloy.polling" for each in log.records)
    assert all(each.exc_info is None for each in log.records)
    log.clear()
    return taken


@four_ways
async def test_a_source_that_fails_a_hundred_times_logs_once(world: World) -> None:
    upstream = world.upstream()
    source = Source(upstream, name="battery", interval=1.0)
    async with world.polling(source):
        await world.advance(10.0)
        assert lines(world.log) == []
        upstream.fails = ConnectionError("no route")
        await world.advance(100.0)
        assert source.health().consecutive_failures == 100
        assert lines(world.log) == [("WARNING", FAILS)]
        upstream.fails = None
        await world.advance(10.0)
        recovers = "source 'battery' has recovered. Its failures in a row were 100"
        assert lines(world.log) == [("INFO", recovers)]
        # The next outage is another.
        upstream.fails = ConnectionError("no route")
        await world.advance(2.0)
        assert lines(world.log) == [("WARNING", FAILS)]
        source.push(1)
        recovers = "source 'battery' has recovered. Its failures in a row were 2"
        assert lines(world.log) == [("INFO", recovers)]


@four_ways
async def test_a_timeout_is_logged_as_it_happens(world: World) -> None:
    upstream = world.upstream(takes=25.0)
    source = Source(upstream, name="battery", interval=10.0, timeout=4.0)
    async with world.polling(source):
        await world.advance(3.0)
        assert lines(world.log) == []
        await world.advance(1.0)
        [(level, line)] = lines(world.log)
        assert level == "WARNING"
        assert line.startswith("source 'battery' has started to fail: TimeoutError(")
        await world.advance(20.0)
        assert lines(world.log) == []


def test_a_timeout_is_logged_before_a_fetch_that_clears_up_slowly_ends(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = ManualClock()

    async def fetch() -> None:
        try:
            await clock.sleep_async(HOUR)
        finally:
            await clock.sleep_async(5.0)  # say goodbye to the server

    source = Source(fetch, name="battery", interval=10.0, timeout=4.0)
    with Poller(source, clock=clock):
        clock.advance(4.0)
        assert [level for level, _ in lines(caplog)] == ["WARNING"]
        clock.advance(5.5)
        assert source.health().consecutive_failures == 1


@four_ways
async def test_an_outage_that_outlasts_a_poller_is_logged_once(world: World) -> None:
    upstream = world.upstream()
    upstream.fails = ConnectionError("no route")
    source = Source(upstream, name="battery", interval=10.0, idle_timeout=15.0)
    async with world.polling(source):
        await world.advance(30.0)
        assert source.health().state == "idle"
        source.latest()
        await world.advance(1.0)
    async with world.polling(source):
        await world.advance(1.0)
        assert lines(world.log) == [("WARNING", FAILS)]
        upstream.fails = None
        await world.advance(10.0)
    recovers = "source 'battery' has recovered. Its failures in a row were 4"
    assert lines(world.log) == [("INFO", recovers)]


@four_ways
async def test_a_failure_that_a_push_outdates_is_not_logged(world: World) -> None:
    upstream = world.upstream(takes=2.0)
    upstream.fails = ConnectionError("no route")
    source = Source(upstream, interval=10.0)
    async with world.polling(source):
        await world.advance(1.0)
        source.push(1)
        await world.advance(5.0)
        assert isinstance(source.health().last_error, ConnectionError)
    assert lines(world.log) == []


@four_ways
async def test_a_fetch_that_waits_as_the_poller_stops_has_not_failed(
    world: World,
) -> None:
    """What it waits for is ended with the poller, and is of the other kind."""

    async def slowly() -> str:
        await world.clock.sleep_async(5.0)
        return "token"

    def slowly_here() -> str:
        world.clock.sleep(5.0)
        return "token"

    async def stop_while_it_waits_for(token: Source[str]) -> None:
        begun = threading.Event()

        async def ask() -> str:
            begun.set()
            return (await token.wait_for_async(bool, timeout=None)).value

        def ask_here() -> str:
            begun.set()
            return token.wait_for(bool, timeout=None).value

        report = Source(ask if world.is_async else ask_here, interval=10.0)
        async with world.polling(token, report):
            await world.advance(0)
            await world.until(lambda: begun.is_set() and len(token._ears) == 1)
        await world.until(lambda: report._running is None)
        assert report.latest().error is None
        assert report.health().consecutive_failures == 0

    await stop_while_it_waits_for(
        Source(slowly_here if world.is_async else slowly, interval=10.0)
    )
    await stop_while_it_waits_for(Source())
    assert lines(world.log) == []


def test_a_handler_can_use_the_source_that_it_is_told_of() -> None:
    clock = ManualClock()

    def fetch() -> None:
        clock.sleep(takes)
        raise ConnectionError("no route")

    takes = 0.0
    source = Source(fetch, name="battery", interval=10.0, timeout=5.0)
    states: list[str] = []

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            # Any lock of the poller's or of the source's would be held for good.
            poller.add(Source[int](name=f"door {len(states)}"))
            source.push(None)
            states.append(source.health().state)

    handler = Handler()
    logging.getLogger("aloy.polling").addHandler(handler)
    try:
        with Poller(source, clock=clock) as poller:
            clock.advance(0.0)
            # It failed, and the handler's own push has it recover.
            assert states == ["ok", "ok"]
            takes = 6.0
            clock.advance(15.0)
            assert states == ["ok"] * 4
            assert len(poller.health().sources) == 5
    finally:
        logging.getLogger("aloy.polling").removeHandler(handler)


def test_a_recovery_is_never_logged_before_the_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    failing, pushed = threading.Event(), threading.Event()

    def fetch() -> None:
        raise ConnectionError("no route")

    def wait(record: logging.LogRecord) -> bool:
        # The fetch's thread stops short of logging, for as long as the push
        # takes on another thread.
        if record.levelno == logging.WARNING:
            failing.set()
            assert pushed.wait(LIMIT)
        return True

    source = Source(fetch, name="battery", interval=HOUR)
    logger = logging.getLogger("aloy.polling")
    logger.addFilter(wait)
    try:
        with Poller(source):
            assert failing.wait(LIMIT)
            source.push(1)
            pushed.set()
            wait_until(lambda: len(caplog.records) == 2)
    finally:
        logger.removeFilter(wait)
    assert [level for level, _ in lines(caplog)] == ["WARNING", "INFO"]


def test_a_filter_that_raises_stops_no_poll() -> None:
    clock = ManualClock()
    # Every other fetch runs out of time.
    takes = itertools.cycle([2.0, 0.0])
    source = Source(lambda: clock.sleep(next(takes)), interval=10.0, timeout=1.0)

    def refuse(record: logging.LogRecord) -> bool:
        raise ValueError("a broken filter")

    logger = logging.getLogger("aloy.polling")
    logger.addFilter(refuse)
    try:
        with Poller(source, clock=clock):
            for state in ["failing", "ok"] * 5:
                clock.advance(1.0)
                assert source.health().state == state
                clock.advance(9.0)
    finally:
        logger.removeFilter(refuse)


def test_a_poller_that_works_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    sources = [Source(lambda: 1, interval=HOUR) for _ in range(3)]
    with Poller(*sources, on_fetch=lambda event: None) as poller:
        assert poller.wait_until_ready(LIMIT)
        sources[0].refresh(timeout=LIMIT)
        poller.remove(sources[1])
    assert lines(caplog) == []
