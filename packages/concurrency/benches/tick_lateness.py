"""How late a tick reaches its receiver, beside loops that sleep until it is due.

    uv run python packages/concurrency/benches/tick_lateness.py [seconds]

Leave the machine idle meanwhile, and give one that has just started some
minutes to settle. Each time is from the moment a tick was due
to the first line that runs once it has been received. The busy loop never
sleeps, so what it is late by is the machine's own doing.
"""

import asyncio
import platform
import statistics
import sys
import threading
import time
from collections.abc import Callable, Iterator

from aloy.concurrency import tick

INTERVAL = 0.02


def lateness(began: float, ticks: list[tuple[float, float]]) -> Iterator[float]:
    """How late each tick came, given when each was due by its own clock and came."""
    first, came = ticks[0]
    # If this thread was held up, the first to arrive is not the first that was
    # due.
    start = began + INTERVAL * max(1, (came - began) // INTERVAL)
    for due, came in ticks:
        yield came - (start + due - first)


def aloy(count: int) -> Iterator[float]:
    began = time.perf_counter()
    heartbeat = tick(INTERVAL)
    ticks = [(heartbeat.receive(), time.perf_counter()) for _ in range(count)]
    return lateness(began, ticks)


def aloy_on_a_task(count: int) -> Iterator[float]:
    async def main() -> Iterator[float]:
        began = time.perf_counter()
        heartbeat = tick(INTERVAL)
        ticks = [
            (await heartbeat.receive_async(), time.perf_counter()) for _ in range(count)
        ]
        return lateness(began, ticks)

    return asyncio.run(main())


def asyncio_sleep(count: int) -> Iterator[float]:
    async def main() -> list[float]:
        late = []
        due = time.perf_counter()
        for _ in range(count):
            due += INTERVAL
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            late.append(time.perf_counter() - due)
        return late

    return iter(asyncio.run(main()))


def sleeping(sleep: Callable[[float], object]) -> Callable[[int], Iterator[float]]:
    def late(count: int) -> Iterator[float]:
        due = time.perf_counter()
        for _ in range(count):
            due += INTERVAL
            sleep(max(0.0, due - time.perf_counter()))
            yield time.perf_counter() - due

    return late


def spin(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


RIVALS: dict[str, Callable[[int], Iterator[float]]] = {
    "tick": aloy,
    "tick on a task": aloy_on_a_task,
    "asyncio.sleep": asyncio_sleep,
    "time.sleep": sleeping(time.sleep),
    "Event.wait": sleeping(threading.Event().wait),
    "busy loop": sleeping(spin),
}


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    threads = "" if getattr(sys, "_is_gil_enabled", lambda: True)() else "t"
    print(
        f"{platform.system()} {platform.machine()}, {sys.version.split()[0]}{threads}"
    )
    for name, late in RIVALS.items():
        times = sorted(1e3 * time for time in late(round(seconds / INTERVAL)))
        cuts = statistics.quantiles(times, n=100)
        print(
            f"{name:>14}: median {statistics.median(times):6.2f} ms, "
            f"99th percentile {cuts[98]:6.2f}, latest {times[-1]:6.2f}"
        )


if __name__ == "__main__":
    main()
