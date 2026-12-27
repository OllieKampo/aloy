"""How late a tick reaches its receiver, beside loops that sleep until it is due.

    uv run python packages/concurrency/benches/tick_lateness.py [seconds]

Leave the machine idle meanwhile, and give one that has just started some
minutes to settle. Each time is from the moment a tick was due
to the first line that runs once it has been received. The busy loop never
sleeps, so what it is late by is the machine's own doing.
"""

import platform
import statistics
import sys
import threading
import time
from collections.abc import Callable, Iterator

from aloy.concurrency import tick

INTERVAL = 0.02


def aloy(count: int) -> Iterator[float]:
    began = time.perf_counter()
    heartbeat = tick(INTERVAL)
    first = heartbeat.receive()
    now = time.perf_counter()
    # If this thread was held up, the first to arrive is not the first that was
    # due.
    start = began + INTERVAL * max(1, (now - began) // INTERVAL)
    yield now - start
    for _ in range(count - 1):
        due = heartbeat.receive()
        now = time.perf_counter()
        yield now - (start + due - first)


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
            f"{name:>10}: median {statistics.median(times):6.2f} ms, "
            f"99th percentile {cuts[98]:6.2f}, latest {times[-1]:6.2f}"
        )


if __name__ == "__main__":
    main()
