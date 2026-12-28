"""Temporary: aloy, janus, culsans and aiologic take turns, 40 rounds each."""

import asyncio
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "packages/concurrency/benches"))
import test_channel_async as bench

ROUNDS = 40
rivals = list(bench.BETWEEN)
print("LOAD", sys.version.split()[0], getattr(os, "getloadavg", lambda: "?")())
for name, race in (("in", bench.inward), ("out", bench.outward)):
    for limit, count in ((None, 20_000), (100, 10_000)):
        here = [r for r in rivals if limit is None or r != "aiologic"]
        times = {rival: [] for rival in here}
        for turn in range(ROUNDS + 1):
            shift = turn % len(here)
            for rival in here[shift:] + here[:shift]:
                calls = bench.WITHIN[rival](limit)
                start = time.perf_counter()
                asyncio.run(race(calls, count))
                if turn:  # the first is a warm-up
                    times[rival].append((time.perf_counter() - start) * 1e6 / count)
        ours = statistics.quantiles(times["aloy"], n=4)
        for rival, each in times.items():
            low, mid, high = statistics.quantiles(each, n=4)
            print(
                f"TURNS {name} {limit} {rival:9} us {min(each):.2f} "
                f"[{low:.2f} {mid:.2f} {high:.2f}] {max(each):.2f}  "
                f"median {mid / ours[1]:.2f}x  lower quartile {low / ours[0]:.2f}x"
            )
print("LOAD", getattr(os, "getloadavg", lambda: "?")())
