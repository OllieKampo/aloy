"""How long a tick that is due takes, and how often another thread runs beside a loop in C over them."""

import itertools, sys, threading, time
from aloy.concurrency import tick


def beside(interval, n=1_000_000):
    turns = 0
    done = False

    def other():
        nonlocal turns
        while not done:
            turns += 1
            time.sleep(0.001)

    t = threading.Thread(target=other)
    ticks = tick(interval)
    t.start()
    time.sleep(0.02)
    had = turns
    s = time.perf_counter()
    for _ in itertools.islice(ticks, 0):
        pass
    sum(1 for _ in ())
    from collections import deque

    deque(itertools.islice(ticks, n), maxlen=0)
    took = time.perf_counter() - s
    got = turns - had
    done = True
    t.join()
    return f"{took / n * 1e6:.2f} us a value, another thread ran {got} times in {took * 1e3:.0f} ms"


print(
    "TICKCOST",
    sys.version.split()[0],
    "1 us:",
    beside(1e-6),
    "| 10 us:",
    beside(1e-5, 100_000),
    flush=True,
)
