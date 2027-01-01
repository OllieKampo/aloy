"""Temporary: four threads that only make short changes at a key each."""
import statistics, sys, threading, time
from aloy.concurrency import ConcurrentMap
def add(n): return n + 1
def aloy(m, lock, k, n):
    for _ in range(n): m.update_value(k, add, default=0)
def once(m, lock, k, n):
    for _ in range(n):
        with lock: m[k] = add(m.get(k, 0))
def twice(m, lock, k, n):
    for _ in range(n):
        with lock: v = m.get(k, 0)
        v = add(v)
        with lock: m[k] = v
def race(loop, n, keys):
    m = ConcurrentMap() if loop is aloy else {}; lock = threading.Lock()
    ts = [threading.Thread(target=loop, args=(m, lock, k, n)) for k in keys]
    t = time.perf_counter(); [x.start() for x in ts]; [x.join() for x in ts]
    return (time.perf_counter() - t) / n / len(keys) * 1e6
end = time.perf_counter() + float(sys.argv[1]); got = {}
while time.perf_counter() < end:
    for loop in (aloy, once, twice):
        got.setdefault(loop.__name__, []).append(race(loop, 30000, "abcd"))
        got.setdefault(loop.__name__ + ", 1 thread", []).append(race(loop, 5000, "a"))
for name, times in sorted(got.items()):
    times.sort(); middle = statistics.median(times)
    print(f"CONVOY {sys.version.split()[0]} {name:16} median {middle:6.2f} us, worst {times[-1]:6.2f}, mean {statistics.mean(times):6.2f}, {sum(t > 5 * times[0] for t in times)} of {len(times)} five times the best", flush=True)


def slow(n):
    time.sleep(0.001)
    return n + 1


def spin(n):
    end = time.perf_counter() + 0.001
    while time.perf_counter() < end:
        pass
    return n + 1


for name, fn, size in (("sleeps 1 ms", slow, 4), ("works 1 ms", spin, 4), ("n + 1", add, 4), ("n + 1", add, 16), ("n + 1", add, 32)):
    for kind in ("aloy", "lock"):
        m = ConcurrentMap(k=0); d = {"k": 0}; lock = threading.Lock(); calls = [0] * size; end = time.perf_counter() + 1.5
        def loop(i):
            while time.perf_counter() < end:
                if kind == "aloy": m.update_value("k", fn)
                else:
                    with lock: d["k"] = fn(d["k"])
                calls[i] += 1
        ts = [threading.Thread(target=loop, args=(i,)) for i in range(size)]; [t.start() for t in ts]; [t.join() for t in ts]
        print(f"FAIR {sys.version.split()[0]} {name:12} {size:2} {kind} {sorted(calls)[:2] + sorted(calls)[-2:]} {1.5e6 / sum(calls):.2f} us", flush=True)
