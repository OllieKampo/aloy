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
