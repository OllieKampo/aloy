import sys, threading, time, statistics
from aloy.concurrency import AtomicInt
class S: pass
def go(fs):
    g = threading.Barrier(len(fs) + 1)
    def b(f): g.wait(); f()
    ts = [threading.Thread(target=b, args=(f,)) for f in fs]; [t.start() for t in ts]; g.wait(); t = time.perf_counter(); [x.join() for x in ts]
    return time.perf_counter() - t
K = 400000
for n in (1, 2, 4, 8, 16):
    row = []
    for kind in ("attr", "bound", "lock"):
        rs = []
        for _ in range(5):
            s = S(); s.c = AtomicInt(); s.l = threading.Lock(); s.v = 0; k = K // n
            def attr():
                for _ in range(k): s.c.add(1)
            def bound():
                add = s.c.add
                for _ in range(k): add(1)
            def lock():
                for _ in range(k):
                    with s.l: s.v += 1
            rs.append(go([locals()[kind]] * n) / k / n * 1e9)
        row.append(f"{kind} {statistics.median(rs):4.0f}")
    print(sys.version.split()[0], n, " ".join(row), flush=True)
