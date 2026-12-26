import os, sys, statistics as st, time
sys.path.insert(0, sys.argv[2] if len(sys.argv) > 2 else "packages/concurrency/benches")
import test_channel as b
name = sys.argv[1]
make = lambda limit: (lambda: b.RIVALS[name if name == "queue.Queue" else "aloy"](limit))
kept = list(range(20000)); out = []
for label, limit, pairs, count in [("100", 100, 1, 20000), ("kept", 100, 1, 20000), ("100x4", 100, 4, 20000), ("none", None, 1, 50000), ("one", 1, 1, 4000), ("answers", None, 0, 4000)]:
    ts = []
    for r in range(13):
        t = time.perf_counter()
        if pairs: b.stream(make(limit), kept if label == "kept" else range(count // pairs), pairs)
        else: b.answers(make(limit), count)
        ts.append((time.perf_counter() - t) / count * 1e6)
    out.append(f"{label} {st.median(ts[1:]):.2f}")
print("TRIAL", os.environ.get("LABEL", name), "  ".join(out), flush=True)
