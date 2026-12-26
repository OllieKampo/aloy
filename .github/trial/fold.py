# Folds `perf script` output: which role was where, and what called each yield.
import collections, re, sys
total = collections.Counter(); where = collections.defaultdict(collections.Counter)
for block in sys.stdin.read().split("\n\n"):
    lines = block.strip().splitlines()
    if len(lines) < 2: continue
    role = "sender" if "(sen" in lines[0] else "receiver" if "(rec" in lines[0] else "other"
    frames = [re.sub(r"\+0x\w+|^\s*\w+\s+", "", l).strip() for l in lines[1:]]
    frames = [re.sub(r"\s*\(.*?([^/()]+)\)$", r" [\1]", f) for f in frames]
    names = [f for f in frames if "[kernel" not in f and "[unknown] [[" not in f]
    yielding = next((i for i, f in enumerate(names) if "sched_yield" in f), None)
    total[role] += 1
    where[role]["YIELD < " + " < ".join(n[:60] for n in names[yielding + 1:yielding + 5]) if yielding is not None else (names[0][:70] if names else "kernel")] += 1
for role in ("sender", "receiver"):
    print("ROLE", role, total[role])
    for k, n in where[role].most_common(14): print(f"FOLD {100 * n / total[role]:5.1f}%  {k}")
