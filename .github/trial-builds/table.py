import collections
import statistics
import sys

found = collections.defaultdict(list)
for line in sys.stdin:
    name, race, values = line.rstrip().split("|")
    found[race, name] += map(float, values.split())
for (race, name), each in sorted(found.items()):
    low, mid, high = statistics.quantiles(each, n=4)
    print(
        f"BUILDS {race:9} {name:12} {min(each):6.2f} [{low:6.2f} {mid:6.2f} "
        f"{high:6.2f}] mean {statistics.mean(each):6.2f} n={len(each)}"
    )
