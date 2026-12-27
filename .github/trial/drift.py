"""How fast two of Python's clocks part."""
import sys, time
print(sys.version.split()[0], time.get_clock_info("monotonic").implementation, time.get_clock_info("perf_counter").implementation)
def gap():
    m = time.monotonic()
    while (n := time.monotonic()) == m: pass  # at the edge of a step
    return n - time.perf_counter()
first, began = gap(), time.perf_counter()
time.sleep(60)
last = gap()
print(f"parted by {1e3 * (last - first):.3f} ms in {time.perf_counter() - began:.0f} s")
