"""Which way of sleeping ends on time on this Mac? Each takes 50 turns of 20 ms, in rotation."""
import ctypes, os, select, statistics, sys, threading, time
C = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True); now = time.perf_counter; INTERVAL = 0.02
C.mach_absolute_time.restype = ctypes.c_uint64; C.mach_wait_until.argtypes = [ctypes.c_uint64]
base = (ctypes.c_uint32 * 2)(); C.mach_timebase_info(base); ticks = lambda s: int(s * 1e9 * base[1] / base[0])
def timer(queue, left, flags):
    queue.control([select.kevent(1, select.KQ_FILTER_TIMER, select.KQ_EV_ADD | select.KQ_EV_ONESHOT, flags | 4, max(1000, int(left * 1e9)))], 1, None)
def kq(flags=0x20, early=0.0, rest=None):
    def make():
        queue = select.kqueue()
        def until(due):
            if (left := due - early - now()) > 0: timer(queue, left, flags)
            while early and (left := due - now()) > 0: rest(queue, left)
        return until
    return make
def nap(queue, left): timer(queue, min(left, 0.0005), 0x20)
def give(queue, left): time.sleep(0)
def mach():
    return lambda due: C.mach_wait_until(C.mach_absolute_time() + ticks(max(0.0, due - now())))
def qos(make):
    def made(): C.pthread_set_qos_class_self_np(0x21, 0); return make()
    return made
def realtime(make):
    def made():
        policy = (ctypes.c_uint32 * 4)(ticks(0.02), ticks(0.001), ticks(0.003), 1)
        code = C.thread_policy_set(C.mach_thread_self(), 2, policy, 4)
        if code: print("realtime refused", code)
        return make()
    return made
def spin():
    def until(due):
        while now() < due: pass
    return until
def last(queue, left): timer(queue, left, 0x20)
def naps(length): return lambda queue, left: timer(queue, min(left, length), 0x20)
WAYS = {"timer": kq(), "2 ms early, then timer": kq(0x20, 0.002, last), "5 ms early, then timer": kq(0x20, 0.005, last), "10 ms early, then timer": kq(0x20, 0.010, last),
    "3 ms early, then 1 ms naps": kq(0x20, 0.003, naps(0.001)), "5 ms early, then 1 ms naps": kq(0x20, 0.005, naps(0.001)), "10 ms early, then 1 ms naps": kq(0x20, 0.010, naps(0.001)), "10 ms early, then 0.5 ms naps": kq(0x20, 0.010, nap),
    "16 ms early, then 2 ms naps": kq(0x20, 0.016, naps(0.002)), "timer, real time": realtime(kq()), "busy loop": spin}
late = {name: [] for name in WAYS}
def turn(name):
    until = WAYS[name](); due = now()
    for _ in range(50):
        due += INTERVAL; until(due); late[name].append(1e3 * (now() - due))
import subprocess
print("load", os.getloadavg(), os.cpu_count(), os.uname().machine, os.uname().release, flush=True)
for r in range(int(sys.argv[1])):
    for name in WAYS:
        beside = subprocess.Popen([sys.executable, "-c", "while True: pass"]) if "beside" in name else None
        t = threading.Thread(target=turn, args=(name,)); t.start(); t.join()
        if beside: beside.kill(); beside.wait()
for name, times in late.items():
    cuts = statistics.quantiles(times, n=1000)
    print(f"LATE {name:32} median {statistics.median(times):6.2f}  90% {cuts[899]:6.2f}  99% {cuts[989]:6.2f}  most {max(times):6.2f}  over 5 ms {sum(t > 5 for t in times)} of {len(times)}")
print("load", os.getloadavg())
