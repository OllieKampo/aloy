"""Wake a task from a thread: stock Future (two loop passes) against an own future-like bell (one pass)."""
import asyncio, sys, threading, time, statistics
try: import uvloop
except ImportError: uvloop=None
class Bell:
    _asyncio_future_blocking=False
    def __init__(s, loop): s.loop=loop; s.cb=None; s.state=0
    def get_loop(s): return s.loop
    def add_done_callback(s, cb, *, context=None): s.cb=cb; s.ctx=context
    def done(s): return s.state!=0
    def cancel(s, msg=None):
        if s.state: return False
        s.state=2; s.loop.call_soon(s.cb, s, context=s.ctx); return True
    def result(s):
        if s.state==2: raise asyncio.CancelledError
    def wake(s):
        if not s.state:
            s.state=1; s.loop.call_soon_threadsafe(s.cb, s, context=s.ctx)
    def __await__(s):
        s._asyncio_future_blocking=True
        yield s
        return s.result()
def stock(loop):
    f=loop.create_future()
    def res():
        if not f.done(): f.set_result(None)
    return f, lambda: loop.call_soon_threadsafe(res)
def own(loop):
    b=Bell(loop); return b, b.wake
async def main(kind,busy,n):
    loop=asyncio.get_running_loop(); lat=[]; stop=False
    box=[None]; go=threading.Semaphore(0)
    def waker():
        for _ in range(n):
            go.acquire(); time.sleep(0.0005)
            w=box[0]; box[0]=time.perf_counter(); w()
    def spin():
        while not stop: sum(range(100))
    b=[threading.Thread(target=spin) for _ in range(busy)]
    t=threading.Thread(target=waker); 
    for x in b: x.start()
    t.start()
    for _ in range(n):
        f,w=kind(loop); box[0]=w; go.release(); await f
        lat.append(time.perf_counter()-box[0])
    stop=True; t.join(); [x.join() for x in b]
    lat.sort(); return f"p50 {lat[n//2]*1e6:8.0f} us  p99 {lat[int(n*.99)]*1e6:8.0f} us"
for name,run in (("asyncio",asyncio.run),)+((("uvloop",uvloop.run),) if uvloop else ()):
    for busy in (0,1):
        for k in (stock,own):
            print(sys.version.split()[0], "GIL" if sys._is_gil_enabled() else "FT", name, "busy" if busy else "quiet", f"{k.__name__:6}", run(main(k,busy,200 if busy else 2000)), flush=True)
