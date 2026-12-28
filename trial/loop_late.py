import asyncio, sys, time, threading, platform
P=time.perf_counter
def show(name,l):
    l.sort(); n=len(l); print(f"{platform.system()} {platform.machine()} {sys.version[:7]} {name:34} p50 {l[n//2]*1e3:7.2f} p90 {l[int(n*.9)]*1e3:7.2f} p99 {l[int(n*.99)]*1e3:7.2f} max {l[-1]*1e3:7.2f} ms", flush=True)
async def by_loop(step,n):
    loop=asyncio.get_running_loop(); late=[]; due=P()+step
    for _ in range(n):
        while (left:=due-P())>0:
            f=loop.create_future(); loop.call_later(left,lambda f=f: f.done() or f.set_result(None)); await f
        late.append(P()-due); due+=step
    return late
async def by_kqueue(step,n):
    import select
    loop=asyncio.get_running_loop(); late=[]; kq=select.kqueue(); box=[None]
    loop.add_reader(kq.fileno(), lambda: (kq.control(None,8,0), box[0].done() or box[0].set_result(None)))
    due=P()+step
    for _ in range(n):
        while (left:=due-P())>0:
            box[0]=loop.create_future()
            kq.control([select.kevent(1,select.KQ_FILTER_TIMER,select.KQ_EV_ADD|select.KQ_EV_ONESHOT,0x2|0x20 if sys.platform=="darwin" else 0,int(left*1e6)+1)],0,0)
            await box[0]
        late.append(P()-due); due+=step
    loop.remove_reader(kq.fileno()); kq.close(); return late
async def by_thread(step,n):
    loop=asyncio.get_running_loop(); late=[]; due=P()+step; go=threading.Semaphore(0); box=[None]
    def nap():
        for _ in range(n):
            go.acquire(); f,d=box[0]
            while (left:=d-P())>0: time.sleep(left-.016 if left>.018 else min(left,.001))
            loop.call_soon_threadsafe(lambda f=f: f.done() or f.set_result(None))
    t=threading.Thread(target=nap); t.start()
    for _ in range(n):
        f=loop.create_future(); box[0]=(f,due); go.release(); await f
        late.append(P()-due); due+=step
    t.join(); return late
for step,n in ((.01,400),(.05,120),(1.0,12)):
    show(f"asyncio timer, every {step} s",asyncio.run(by_loop(step,n)))
    if sys.platform=="darwin": show(f"kqueue in the loop, every {step} s",asyncio.run(by_kqueue(step,n)))
    if sys.platform=="win32": show(f"a thread's naps, every {step} s",asyncio.run(by_thread(step,n)))
