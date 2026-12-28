"""Every reference is accounted for: values come out with the count they went in
with, and each is finalised once, as soon as its last user drops it.
"""

import gc
import random
import sys
import threading
import time
from collections import deque

from aloy.concurrency import Channel

end = time.time() + float(sys.argv[1])


class Value:
    made, finalised = (
        deque(),
        deque(),
    )  # not a lock: a finaliser can run inside a thread that holds it

    def __init__(self):
        self.me = (
            self if random.random() < 0.1 else None
        )  # some only the collector can free
        Value.made.append(None)

    def __del__(self):
        Value.finalised.append(None)


# On one thread, the count is the same before, during (+1) and after.
c = Channel()
for value in [object(), [1], "text" * 9, 10**9, None, 5, Value(), int]:
    before = sys.getrefcount(value)
    c.send(value)
    during = sys.getrefcount(value)
    got = c.receive()
    after = sys.getrefcount(value)
    kept = before > 2**30  # immortal, so never counted
    assert got is value and (during, after) == (
        (before,) * 2 if kept else (before + 1,) * 2
    ), (value, before, during, after)
    del got
    assert sys.getrefcount(value) == before
del value
shared = [Value() for _ in range(50)]
counts = [sys.getrefcount(v) for v in shared]
rounds = 0
stop = False


def collect():
    while not stop:
        gc.collect()
        time.sleep(0.002)


g = threading.Thread(target=collect)
g.start()
while time.time() < end:
    rounds += 1
    cap = random.choice([None, 1, 3, 100])
    drops = cap is not None and random.random() < 0.3
    one, two = Channel(cap, overflow="drop_oldest" if drops else "wait"), Channel()

    def send():
        r = random.Random()
        for n in range(300):
            v = Value() if r.random() < 0.7 else r.choice(shared)
            while True:
                try:
                    one.send(v, timeout=r.choice([None, 0, 1e-5]))
                    break
                except TimeoutError:
                    pass
            if r.random() < 0.5:
                del v

    def relay():
        for v in one:
            two.send(v)  # sent on by a thread that did not make it

    def receive():
        kept = []
        for v in two:
            if random.random() < 0.1:
                kept.append(v)

    ss = [threading.Thread(target=send) for _ in range(random.randint(1, 3))]
    rs = [threading.Thread(target=relay) for _ in range(2)]
    ts = [threading.Thread(target=receive) for _ in range(2)]
    for t in ss + rs + ts:
        t.start()
    for t in ss:
        t.join(30)
        assert not t.is_alive()
    one.close()
    for t in rs:
        t.join(30)
        assert not t.is_alive()
    two.close()
    for t in ts:
        t.join(30)
        assert not t.is_alive()
stop = True
g.join()
del one, two, send, relay, receive, ss, rs, ts, t, g
for _ in range(5):
    gc.collect()
    time.sleep(0.02)
assert [sys.getrefcount(v) for v in shared] == counts, "a shared value's count is off"
print(
    sys.version.split()[0],
    rounds,
    "rounds;",
    len(Value.made),
    "made,",
    len(Value.finalised),
    "finalised,",
    len(Value.made) - len(Value.finalised) - 50,
    "left over (want 0)",
)
