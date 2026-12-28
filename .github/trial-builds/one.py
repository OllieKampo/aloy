"""Temporary: µs a value of short races, for one build. Prints one line each."""

import queue
import sys
import threading
import time

from aloy.concurrency import Channel


def stream(make, count):
    send, receive = make()

    def feed():
        for value in range(count):
            send(value)

    thread = threading.Thread(target=feed)
    start = time.perf_counter()
    thread.start()
    for _ in range(count):
        receive()
    taken = time.perf_counter() - start
    thread.join()
    return taken / count * 1e6


def answers(make, count):
    ask, asked = make()
    answer, answered = make()

    def serve():
        for _ in range(count):
            answer(asked())

    thread = threading.Thread(target=serve)
    start = time.perf_counter()
    thread.start()
    for value in range(count):
        ask(value)
        answered()
    taken = time.perf_counter() - start
    thread.join()
    return taken / count * 1e6


def channel(limit):
    def make():
        it = Channel(limit)
        return it.send, it.receive

    return make


def standard(limit):
    def make():
        it = queue.Queue(limit or 0)
        return it.put, it.get

    return make


name = sys.argv[1]
kind = standard if name == "queue.Queue" else channel
for race, run in (
    ("limit 1", lambda: stream(kind(1), 2000)),
    ("answers", lambda: answers(kind(None), 1000)),
    ("limit 100", lambda: stream(kind(100), 5000)),
    ("no limit", lambda: stream(kind(None), 5000)),
):
    run()
    print(f"{name}|{race}|" + " ".join(f"{run():.3f}" for _ in range(12)))
