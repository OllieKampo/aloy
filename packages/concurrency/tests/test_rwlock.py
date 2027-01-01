"""RWLock in threads: who gets in beside whom, whose turn it is, and what fails."""

import asyncio
import contextlib
import copy
import itertools
import pickle
import random
import signal
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

import pytest

from aloy.concurrency import Channel, RWLock

from .tasks import interrupt
from .threads import LONG, finish, interrupted, start

Take = Callable[..., Any]
READ, WRITE = "read", "write"
SIDES = [READ, WRITE]


class Holding:
    """A thread that holds a lock until it is told to let go."""

    def __init__(self, take: Take) -> None:
        self.take = take
        self.has_it = threading.Event()
        self.lets_go = threading.Event()
        (self.thread,) = start(self.run)

    def run(self) -> None:
        with self.take():
            self.has_it.set()
            self.lets_go.wait(LONG)

    def __enter__(self) -> "Holding":
        assert self.has_it.wait(LONG)
        return self

    def __exit__(self, *_: object) -> None:
        self.let_go()

    def let_go(self) -> None:
        self.lets_go.set()
        finish([self.thread])


def until_waiting(lock: RWLock, count: int) -> None:
    """Wait until so many stand in line for a lock."""
    end = time.monotonic() + LONG
    while f", {count} waiting>" not in repr(lock):
        assert time.monotonic() < end, repr(lock)
        time.sleep(0.001)


def free(take: Take) -> bool:
    try:
        with take(timeout=0):
            return True
    except TimeoutError:
        return False


class TestWhoGetsIn:
    def test_many_read_and_nobody_writes_meanwhile(self) -> None:
        lock = RWLock()
        with Holding(lock.read), Holding(lock.read), Holding(lock.read):
            assert free(lock.read)
            assert not free(lock.write)
            assert repr(lock) == "<RWLock: held to read by 3>"
        assert free(lock.write)
        assert repr(lock) == "<RWLock: free>"

    def test_one_writes_and_nobody_else_gets_in(self) -> None:
        lock = RWLock()
        with Holding(lock.write):
            assert not free(lock.read)
            assert not free(lock.write)
            assert repr(lock) == "<RWLock: held to write>"
        assert free(lock.read)

    def test_an_error_in_the_block_lets_go_and_goes_on(self) -> None:
        lock = RWLock()
        for take in (lock.read, lock.write):
            with pytest.raises(LookupError, match="from the block"), take():
                raise LookupError("from the block")
            assert free(lock.write)

    def test_the_lock_is_taken_by_with_and_not_before(self) -> None:
        lock = RWLock()
        guard = lock.write()
        assert free(lock.write)
        assert repr(guard) == "<`with lock.write():` not held>"
        for _ in range(2):  # one after the other, it can be used again
            with guard:
                assert repr(guard) == "<`with lock.write():` held>"
                assert repr(lock) == "<RWLock: held to write>"
        assert free(lock.write)

    def test_a_write_is_seen_whole(self) -> None:
        lock, pair, seen = RWLock(), [0, 0], Channel[tuple[int, int]]()
        rounds = 300

        def write() -> None:
            for _ in range(rounds):
                with lock.write():
                    pair[0] += 1
                    time.sleep(0)  # let another thread run
                    pair[1] += 1

        def read() -> None:
            for _ in range(rounds):
                with lock.read():
                    first = pair[0]
                    time.sleep(0)
                    seen.send((first, pair[1]))

        finish(start(*[write, read] * 4))
        assert pair == [4 * rounds] * 2
        pairs = seen.receive_many(9 * rounds)
        assert len(pairs) == 4 * rounds
        assert all(first == second for first, second in pairs)


class TestTurns:
    def test_a_waiting_writer_holds_back_new_readers(self) -> None:
        lock, order = RWLock(), list[str]()

        def use(side: str) -> None:
            with getattr(lock, side)():
                order.append(side)

        with Holding(lock.read):
            writers = start(partial(use, WRITE))
            until_waiting(lock, 1)
            assert not free(lock.read)
            readers = start(partial(use, READ))
            until_waiting(lock, 2)
        finish(writers + readers)
        assert order == [WRITE, READ]

    def test_the_readers_that_waited_go_before_the_next_writer(self) -> None:
        lock, order = RWLock(), list[str]()
        inside = threading.Barrier(3)

        def read() -> None:
            with lock.read():
                inside.wait(LONG)  # all of them have to be in at once
                order.append(READ)

        def write() -> None:
            with lock.write():
                order.append(WRITE)

        with Holding(lock.write):
            writers = start(write)
            until_waiting(lock, 1)
            readers = start(read, read, read)
            until_waiting(lock, 4)
        finish(writers + readers)
        assert order == [READ, READ, READ, WRITE]

    @pytest.mark.parametrize(("greedy", "patient"), [SIDES, SIDES[::-1]])
    def test_neither_side_can_starve_the_other(self, greedy: str, patient: str) -> None:
        lock, done = RWLock(), threading.Event()

        def hold_again_and_again() -> None:
            while not done.is_set():
                with getattr(lock, greedy)():
                    time.sleep(0.001)  # long enough that these overlap

        threads = start(*[hold_again_and_again] * 4)
        try:
            for _ in range(30):
                with getattr(lock, patient)(timeout=LONG):
                    pass
        finally:
            done.set()
        finish(threads)

    def test_a_writer_that_gives_up_lets_readers_in(self) -> None:
        lock, done = RWLock(), threading.Event()

        def give_up() -> None:
            while not done.is_set():
                with contextlib.suppress(TimeoutError), lock.write(timeout=0.2):
                    pass

        with Holding(lock.read):
            writers = start(give_up)
            until_waiting(lock, 1)
            with lock.read(timeout=LONG):
                done.set()
        finish(writers)


class TestWaits:
    @pytest.mark.parametrize("side", SIDES)
    def test_a_timeout_ends_a_wait(self, side: str) -> None:
        lock = RWLock()
        take = getattr(lock, side)
        with Holding(lock.write):
            began = time.perf_counter()
            with (
                pytest.raises(
                    TimeoutError, match=f"free to {side} within timeout=0.05"
                ),
                take(timeout=0.05),
            ):
                pytest.fail("the block ran")
            assert time.perf_counter() - began >= 0.05
        with take(timeout=0.05):
            pass
        assert free(lock.write)

    @pytest.mark.parametrize("side", SIDES)
    def test_ctrl_c_ends_a_wait(self, side: str) -> None:
        lock = RWLock()
        with Holding(lock.write) as holding:
            with interrupted(holding.let_go), getattr(lock, side)():
                pytest.fail("the block ran")
            assert not free(lock.read)
        assert free(lock.write)

    @pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs a fine timer")
    @pytest.mark.parametrize("side", SIDES)
    def test_an_interrupt_at_any_moment_leaves_no_lock_held(self, side: str) -> None:
        lock = RWLock()

        def take_it_again_and_again() -> None:
            assert free(lock.write)
            while True:
                with getattr(lock, side)():
                    pass

        # Python 3.14 skips `__exit__` if a handler raises just as the lock has
        # been taken.
        assert interrupt(take_it_again_and_again) == 200
        assert free(lock.write)

    def test_a_lock_is_free_once_what_took_it_is_thrown_away(self) -> None:
        lock = RWLock()
        taken = lock.write()
        taken.__enter__()
        assert repr(lock) == "<RWLock: held to write>"
        entered = threading.Event()

        def read() -> None:
            with lock.read():
                entered.set()

        threads = start(read)
        until_waiting(lock, 1)
        del taken
        assert entered.wait(LONG)
        finish(threads)
        assert free(lock.write)

    def test_waits_that_end_early_lose_no_wake_up(self) -> None:
        lock, inside = RWLock(), [0, 0]
        guard = threading.Lock()
        entered = Channel[str]()

        def work(seed: int) -> None:
            numbers = random.Random(seed)
            for _ in range(400):
                side = numbers.choice(SIDES)
                timeout = numbers.choice([None, None, 0, 1e-5, 1e-4, 1e-3])
                try:
                    with getattr(lock, side)(timeout=timeout):
                        with guard:
                            inside[side == WRITE] += 1
                            readers, writers = inside
                        assert (readers, writers) == (0, 1) or not writers
                        time.sleep(numbers.random() * 1e-4)
                        with guard:
                            inside[side == WRITE] -= 1
                        entered.send(side)
                except TimeoutError:
                    pass

        finish(start(*[partial(work, seed) for seed in range(8)]))
        assert len(entered) >= 8 * 400 / 6
        assert free(lock.write)

    @pytest.mark.parametrize(
        ("wrong", "error"), [(-1, ValueError), (2e9, ValueError), ("1", TypeError)]
    )
    def test_a_wrong_timeout_is_refused_before_the_block(
        self, wrong: Any, error: type[Exception]
    ) -> None:
        lock = RWLock()
        for take in (lock.read, lock.write):
            with pytest.raises(error, match="timeout must be"):
                take(timeout=wrong)


class TestMistakes:
    @pytest.mark.parametrize(("held", "asked"), list(itertools.product(SIDES, SIDES)))
    def test_a_thread_cannot_take_a_lock_it_holds(self, held: str, asked: str) -> None:
        lock = RWLock()
        for timeout in (None, 0):
            with (
                getattr(lock, held)(),
                pytest.raises(RuntimeError, match=rf"^{asked}\(\) would wait for ever"),
                getattr(lock, asked)(timeout=timeout),
            ):
                pytest.fail("the block ran")
            assert free(lock.write)

    def test_the_error_says_what_to_do_instead(self) -> None:
        once = r"take it once, around everything that needs it$"
        for held, asked, instead in (
            ("read", "write", r"let go, take it to write, and look again"),
            ("read", "read", once),
            ("write", "read", once),
            ("write", "write", once),
        ):
            lock = RWLock()
            with (
                getattr(lock, held)(),
                pytest.raises(RuntimeError, match=instead),
                getattr(lock, asked)(),
            ):
                pytest.fail("the block ran")

    def test_two_locks_have_nothing_to_do_with_each_other(self) -> None:
        with RWLock().write(), RWLock().write(), RWLock().read():
            pass

    def test_what_read_returns_is_for_one_with_at_a_time(self) -> None:
        lock = RWLock()
        guard = lock.read()
        with Holding(lambda: guard):
            with (
                pytest.raises(RuntimeError, match=r"call read\(\) anew for each"),
                guard,
            ):
                pytest.fail("the block ran")
            assert repr(lock) == "<RWLock: held to read by 1>"
        assert free(lock.write)

    def test_letting_go_of_a_lock_that_is_not_held_is_an_error(self) -> None:
        lock = RWLock()
        with pytest.raises(RuntimeError, match=r"use it as `with lock\.write\(\):`"):
            lock.write().__exit__(None, None, None)

    def test_a_generator_can_let_go_on_another_thread(self) -> None:
        lock = RWLock()

        def items() -> Iterator[int]:
            with lock.read():
                yield 1

        generator: Any = items()
        assert next(generator) == 1
        assert repr(lock) == "<RWLock: held to read by 1>"
        finish(start(generator.close))
        assert free(lock.write)

    def test_on_an_event_loop_it_must_not_block(self) -> None:
        lock = RWLock()

        async def main() -> None:
            for side in SIDES:
                with (
                    pytest.raises(
                        RuntimeError, match=rf"async with lock\.{side}_async"
                    ),
                    getattr(lock, side)(),
                ):
                    pytest.fail("the block ran")
                assert free(getattr(lock, side))

        asyncio.run(main())
        assert free(lock.write)

    def test_it_stays_in_its_process(self) -> None:
        lock: Any = RWLock()
        for copies in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError, match=r"cannot be copied or pickled.*Lock"):
                copies(lock)
        assert lock == lock
        assert lock != RWLock()
        assert {lock: "found"}[lock] == "found"
