"""AtomicInt and AtomicRef: what each call does, and that threads lose nothing."""

import contextlib
import copy
import gc
import inspect
import itertools
import pickle
import subprocess
import sys
import threading
import time
import warnings
import weakref
from collections.abc import Callable, Iterator
from decimal import Decimal
from fractions import Fraction
from functools import partial
from typing import Any
from unittest.mock import ANY

import pytest
from hypothesis import given
from hypothesis import strategies as st

from aloy.concurrency import AtomicInt, AtomicRef

from .threads import LONG, SEES_REFERENCES, finish, start

LARGEST = 2**63 - 1
SMALLEST = -(2**63)
in_64_bits = st.integers(SMALLEST, LARGEST)


# Each is a program of its own, since a fault here would end the tests too.
RUNS_OUT_OF_MEMORY = """
import resource
from aloy.concurrency import AtomicInt

count = AtomicInt(1_000)
# To put a sum into one of these takes no memory but for the sum.
sums = [[None] for _ in range(1_000_000)]
pages = int(open("/proc/self/statm").read().split()[0])
limit = pages * resource.getpagesize() + 10_000_000
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
try:
    for sum in sums:
        sum[0] = count.add(1)
    print("never ran out")
except MemoryError:
    sums.clear()
    print("went on")
"""

HAS_A_PANIC_PASS_THROUGH = """
from aloy.concurrency import AtomicInt

count = AtomicInt()
try:
    count.set("1")
except TypeError:
    pass
# PyO3 makes this class, and starts the panic again when it is raised.
[Panic] = [c for c in BaseException.__subclasses__() if c.__name__ == "PanicException"]

class Broken:
    def __index__(self):
        raise Panic("something in Rust")

for call in (count.add, count.set):
    try:
        call(Broken())
    except Panic:
        print("went on")
"""

IMPORTS_IT_TWICE = """
import sys

for _ in range(2):
    from aloy.concurrency import AtomicInt
    count = AtomicInt()
    print(count.add(1), count.add(True))
    for name in [name for name in sys.modules if name.startswith("aloy")]:
        del sys.modules[name]
"""

EXITS_WHILE_THREADS_UPDATE = """
import threading, time
from aloy.concurrency import AtomicInt, AtomicRef

class Slow:
    def __index__(self):
        return sum(range(300)) and 1

def again(call, argument):
    while True:
        call(argument)

def slow(value):
    return sum(range(300)) and value + 1

count, ref = AtomicInt(), AtomicRef(0)
for call in (count.update, ref.update):
    threading.Thread(target=again, args=(call, slow), daemon=True).start()
for call in (count.add, count.set):
    threading.Thread(target=again, args=(call, Slow()), daemon=True).start()
time.sleep(0.02)
"""


def run(program: str) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=LONG
    )
    return result.returncode, result.stdout + result.stderr


def together(*targets: Callable[[], object]) -> None:
    """Run each target on a thread of its own, all from the same moment."""
    ready = threading.Barrier(len(targets))

    def run(target: Callable[[], object]) -> None:
        ready.wait()
        target()

    finish(start(*[partial(run, target) for target in targets]))


@contextlib.contextmanager
def no_garbage_collection() -> Iterator[None]:
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


class TestAtomicInt:
    def test_each_change_returns_a_value(self) -> None:
        count = AtomicInt()
        assert count.value == 0
        assert count.add(5) == 5
        assert count.add(-7) == -2
        assert count.set(10) == -2
        assert count.compare_and_set(9, 1) is False
        assert count.compare_and_set(10, 1) is True
        assert count.update(lambda value: value * 6) == 6
        assert count.value == 6

    def test_a_sum_that_does_not_fit_changes_nothing(self) -> None:
        count = AtomicInt(LARGEST - 1)
        assert count.add(1) == LARGEST
        with pytest.raises(OverflowError, match=r"807 \+ 1 does not fit in 64 bits"):
            count.add(1)
        with pytest.raises(OverflowError, match="what fn returns must fit in 64 bits"):
            count.update(lambda value: value + 1)
        assert count.value == LARGEST
        count.set(SMALLEST)
        with pytest.raises(OverflowError, match=r"still holds -9223372036854775808;"):
            count.add(-1)
        assert count.value == SMALLEST

    @given(st.integers())
    def test_a_number_is_taken_whole_or_refused(self, number: int) -> None:
        count = AtomicInt(1)
        changes: list[Callable[[int], object]] = [
            AtomicInt,
            count.set,
            lambda number: count.compare_and_set(number, number),
        ]
        for change in changes:
            if SMALLEST <= number <= LARGEST:
                change(number)
                assert count.value in (1, number)
            else:
                with pytest.raises(OverflowError, match=r"from -2.* but got"):
                    change(number)
                assert count.value == 1

    @given(st.lists(st.tuples(st.sampled_from(["add", "set", "swap"]), in_64_bits)))
    def test_it_does_as_an_int_with_a_limit(self, steps: list[tuple[str, int]]) -> None:
        count, model = AtomicInt(), 0
        for step, number in steps:
            if step == "set":
                assert count.set(number) == model
                model = number
            elif step == "swap":
                assert count.compare_and_set(number, 1) == (number == model)
                model = 1 if number == model else model
            elif SMALLEST <= model + number <= LARGEST:
                model += number
                assert count.add(number) == model
            else:
                with pytest.raises(OverflowError):
                    count.add(number)
            assert count.value == model

    @pytest.mark.parametrize("wrong", [1.0, "1", None, Fraction(1)])
    def test_only_an_int_is_a_number_for_it(self, wrong: Any) -> None:
        count = AtomicInt(3)
        calls: list[tuple[str, Callable[[], object]]] = [
            ("value", lambda: count.set(wrong)),
            ("delta", lambda: count.add(wrong)),
            ("expected", lambda: count.compare_and_set(wrong, 1)),
            ("new", lambda: count.compare_and_set(3, wrong)),
            ("what fn returns", lambda: count.update(lambda _: wrong)),
        ]
        for name, call in calls:
            with pytest.raises(TypeError, match=f"^{name} must be an int, such as 5,"):
                call()
        assert count.value == 3

    def test_what_stands_for_an_int_is_one(self) -> None:
        class Port:
            def __index__(self) -> int:
                return 80

        class Broken:
            def __index__(self) -> int:
                raise LookupError("no port")

        count = AtomicInt(Port())  # type: ignore[arg-type]
        assert count.add(True) == 81
        assert count.add(Port()) == 161  # type: ignore[arg-type]
        for call in (AtomicInt, count.add):
            with pytest.raises(LookupError, match="no port"):
                call(Broken())  # type: ignore[arg-type]
        assert count.value == 161

    def test_add_is_a_method_like_any_other(self) -> None:
        class Requests(AtomicInt):
            def add(self, delta: int, /) -> int:
                return super().add(delta * 2)

        count: Any = Requests()
        assert count.add(2) == 4
        assert AtomicInt.add(count, 1) == 5
        assert str(inspect.signature(AtomicInt.add)) == "(self, delta, /)"
        assert str(AtomicInt.add.__doc__).startswith("Add a number, which may be")
        # Its Rust trusts Python to have looked at both of these.
        with pytest.raises(TypeError, match=r"'add' .* doesn't apply to a 'int'"):
            AtomicInt.add(5, 1)  # type: ignore[arg-type]
        for arguments in ((), (1, 2)):
            with pytest.raises(TypeError, match="takes exactly one argument"):
                AtomicInt().add(*arguments)
        with pytest.raises(TypeError, match="takes no keyword arguments"):
            AtomicInt().add(delta=1)  # type: ignore[call-arg]
        assert count.value == 5

    def test_an_error_of_add_goes_away_once_it_is_dealt_with(self) -> None:
        def errors() -> int:
            gc.collect()
            kinds = [type(each) for each in gc.get_objects()]
            return kinds.count(TypeError) + kinds.count(OverflowError)

        count: Any = AtomicInt(1)
        before = errors()
        for wrong in ("1", 2**64, LARGEST):
            with pytest.raises((TypeError, OverflowError)):
                count.add(wrong)
        assert errors() <= before

    @pytest.mark.skipif(sys.platform != "linux", reason="sets a limit as Linux does")
    def test_add_raises_when_memory_runs_out(self) -> None:
        code, output = run(RUNS_OUT_OF_MEMORY)
        # Without the GIL, Python can have more memory in reserve than it needs.
        gil = getattr(sys, "_is_gil_enabled", lambda: True)()
        assert (code, output) == (0, "went on\n") or (code == 0 and not gil)

    def test_a_panic_that_comes_through_add_is_raised(self) -> None:
        code, output = run(HAS_A_PANIC_PASS_THROUGH)
        assert (code, output.count("went on")) == (0, 2)

    def test_add_is_put_in_place_once(self) -> None:
        assert run(IMPORTS_IT_TWICE) == (0, "1 2\n1 2\n")

    def test_a_change_in_two_steps_is_refused(self) -> None:
        count: Any = AtomicInt(1)
        with pytest.raises(AttributeError, match=r"call count\.add\(1\), or"):
            count.value += 1
        with pytest.raises(TypeError, match=r"has no \+=; call count\.add\(1\)"):
            count += 1
        with pytest.raises(TypeError, match=r"has no -=; call count\.add\(-1\)"):
            count -= 1
        assert count.value == 1

    def test_it_equals_only_itself_and_no_number(self) -> None:
        count: Any = AtomicInt(1)
        assert count == count
        assert count != AtomicInt(1)
        assert count != "1"
        assert count is not None and count != None  # noqa: E711
        assert {count: "found"}[count] == "found"
        assert count == ANY
        for number in (1, 1.0, True, Fraction(1), Decimal(1), 1j):
            with pytest.raises(TypeError, match=r"compare count\.value"):
                count == number  # noqa: B015
            with pytest.raises(TypeError, match=r"compare count\.value"):
                number != count  # noqa: B015
            with pytest.raises(TypeError, match=r"compare count\.value"):
                count < number  # noqa: B015
            with pytest.raises(TypeError, match=r"compare count\.value"):
                number <= count  # noqa: B015
        with pytest.raises(TypeError, match="not supported between"):
            count < AtomicInt(2)  # noqa: B015
        assert AtomicInt(0)

    def test_threads_lose_no_change(self) -> None:
        count, peak, taken = AtomicInt(), AtomicInt(), list[list[int]]()

        def work(start: int) -> None:
            mine = [count.add(1) for _ in range(5_000)]
            for number in range(start, 20_000, 8):
                peak.update(partial(max, number))
            taken.append(mine)

        together(*[partial(work, start) for start in range(8)])
        assert count.value == 40_000
        assert sorted(itertools.chain(*taken)) == list(range(1, 40_001))
        assert peak.value == 19_999

    def test_a_reset_loses_no_change(self) -> None:
        count, read = AtomicInt(), AtomicInt()
        going = AtomicInt(7)

        def add() -> None:
            for _ in range(10_000):
                count.add(1)
            going.add(-1)

        def reset() -> None:
            while going.value:
                read.add(count.set(0))

        together(*[add] * 7, reset)
        assert read.value + count.value == 70_000

    def test_it_is_freed_as_soon_as_nothing_refers_to_it(self) -> None:
        with no_garbage_collection():
            count = AtomicInt()
            for _ in range(10):
                count.add(1)
            freed = weakref.ref(count)
            del count
            assert freed() is None

    def test_the_garbage_collector_frees_one_that_threads_fought_over(self) -> None:
        # Without the GIL, Python leaves the references to such a counter
        # alone, which makes it faster and takes a collection to free it. Two
        # threads may miss each other for a while, so they try again.
        def add(count: AtomicInt) -> None:
            for _ in range(10_000):
                count.add(1)

        began = time.monotonic()
        with no_garbage_collection():
            while time.monotonic() - began < LONG:
                count = AtomicInt()
                together(*[partial(add, count)] * 8)
                assert count.value == 80_000
                freed = weakref.ref(count)
                del count
                if freed() is not None or not SEES_REFERENCES:
                    break
            assert (freed() is not None) is SEES_REFERENCES
            gc.collect()
            assert freed() is None


class TestAtomicRef:
    def test_each_change_returns_an_object(self) -> None:
        first, second = ["first"], ["second"]
        ref = AtomicRef(first)
        assert ref.value is first
        assert ref.set(second) is first
        assert ref.value is second
        third = ref.update(lambda value: [*value, "third"])
        assert third == ["second", "third"]
        assert ref.value is third

    def test_it_is_compared_by_identity(self) -> None:
        value = [1]
        ref = AtomicRef(value)
        assert ref.compare_and_set([1], []) is False
        assert ref.value is value
        assert ref.compare_and_set(value, []) is True
        assert ref.value == []

    def test_it_can_hold_none(self) -> None:
        ref: AtomicRef[str | None] = AtomicRef(None)
        assert ref.value is None
        assert ref.compare_and_set(None, "set") is True
        assert ref.set(None) == "set"

    def test_a_change_in_two_steps_is_refused(self) -> None:
        ref: Any = AtomicRef(1)
        with pytest.raises(AttributeError, match=r"call ref\.set\(new\).*ref\.update"):
            ref.value += 1
        with pytest.raises(AttributeError, match=r"call ref\.set\(new\)"):
            del ref.value
        assert ref.value == 1

    def test_a_subclass_can_add_to_it(self) -> None:
        class Named(AtomicRef[int]):
            def __init__(self, value: int, name: str) -> None:
                self.name = name

            def __new__(cls, value: int, name: str) -> "Named":
                return super().__new__(cls, value)

            @property
            def value(self) -> int:
                return super().value * 100

        ref = Named(1, "limit")
        assert ref.name == "limit"
        del ref.name
        assert not hasattr(ref, "name")
        assert ref.value == 100
        assert ref.update(lambda value: value + 1) == 2
        assert ref.compare_and_set(2, 3) is True
        assert ref.set(4) == 3
        assert ref.value == 400

    def test_it_equals_only_itself(self) -> None:
        ref = AtomicRef(0)
        assert ref == ref
        assert ref != AtomicRef(0)
        assert {ref: "found"}[ref] == "found"
        assert ref

    def test_its_repr_shows_what_it_holds(self) -> None:
        ref: AtomicRef[object] = AtomicRef({"debug": True})
        assert repr(ref) == "AtomicRef({'debug': True})"
        ref.set([ref])
        assert repr(ref) == "AtomicRef([AtomicRef([...])])"
        ref.set(ref)
        with pytest.raises(RecursionError):
            repr(ref)

    def test_threads_lose_no_update(self) -> None:
        seen: AtomicRef[tuple[int, ...]] = AtomicRef(())

        def add(number: int) -> None:
            for step in range(100):
                new = number * 100 + step
                seen.update(partial(lambda new, old: (*old, new), new))

        together(*[partial(add, number) for number in range(8)])
        assert sorted(seen.value) == list(range(800))

    def test_what_it_drops_can_use_it(self) -> None:
        class Notes:
            def __init__(self, ref: AtomicRef[Any], log: list[object]) -> None:
                self.ref, self.log = ref, log

            def __del__(self) -> None:
                self.log.append(self.ref.value)
                self.ref.compare_and_set("second", "changed as it went")

        ref: AtomicRef[Any] = AtomicRef(None)
        log: list[object] = []
        ref.set(Notes(ref, log))
        ref.set("second")
        gc.collect()
        assert log == ["second"]
        assert ref.value == "changed as it went"

    def test_a_cycle_through_it_is_collected(self) -> None:
        class Node:
            pass

        node: Any = Node()
        node.ref = AtomicRef(node)
        gone = weakref.ref(node.ref)
        del node
        gc.collect()
        assert gone() is None


atomics: list[Callable[[], AtomicInt | AtomicRef[int]]] = [
    lambda: AtomicInt(1),
    lambda: AtomicRef(1),
]


def test_a_program_exits_cleanly_while_daemon_threads_update() -> None:
    for _ in range(5):
        assert run(EXITS_WHILE_THREADS_UPDATE) == (0, "")


@pytest.mark.parametrize("make", atomics)
class TestBoth:
    def test_update_tries_again_if_another_came_between(
        self, make: Callable[[], AtomicInt | AtomicRef[int]]
    ) -> None:
        atomic, seen = make(), list[int]()

        def fn(value: int) -> int:
            seen.append(value)
            if len(seen) == 1:
                finish(start(lambda: atomic.set(5000)))
            return value + 1

        assert atomic.update(fn) == 5001
        assert seen == [1, 5000]
        assert atomic.value == 5001

    def test_threads_that_compare_and_set_lose_no_change(
        self, make: Callable[[], AtomicInt | AtomicRef[int]]
    ) -> None:
        atomic = make()

        def add() -> None:
            for _ in range(2_000):
                value = atomic.value
                while not atomic.compare_and_set(value, value + 1):
                    value = atomic.value

        together(*[add] * 8)
        assert atomic.value == 16_001

    def test_an_error_from_fn_changes_nothing(
        self, make: Callable[[], AtomicInt | AtomicRef[int]]
    ) -> None:
        atomic = make()
        with pytest.raises(ZeroDivisionError):
            atomic.update(lambda value: value // 0)
        assert atomic.value == 1

    def test_update_refuses_an_async_function(
        self, make: Callable[[], AtomicInt | AtomicRef[int]]
    ) -> None:
        async def load(old: int) -> int:
            return old + 1

        atomic: Any = make()
        refused = r"^the function returned a coroutine, .*await .* before update\(\)"
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            with pytest.raises(TypeError, match=refused):
                atomic.update(load)
        assert atomic.value == 1 and not warned

    def test_it_stays_in_its_process(
        self, make: Callable[[], AtomicInt | AtomicRef[int]]
    ) -> None:
        atomic = make()
        for copies in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError, match=r"cannot be copied or pickled.* send"):
                copies(atomic)

    def test_a_value_that_is_replaced_is_let_go(
        self, make: Callable[[], AtomicInt | AtomicRef[int]]
    ) -> None:
        atomic, number = make(), 10**15
        before = sys.getrefcount(number)
        for _ in range(100):
            atomic.set(number)
            atomic.compare_and_set(0, number)
            atomic.compare_and_set(number, 1)
            atomic.set(number)
            atomic.update(lambda _: 1)
        assert sys.getrefcount(number) == before
