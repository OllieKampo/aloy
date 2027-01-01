"""ConcurrentMap: a dict's calls, its own two, and what threads may see."""

import asyncio
import contextlib
import copy
import doctest
import pickle
import random
import signal
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator, MutableMapping
from functools import partial
from typing import Any, Self

import pytest
from hypothesis import given
from hypothesis import strategies as st

from aloy.concurrency import ConcurrentMap, _concurrent_map

from .tasks import send_ctrl_c
from .threads import LONG, finish, start, still_waits

type Map = ConcurrentMap[Any, Any]
type Change = Callable[[Map], object]

# Every call that changes a map, here at the key "a".
CHANGES: dict[str, Change] = {
    "set": lambda map: map.__setitem__("a", 5),
    "delete": lambda map: map.__delitem__("a"),
    "pop": lambda map: map.pop("a", None),
    "popitem": lambda map: map.popitem(),
    "setdefault": lambda map: map.setdefault("a", 5),
    "update": lambda map: map.update(a=5),
    "merge": lambda map: map.__ior__({"a": 5}),
    "clear": lambda map: map.clear(),
    "update_value": lambda map: map.update_value("a", lambda _: 5, default=0),
    "get_or_insert": lambda map: map.get_or_insert("a", lambda: 5),
}
# The last two only read a key that has a value.
each_change_to_a_value = pytest.mark.parametrize(
    "name", [name for name in CHANGES if name not in {"setdefault", "get_or_insert"}]
)


class Key(str):
    """The key "a", which calls a function one of the times that it is hashed.

    So it can do at any step of a call what a signal's handler can.
    """

    def __new__(cls, hook: Callable[[], object], after: int) -> Self:
        key = super().__new__(cls, "a")
        key.hook, key.left = hook, after
        return key

    hook: Callable[[], object]
    left: int

    def __hash__(self) -> int:
        self.left -= 1
        if self.left == -1:
            self.hook()
        return hash("a")


@contextlib.contextmanager
def at_work(map: Map, key: object) -> Iterator[threading.Event]:
    """Keep a function at work on a key for the block. Then it adds 100.

    It ends sooner if the event is set.
    """
    inside, leave = threading.Event(), threading.Event()

    def slow(value: int) -> int:
        inside.set()
        assert leave.wait(LONG)
        return value + 100

    threads = start(lambda: map.update_value(key, slow, default=0))
    assert inside.wait(LONG)
    try:
        yield leave
    finally:
        leave.set()
        finish(threads)


def rounds(most: int) -> Iterator[int]:
    """Count to a number, or for a second, since some machines switch slowly."""
    end = time.perf_counter() + 1
    for number in range(most):
        yield number
        if time.perf_counter() > end:
            return


@pytest.fixture
def quick_switches() -> Iterator[None]:
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    yield
    sys.setswitchinterval(before)


def test_the_examples_in_the_methods_run() -> None:
    # Doctest looks for a method's examples only in the module that defines
    # it, and the class names the public module, so pytest misses these.
    finder, runner = doctest.DocTestFinder(), doctest.DocTestRunner()
    for name, method in vars(ConcurrentMap).items():
        for test in finder.find(method, name, globs={"ConcurrentMap": ConcurrentMap}):
            runner.run(test)
    failed, tried = runner.summarize(verbose=False)
    assert failed == 0 and tried >= 10


class TestUpdateValue:
    def test_it_replaces_a_value_and_returns_the_new_one(self) -> None:
        stock: ConcurrentMap[str, int] = ConcurrentMap(tea=3)
        assert stock.update_value("tea", lambda count: count * 2) == 6
        assert stock.update_value("tea", lambda count: count + 1, default=50) == 7
        assert stock.update_value("cake", lambda count: count + 1, default=50) == 51
        assert stock == {"tea": 7, "cake": 51}

    def test_none_is_a_value_and_a_default(self) -> None:
        map: Map = ConcurrentMap(a=None)
        assert map.update_value("a", lambda value: [value]) == [None]
        assert map.update_value("b", lambda value: [value], default=None) == [None]

    def test_a_missing_key_without_a_default_says_what_to_pass(self) -> None:
        map: Map = ConcurrentMap()
        with pytest.raises(KeyError) as caught:
            map.update_value("a", lambda value: value)
        assert caught.value.args == ("a",)
        assert caught.value.__notes__ == [
            "The key is missing. To start from a value, pass default=."
        ]
        assert map == {}

    # Threads that do not look again before they sleep wait in line all the time. A
    # long nap shows a lost wake-up, and with short ones they often lose their turn.
    @pytest.mark.parametrize("nap", [None, 2 * LONG, 1e-4])
    def test_threads_lose_no_change(
        self, nap: float | None, quick_switches: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if nap:
            monkeypatch.setattr(_concurrent_map, "_AWAKE", 0)
            monkeypatch.setattr(_concurrent_map, "_LOOKS", 0)
            monkeypatch.setattr(_concurrent_map, "_NAP", nap)
        map: ConcurrentMap[int, int] = ConcurrentMap()
        added: list[int] = []

        def add() -> None:
            keys, count = random.Random(0), 0
            for _ in rounds(2_000):
                map.update_value(keys.randrange(3), lambda value: value + 1, default=0)
                count += 1
            added.append(count)

        finish(start(*[add] * 8))
        assert len(added) == 8 and sum(map.values()) == sum(added)
        assert not map._busy and not map._lines

    def test_an_error_changes_nothing(self) -> None:
        map: Map = ConcurrentMap(a=1)
        for key in ("a", "b"):
            with pytest.raises(ZeroDivisionError):
                map.update_value(key, lambda value: value // 0, default=1)
        assert map == {"a": 1}
        map["a"] = map["b"] = 2  # and holds up nobody afterwards


class TestGetOrInsert:
    def test_it_makes_only_a_missing_value(self) -> None:
        map: Map = ConcurrentMap(a=None)
        assert map.get_or_insert("a", lambda: 5) is None
        assert map.get_or_insert("b", lambda: 5) == 5
        assert map.get_or_insert("b", lambda: 6) == 5

    def test_a_missing_value_is_made_once(self, quick_switches: None) -> None:
        map: ConcurrentMap[int, object] = ConcurrentMap()
        made: list[object] = []
        got: list[list[object]] = []

        def make() -> object:
            made.append(object())
            return made[-1]

        def ask() -> None:
            got.append([map.get_or_insert(key, make) for key in rounds(2_000)])

        finish(start(*[ask] * 8))
        values = list(map.values())
        assert len(got) == 8 and len(made) == len(values)
        assert all(each == values[: len(each)] for each in got)

    def test_after_an_error_the_next_thread_makes_it(self) -> None:
        map: Map = ConcurrentMap()
        inside, leave = threading.Event(), threading.Event()
        errors, got = [], []

        def fail() -> int:
            inside.set()
            assert leave.wait(LONG)
            raise ConnectionError("refused")

        def first() -> None:
            try:
                map.get_or_insert("a", fail)
            except ConnectionError as error:
                errors.append(error)

        threads = start(first)
        assert inside.wait(LONG)
        threads += start(*[lambda: got.append(map.get_or_insert("a", object))] * 3)
        assert still_waits(threads[-1]) and "a" not in map
        leave.set()
        finish(threads)
        assert len(errors) == 1 and got == [map["a"]] * 3


class TestWhileAFunctionRuns:
    @each_change_to_a_value
    def test_a_change_to_its_key_waits(self, name: str) -> None:
        map: Map = ConcurrentMap(a=1)
        with at_work(map, "a"):
            threads = start(partial(CHANGES[name], map))
            assert still_waits(threads[0])
            assert map == {"a": 1}
        finish(threads)
        assert map == (
            {} if name in {"delete", "pop", "popitem", "clear"} else {"a": 5}
        )

    @pytest.mark.parametrize("name", ["setdefault", "get_or_insert"])
    def test_a_call_that_may_add_its_key_waits(self, name: str) -> None:
        map: Map = ConcurrentMap()
        got: list[object] = []
        with at_work(map, "a"):
            threads = start(lambda: got.append(CHANGES[name](map)))
            assert still_waits(threads[0])
        finish(threads)
        assert got == [100] and map == {"a": 100}

    # clear gets to every key, so to the busy one too.
    @pytest.mark.parametrize("name", [name for name in CHANGES if name != "clear"])
    def test_changes_to_other_keys_go_on(self, name: str) -> None:
        map: Map = ConcurrentMap(slow=1, a=1)
        model: Map = ConcurrentMap(slow=1, a=1)
        with at_work(map, "slow"):
            finish(start(partial(CHANGES[name], map)))
            CHANGES[name](model)
            assert map == model

    def test_reads_go_on(self) -> None:
        map: Map = ConcurrentMap(a=1)

        def read() -> None:
            assert map["a"] == 1 and "a" in map and len(map) == 1
            assert map.get("a") == map.pop("none", 1) == map.setdefault("a", 9) == 1
            assert map.get_or_insert("a", lambda: 9) == 1
            assert list(map) == ["a"] and list(map.values()) == [1]
            assert map.copy() == {"a": 1} and repr(map) == "ConcurrentMap({'a': 1})"

        with at_work(map, "a"), at_work(map, "b"):
            finish(start(read))
        assert map == {"a": 101, "b": 100}

    def test_popitem_takes_the_last_key_of_when_it_is_done(self) -> None:
        map: Map = ConcurrentMap(a=1, b=2)
        got: list[object] = []
        later = contextlib.ExitStack()
        with at_work(map, "b"):
            threads = start(lambda: got.append(map.popitem()))
            assert still_waits(threads[0])
            map["c"] = 3
            later.enter_context(at_work(map, "c"))
        assert still_waits(threads[0])
        later.close()
        finish(threads)
        assert got == [("c", 103)] and map == {"a": 1, "b": 102}

    def test_popitem_takes_each_item_once(self, quick_switches: None) -> None:
        map: Map = ConcurrentMap()
        added: list[list[object]] = [[], []]
        taken: list[list[object]] = [[], []]

        def add(name: int) -> None:
            for number in rounds(20_000):
                map[name, number] = number
                added[name].append(((name, number), number))

        def take(items: list[object]) -> None:
            for _ in rounds(20_000):
                with contextlib.suppress(KeyError):
                    items.append(map.popitem())

        finish(
            start(
                *[partial(add, n) for n in (0, 1)], *[partial(take, t) for t in taken]
            )
        )
        assert sorted([*taken[0], *taken[1], *map.items()]) == sorted(
            added[0] + added[1]
        )

    def test_functions_on_many_keys_run_side_by_side(self) -> None:
        map: Map = ConcurrentMap()
        together = threading.Barrier(4)

        def meet(value: int) -> int:
            together.wait(LONG)  # breaks unless all four are in a function
            return value + 1

        finish(start(*[partial(map.update_value, k, meet, default=0) for k in "abcd"]))
        assert map == dict.fromkeys("abcd", 1)

    @pytest.mark.parametrize("name", ["set", "update_value"])
    def test_a_thread_sleeps_until_its_key_is_free(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # It also looks by itself now and then, which would hide a lost wake-up.
        monkeypatch.setattr(_concurrent_map, "_NAP", 2 * LONG)
        map: Map = ConcurrentMap()
        spent = []

        def wait() -> None:
            before = time.thread_time()
            CHANGES[name](map)
            spent.append(time.thread_time() - before)

        with at_work(map, "b"):
            with at_work(map, "a"):
                threads = start(wait)
                time.sleep(0.3)
                # It goes to sleep later, and its key is not the one that gets free.
                others = start(lambda: map.__setitem__("b", 5))
                assert still_waits(others[0])
            finish(threads)
        finish(others)
        assert spent[0] < 0.02

    def test_threads_get_their_key_in_the_order_that_they_came(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_concurrent_map, "_NAP", 2 * LONG)
        map: Map = ConcurrentMap(a="")
        inside, leave = threading.Event(), threading.Event()

        def first(value: str) -> str:
            inside.set()
            assert leave.wait(LONG)
            return value

        threads = start(lambda: map.update_value("a", first))
        assert inside.wait(LONG)
        for number in range(4):
            threads += start(partial(map.update_value, "a", f"{{}}{number}".format))
            while len(map._lines.get("a", [])) <= number:
                time.sleep(0.001)
        leave.set()
        finish(threads)
        assert map["a"] == "0123"

    def test_a_busy_key_is_shared_with_who_waits(self) -> None:
        map: Map = ConcurrentMap(a=0)
        greedy, served = threading.Event(), threading.Event()
        calls = []

        def work(value: int) -> int:
            time.sleep(0.001)
            greedy.set()
            return value + 1

        def repeat() -> None:
            while not served.is_set() and len(calls) < 5_000:
                calls.append(map.update_value("a", work))

        threads = start(repeat)
        assert greedy.wait(LONG)
        map["a"] = 5
        served.set()
        finish(threads)
        assert len(calls) < 5_000


class TestInsideAFunction:
    @each_change_to_a_value
    @pytest.mark.parametrize("key", ["a", "b"])
    def test_a_change_to_the_map_is_refused(self, name: str, key: str) -> None:
        map: Map = ConcurrentMap(a=1)

        def change(value: int) -> int:
            CHANGES[name](map)
            return value + 1

        refused = "^a function that a ConcurrentMap is running tried to change the map"
        with pytest.raises(RuntimeError, match=refused):
            map.update_value(key, change, default=0)
        with pytest.raises(RuntimeError, match=refused):
            map.get_or_insert("new", partial(change, 0))
        assert map == {"a": 1}
        map.update(a=2, b=2, new=2)  # and holds up nobody afterwards

    def test_a_refused_change_leaves_the_key_to_its_function(self) -> None:
        map: Map = ConcurrentMap(a=1)

        def slow(value: int) -> int:
            with pytest.raises(RuntimeError):
                map.update_value("a", lambda value: value)
            threads.extend(start(lambda: map.__setitem__("a", 5)))
            assert still_waits(threads[0])
            return value + 1

        threads: list[threading.Thread] = []
        assert map.update_value("a", slow) == 2
        finish(threads)
        assert map == {"a": 5}

    def test_reading_the_map_and_changing_another_are_allowed(self) -> None:
        prices, total = ConcurrentMap(tea=3, cake=5), ConcurrentMap(all=0)

        def add_up(_: int) -> int:
            first = prices.get_or_insert("tea", lambda: 0)
            return first + prices["cake"] + prices.setdefault("cake", 0)

        prices.update_value("tea", lambda _: total.update_value("all", add_up))
        assert prices == {"tea": 13, "cake": 5} and total == {"all": 13}

    def test_an_async_function_is_refused(self) -> None:
        async def fetch(*value: int) -> int:
            return 1

        map: Map = ConcurrentMap(a=1)
        refused = r"^the function returned a coroutine, .*asyncio\.create_task"
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            with pytest.raises(TypeError, match=refused):
                map.update_value("a", fetch)
            with pytest.raises(TypeError, match=refused):
                map.get_or_insert("b", fetch)
        assert map == {"a": 1} and not warned


def test_a_finaliser_may_change_the_map_that_drops_its_object() -> None:
    map: Map = ConcurrentMap()

    class Session:
        def __init__(self, name: str) -> None:
            self.name = name

        def __del__(self) -> None:
            map.update_value("ended", lambda names: [*names, self.name], default=[])

    map["a"] = Session("a")
    map["a"] = Session("b")
    map.update_value("a", lambda _: Session("c"))
    del map["a"]
    assert map.copy() == {"ended": ["a", "b", "c"]}


# A signal's handler or a finaliser can run on a map's own thread at any moment. An
# update or a set hashes its key five times, so these try every step.
@pytest.mark.parametrize("after", range(5))
def test_a_change_during_an_update_on_its_thread_counts_or_raises(after: int) -> None:
    map: Map = ConcurrentMap(a=0)
    done = []

    def handle() -> None:
        with contextlib.suppress(RuntimeError):  # while the key is busy
            map.update_value("a", lambda count: count + 1)
            done.append(1)

    key = Key(handle, after)
    map.update_value(key, lambda count: count + 1)
    assert key.left < 0 and map["a"] == 1 + len(done)


@pytest.mark.parametrize("after", range(5))
def test_a_change_during_a_set_on_its_thread_is_let_in(after: int) -> None:
    map: Map = ConcurrentMap(a=0)
    got = []
    key = Key(lambda: got.append(map.update_value("a", lambda count: count + 1)), after)
    map[key] = 5
    assert key.left < 0 and got in ([1], [6])
    assert map["a"] == (5 if got == [1] else 6)
    finish(start(partial(map.__setitem__, "a", 7)))


@pytest.mark.parametrize("name", ["update", "set"])
@pytest.mark.parametrize("after", range(5))
def test_an_interrupt_at_any_step_frees_the_key(name: str, after: int) -> None:
    map: Map = ConcurrentMap(a=0)

    def interrupt() -> None:
        raise KeyboardInterrupt

    key = Key(interrupt, after)
    with pytest.raises(KeyboardInterrupt):
        if name == "set":
            map[key] = 1
        else:
            map.update_value(key, lambda count: count + 1)
    finish(start(partial(map.__setitem__, "a", 5)))
    assert map == {"a": 5}


def test_a_key_that_is_slow_to_compare_holds_up_no_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_concurrent_map, "_NAP", 2 * LONG)
    comparing, go_on = threading.Event(), threading.Event()

    class Slow:
        def __hash__(self) -> int:
            return 1

        def __eq__(self, other: object) -> bool:
            comparing.set()
            return go_on.wait(LONG) and self is other

    map: Map = ConcurrentMap({Slow(): 0, "a": 1})
    key = Slow()
    threads = start(lambda: map.__setitem__(key, 0))
    try:
        assert comparing.wait(LONG)
        # These two can get to the slow key as well.
        for name in sorted(CHANGES.keys() - {"clear", "popitem"}):
            finish(start(partial(CHANGES[name], map)))
        map["a"] = 5
        assert list(map.copy().values()) == [0, 5]
        threads.extend(start(lambda: map.__setitem__(key, 1)))
        assert still_waits(threads[1])
    finally:
        go_on.set()
        finish(threads)
    assert list(map.values()) == [0, 5, 1]


@pytest.mark.parametrize("name", ["set", "delete", "pop", "update", "update_value"])
def test_finalisers_on_two_threads_do_not_wait_for_each_other(name: str) -> None:
    map: Map = ConcurrentMap()
    ready, both = threading.Barrier(2), threading.Barrier(2)

    class Session:
        def __init__(self, partner: str) -> None:
            self.partner = partner

        def __del__(self) -> None:
            both.wait(LONG)  # until the other thread is in one as well
            map.pop(self.partner, None)

    changes: dict[str, Callable[[str], object]] = {
        "set": lambda key: map.__setitem__(key, 5),
        "delete": lambda key: map.__delitem__(key),
        "pop": lambda key: map.pop(key),
        "update": lambda key: map.update({key: 5}),
        "update_value": lambda key: map.update_value(key, lambda _: 5),
    }

    def change(key: str, partner: str) -> None:
        # Without the GIL, the thread that made an object may run its __del__.
        map[key] = Session(partner)
        ready.wait(LONG)
        changes[name](key)

    finish(start(partial(change, "a", "b"), partial(change, "b", "a")))
    assert map == {}


def test_a_handler_in_a_change_does_not_wait_for_a_busy_key() -> None:
    map: Map = ConcurrentMap(a=0, b=0)
    refused = r"^a signal's handler or a __del__ .* queue\.SimpleQueue$"

    def handle() -> None:
        map["c"] = 5
        with pytest.raises(RuntimeError, match=refused):
            map["b"] = 5

    with at_work(map, "b"):
        key = Key(handle, 3)
        map[key] = 1
        assert key.left < 0
    assert map == {"a": 1, "b": 100, "c": 5}


def test_a_handler_in_a_wait_may_change_the_same_key() -> None:
    map: Map = ConcurrentMap(a=0)
    got = []

    def handle(*_: object) -> None:
        got.append(map.update_value("a", lambda value: value + 1))

    before = signal.signal(signal.SIGINT, handle)
    try:
        with at_work(map, "a") as leave:
            threading.Timer(0.1, send_ctrl_c).start()
            threading.Timer(0.3, leave.set).start()
            map["a"] = 5
    finally:
        signal.signal(signal.SIGINT, before)
    assert got == [101] and map == {"a": 5}


def test_a_handler_in_a_wait_may_wait_for_another_change() -> None:
    map: Map = ConcurrentMap(a=0)
    seen = []

    def handle(*_: object) -> None:
        leave.set()
        finish(start(partial(map.__setitem__, "a", 7)))
        seen.append(map["a"])

    before = signal.signal(signal.SIGINT, handle)
    try:
        with at_work(map, "a") as leave:
            threading.Timer(0.1, send_ctrl_c).start()
            map["a"] = 5
    finally:
        signal.signal(signal.SIGINT, before)
    assert seen == [7] and map == {"a": 5}


def test_a_change_within_a_wait_does_not_wait_behind_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_concurrent_map, "_NAP", 2 * LONG)
    map: Map = ConcurrentMap(a=0)
    free, got = threading.Event(), []

    class Again:
        """The key "a", which changes its own value once the key is free."""

        def __hash__(self) -> int:
            if free.is_set():
                free.clear()
                got.append(map.update_value("a", lambda value: value + 1))
            return hash("a")

        def __eq__(self, other: object) -> bool:
            return other == "a"

    with at_work(map, "a"):
        threads = start(lambda: map.__setitem__(Again(), 5))
        assert still_waits(threads[0])
        free.set()
    finish(threads)
    assert got == [101] and map == {"a": 5}


@pytest.mark.parametrize("ends", [False, True])
def test_a_thread_that_does_not_take_its_turn_loses_it(ends: bool) -> None:
    map: Map = ConcurrentMap(a=0)
    away, back = threading.Event(), threading.Event()

    class Away:
        """The key "a", which from a moment on keeps its thread, or raises."""

        def __hash__(self) -> int:
            if away.is_set():
                if ends:
                    raise RuntimeError
                back.wait(2 * LONG)
            return hash("a")

        def __eq__(self, other: object) -> bool:
            return other == "a"

    def change() -> None:
        with contextlib.suppress(RuntimeError):
            map[Away()] = 5
        back.wait(2 * LONG)  # or another thread could get its number

    with at_work(map, "a"):
        threads = start(change)
        assert still_waits(threads[0])
        away.set()
    try:
        finish(start(partial(map.__setitem__, "a", 7)))
        assert map == {"a": 7} and not map._lines
    finally:
        back.set()
        finish(threads)
    assert map == {"a": 7 if ends else 5}


def test_ctrl_c_ends_a_wait_or_a_function_and_frees_the_key() -> None:
    map: Map = ConcurrentMap(a=1)

    def work(_: int) -> int:
        send_ctrl_c()
        time.sleep(LONG)
        return 5

    with at_work(map, "a"), pytest.raises(KeyboardInterrupt):
        threading.Timer(0.1, send_ctrl_c).start()
        map["a"] = 5
    assert map == {"a": 101}
    with pytest.raises(KeyboardInterrupt):
        map.update_value("a", work)
    assert map == {"a": 101}
    finish(start(partial(map.__setitem__, "a", 5)))
    assert map == {"a": 5}


def test_tasks_share_what_a_task_makes() -> None:
    fetched = []

    async def fetch(page: str) -> str:
        fetched.append(page)
        await asyncio.sleep(0)
        return page.upper()

    async def main() -> None:
        pages: ConcurrentMap[str, asyncio.Task[str]] = ConcurrentMap()

        async def show() -> str:
            return await pages.get_or_insert(
                "home", lambda: asyncio.create_task(fetch("home"))
            )

        assert await asyncio.gather(*[show() for _ in range(5)]) == ["HOME"] * 5

    asyncio.run(main())
    assert fetched == ["home"]


class TestAsADict:
    def test_it_can_be_made_as_a_dict_is(self) -> None:
        assert ConcurrentMap() == {}
        assert ConcurrentMap({"a": 1}, b=2) == ConcurrentMap([("a", 1), ("b", 2)])
        assert ConcurrentMap(ConcurrentMap(a=1), a=2) == {"a": 2}
        assert ConcurrentMap.fromkeys("ab") == {"a": None, "b": None}
        assert ConcurrentMap.fromkeys("ab", 1) == {"a": 1, "b": 1}
        with pytest.raises(TypeError, match="not iterable"):
            ConcurrentMap(5)  # type: ignore[call-overload]

    def test_it_does_not_change_with_the_dict_it_was_made_from(self) -> None:
        plain = {"a": 1}
        map = ConcurrentMap(plain)
        plain["a"] = 2
        map.copy()["a"] = 3
        assert map == {"a": 1}

    def test_its_views_follow_the_map(self) -> None:
        map: Map = ConcurrentMap(a=1)
        keys, values, items = map.keys(), map.values(), map.items()
        map["b"] = [2]
        assert list(keys) == ["a", "b"] and keys & {"b", "c"} == {"b"}
        assert list(values) == [1, [2]] and [2] in values and 3 not in values
        assert list(items) == [("a", 1), ("b", [2])] and ("b", [2]) in items
        assert len(keys) == len(values) == len(items) == 2
        assert list(reversed(keys)) == ["b", "a"]
        assert list(reversed(values)) == [[2], 1]
        assert list(reversed(items)) == [("b", [2]), ("a", 1)]
        assert repr(items) == "ItemsView(ConcurrentMap({'a': 1, 'b': [2]}))"

    def test_a_loop_reads_a_snapshot(self) -> None:
        map: Map = ConcurrentMap.fromkeys(range(5), 0)
        for key in map:
            del map[key]
            map[key + 10] = 1
        for key, _ in map.items():
            map[key + 10] = 2
        for number, _ in enumerate(map.values(), 30):
            map[number] = 3
        assert list(map) == [*range(10, 15), *range(20, 25), *range(30, 40)]
        assert list(reversed(map)) == list(map)[::-1]

    def test_a_bulk_change_reaches_every_key(self) -> None:
        map: Map = ConcurrentMap(a=1, b=1)
        map.update({"a": 2, "c": 2}, d=2)
        assert map == {"a": 2, "b": 1, "c": 2, "d": 2}
        map.clear()
        assert map == {}

    def test_merging_returns_a_plain_dict(self) -> None:
        map: Map = ConcurrentMap(a=1, b=2)
        assert type(map | {"b": 3}) is dict and map | {"b": 3} == {"a": 1, "b": 3}
        assert type({"b": 3} | map) is dict and {"b": 3, "c": 4} | map == {
            "b": 2,
            "c": 4,
            "a": 1,
        }
        assert map | ConcurrentMap(c=4) == {"a": 1, "b": 2, "c": 4}
        same = map
        map |= [("c", 3)]
        assert map is same and map == {"a": 1, "b": 2, "c": 3}
        with pytest.raises(TypeError, match="unsupported operand"):
            map | [("c", 3)]
        with pytest.raises(TypeError, match="unsupported operand"):
            [("c", 3)] | map

    def test_it_equals_any_mapping_with_the_same_items(self) -> None:
        map: Map = ConcurrentMap(a=1, b=2)
        assert map == {"b": 2, "a": 1} and ConcurrentMap(b=2, a=1) == map
        assert map != {"a": 1} and map != [("a", 1), ("b", 2)]
        assert map and not ConcurrentMap()
        assert isinstance(map, MutableMapping) and not isinstance(map, dict)
        with pytest.raises(TypeError, match="unhashable"):
            hash(map)

    def test_its_repr_rebuilds_it(self) -> None:
        map: Map = ConcurrentMap({"a": 1, 2: None})
        assert repr(map) == "ConcurrentMap({'a': 1, 2: None})"
        assert eval(repr(map)) == map
        map["self"] = map
        assert repr(map).endswith("'self': ConcurrentMap({...})})")

    @pytest.mark.parametrize("copies", [copy.copy, copy.deepcopy, pickle.dumps])
    def test_it_stays_in_its_process(self, copies: Callable[[object], object]) -> None:
        with pytest.raises(TypeError, match=r"cannot be copied or pickled.*map\.copy"):
            copies(ConcurrentMap(a=1))


keys, numbers = st.integers(0, 4), st.integers(0, 99)
calls = st.one_of(
    st.tuples(st.just("__setitem__"), keys, numbers),
    st.tuples(st.just("__delitem__"), keys),
    st.tuples(st.just("__getitem__"), keys),
    st.tuples(st.sampled_from(["pop", "get"]), keys),
    st.tuples(st.sampled_from(["pop", "get", "setdefault"]), keys, numbers),
    st.tuples(st.sampled_from(["popitem", "clear", "copy"])),
    st.tuples(st.sampled_from(["add", "add_or_fail", "find"]), keys, numbers),
    st.tuples(
        st.sampled_from(["update", "__or__", "__ror__"]), st.dictionaries(keys, numbers)
    ),
)


def answer(holder: Any, name: str, *arguments: Any) -> object:
    """Make a call of a map or a dict. Its own two calls a dict does in steps."""
    try:
        if name not in {"add", "add_or_fail", "find"}:
            return getattr(holder, name)(*arguments)
        key, number = arguments
        if isinstance(holder, dict):
            if name == "find":
                return holder.setdefault(key, number)
            holder[key] = (
                holder[key] if name != "add" else holder.get(key, 0)
            ) + number
            return holder[key]
        if name == "find":
            return holder.get_or_insert(key, lambda: number)
        default = {"default": 0} if name == "add" else {}
        return holder.update_value(key, lambda value: value + number, **default)
    except KeyError as error:
        return type(error)


@given(st.lists(calls))
def test_it_answers_as_a_dict_does(calls: list[tuple[Any, ...]]) -> None:
    map: Map = ConcurrentMap()
    model: dict[int, int] = {}

    for name, *arguments in calls:
        assert answer(map, name, *arguments) == answer(model, name, *arguments)
        assert list(map.items()) == list(model.items())
        assert list(map) == list(model) and len(map) == len(model)
        assert list(reversed(map)) == list(reversed(model))


def test_reads_of_the_whole_map_hold_while_threads_change_it(
    quick_switches: None,
) -> None:
    """Each pair of keys is added and removed in order, so no snapshot has b alone."""
    map: ConcurrentMap[tuple[int, str], int] = ConcurrentMap()
    done = threading.Event()

    def churn(seed: int) -> None:
        while not done.is_set():
            for number in range(20):
                map[number + seed, "a"] = number
                map[number + seed, "b"] = number
            for number in range(20):
                del map[number + seed, "b"]
                map.pop((number + seed, "a"))

    def copies(map: Map) -> Map:
        other: Map = ConcurrentMap(map)
        other.update(map)
        return ConcurrentMap(other | map)

    def read() -> None:
        for _ in rounds(300):
            for snapshot in (map.copy(), dict(map.items()), set(map), copies(map)):
                assert all((n, "a") in snapshot for n, letter in snapshot)
            assert len(list(map.values())) <= 80
            assert map != {0: 0} and repr(map)

    threads = start(partial(churn, 0), partial(churn, 1_000))
    readers = start(read, read)
    try:
        finish(readers)
        assert len(readers) == 2
    finally:
        done.set()
        finish(threads)
