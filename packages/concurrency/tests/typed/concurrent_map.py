"""What a type checker sees of ConcurrentMap. Checked by mypy, never run."""

from collections.abc import ItemsView, Iterator, KeysView, ValuesView
from typing import Any, assert_type

from aloy.concurrency import ConcurrentMap


def a_map_takes_its_types_from_its_items() -> None:
    assert_type(ConcurrentMap({"a": 1}), ConcurrentMap[str, int])
    assert_type(ConcurrentMap([(1, "a")]), ConcurrentMap[int, str])
    assert_type(ConcurrentMap(a=1), ConcurrentMap[str, int])
    assert_type(ConcurrentMap({"a": 1}, b=2), ConcurrentMap[str, int])
    assert_type(ConcurrentMap[str, int](), ConcurrentMap[str, int])
    assert_type(ConcurrentMap.fromkeys("ab", 1), ConcurrentMap[str, int])
    assert_type(ConcurrentMap.fromkeys([1, 2]), ConcurrentMap[int, Any | None])


def its_own_calls_return_a_value(map: ConcurrentMap[str, int]) -> None:
    assert_type(map.update_value("a", lambda value: value + 1), int)
    assert_type(map.update_value("a", lambda value: value + 1, default=0), int)
    assert_type(map.get_or_insert("a", lambda: 1), int)


def the_others_answer_as_a_dict_does(map: ConcurrentMap[str, int]) -> None:
    assert_type(map["a"], int)
    assert_type(map.get("a"), int | None)
    assert_type(map.get("a", None), int | None)
    assert_type(map.get("a", 0), int)
    assert_type(map.get("a", "none"), int | str)
    assert_type(map.pop("a"), int)
    assert_type(map.pop("a", None), int | None)
    assert_type(map.setdefault("a", 1), int)
    assert_type(map.popitem(), tuple[str, int])
    assert_type(iter(map), Iterator[str])
    assert_type(reversed(map), Iterator[str])
    keys: KeysView[str] = map.keys()
    values: ValuesView[int] = map.values()
    items: ItemsView[str, int] = map.items()
    assert_type(keys & {"a"}, set[str])
    assert_type(next(iter(values)), int)
    assert_type(next(iter(items)), tuple[str, int])
    assert_type(reversed(map.keys()), Iterator[str])
    assert_type(reversed(map.values()), Iterator[int])
    assert_type(reversed(map.items()), Iterator[tuple[str, int]])
    assert_type(map.copy(), dict[str, int])
    assert_type(map | {1: "b"}, dict[str | int, int | str])
    assert_type({1: "b"} | map, dict[int | str, str | int])
    map.update({"a": 1}, b=2)
    map |= {"a": 1}
    map |= [("a", 1)]
    assert_type(map, ConcurrentMap[str, int])


async def fetch(*_: int) -> int:
    return 1


def mismatches_are_refused(map: ConcurrentMap[str, int]) -> None:
    map[1] = 1  # type: ignore[index]
    map["a"] = "1"  # type: ignore[assignment]
    map.update_value("a", lambda value: str(value))  # type: ignore[arg-type,return-value]
    map.update_value("a", lambda value: value, 0)  # type: ignore[call-arg]
    map.update_value("a", fetch)  # type: ignore[arg-type]
    map.get_or_insert("a", 1)  # type: ignore[arg-type]
    map.get_or_insert("a", fetch)  # type: ignore[arg-type]
    map |= {"a": "1"}  # type: ignore[arg-type]
