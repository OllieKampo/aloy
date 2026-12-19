"""What a type checker sees of Trie. Checked by mypy, never run.

`just types` runs mypy over this folder in strict mode. Each expected error
is marked with its code, and strict mode fails on a mark that no longer
matches an error, so the refusals are checked as well as the types.
"""

from collections.abc import Hashable, ItemsView, KeysView, MutableMapping, ValuesView
from typing import Any, assert_type

from aloy.structures import Trie


def the_value_type_is_inferred_from_the_items() -> None:
    assert_type(Trie({"plan": 1}), Trie[int])
    assert_type(Trie([("plan", 1.5)]), Trie[float])
    assert_type(Trie(plan="x"), Trie[str])
    assert_type(Trie({"plan": 1}, plot=2), Trie[int])
    assert_type(Trie(Trie({"plan": b"x"})), Trie[bytes])
    assert_type(Trie.fromkeys(["in", "inter"]), Trie[Any | None])
    assert_type(Trie.fromkeys(["in", "inter"], 0), Trie[int])


def an_empty_trie_takes_its_type_from_an_annotation() -> None:
    commands: Trie[int] = Trie()
    commands["plan"] = 1
    assert_type(commands["plan"], int)
    assert_type(commands.with_prefix("p"), list[tuple[str, int]])
    assert_type(commands.with_prefix("p", limit=2), list[tuple[str, int]])
    assert_type(commands.count_prefix("p"), int)
    assert_type(commands.has_prefix("p"), bool)
    assert_type(commands.longest_prefix("plans"), tuple[str, int] | None)
    assert_type(commands.prefixes_of("plans"), list[tuple[str, int]])


def the_bulk_forms_give_one_answer_each(commands: Trie[int]) -> None:
    assert_type(commands.with_prefix_many(["p"]), list[list[tuple[str, int]]])
    assert_type(commands.count_prefix_many(["p"]), list[int])
    assert_type(commands.has_prefix_many(["p"]), list[bool])
    assert_type(commands.longest_prefix_many(["p"]), list[tuple[str, int] | None])
    assert_type(commands.prefixes_of_many(["p"]), list[list[tuple[str, int]]])


def it_has_the_dict_calls(commands: Trie[int]) -> None:
    assert_type(commands.get("plan"), int | None)
    assert_type(commands.get("plan", 0), int)
    assert_type(commands.get("plan", "none"), int | str)
    assert_type(commands.pop("plan"), int)
    assert_type(commands.pop("plan", None), int | None)
    assert_type(commands.popitem(), tuple[str, int])
    assert_type(commands.setdefault("plan", 1), int)
    assert_type(commands.keys(), KeysView[str])
    assert_type(commands.values(), ValuesView[int])
    assert_type(commands.items(), ItemsView[str, int])
    assert_type("plan" in commands, bool)
    assert_type(len(commands), int)
    commands.update({"plot": 2})
    commands.update([("plot", 2)], poll=3)
    commands.update(poll=3)
    del commands["plan"]
    commands.clear()
    for key in commands:
        assert_type(key, str)
    for key, value in commands.items():
        assert_type(key, str)
        assert_type(value, int)


def it_copies_and_merges_as_a_dict_does(commands: Trie[int]) -> None:
    assert_type(commands.copy(), Trie[int])
    assert_type(commands | {"plot": 2}, Trie[int])
    assert_type(commands | {"plot": "x"}, Trie[int | str])
    assert_type({"plot": "x"} | commands, Trie[int | str])
    assert_type(commands | Trie(plot=2), Trie[int])
    commands |= {"plot": 2}
    commands |= [("plot", 2)]
    assert_type(commands, Trie[int])


class Commands(Trie[int]):
    pass


def a_subclass_copies_and_merges_as_itself(commands: Commands) -> None:
    assert_type(commands.copy(), Commands)
    assert_type(commands | {"plot": 2}, Commands)
    assert_type({"plot": 2} | commands, Commands)


def setdefault_without_a_value_needs_optional_values(words: Trie[int | None]) -> None:
    assert_type(words.setdefault("tree"), int | None)


def it_is_a_mutable_mapping(commands: Trie[int]) -> None:
    mapping: MutableMapping[str, int] = commands
    assert_type(mapping, MutableMapping[str, int])
    assert_type(commands == {"plan": 1}, bool)


def hashed(item: Hashable) -> int:
    return hash(item)


def the_refusals(commands: Trie[int]) -> None:
    commands[1] = 1  # type: ignore[index]
    commands["plan"] = "x"  # type: ignore[assignment]
    commands.with_prefix(b"p")  # type: ignore[arg-type]
    commands.with_prefix("p", 2)  # type: ignore[call-arg]
    commands.update({1: 1})  # type: ignore[dict-item]
    commands.setdefault("plan")  # type: ignore[call-arg]
    Trie({1: 1})  # type: ignore[dict-item]
    hashed(commands)  # type: ignore[arg-type]
    commands |= {"plot": "x"}  # type: ignore[dict-item]
    commands | {1: 1}  # type: ignore[dict-item]
