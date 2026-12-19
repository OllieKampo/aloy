"""Trie: the documented behaviour, the errors, the protocols, threads and a
model."""

import copy
import doctest
import gc
import pickle
import threading
import types
import weakref
from collections.abc import ItemsView, KeysView, Mapping, MutableMapping, ValuesView

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aloy.structures import Trie

# The design's worked examples.


def test_the_commands_example_behaves_as_designed() -> None:
    commands = Trie({"plan": 1, "plot": 2, "poll": 3, "polygon": 4, "polyline": 5})
    assert commands.with_prefix("pol") == [("poll", 3), ("polygon", 4), ("polyline", 5)]
    assert commands.with_prefix("pol", limit=2) == [("poll", 3), ("polygon", 4)]
    assert commands.count_prefix("pl") == 2
    assert commands.has_prefix("px") is False


def test_the_codes_example_behaves_as_designed() -> None:
    codes = Trie(
        {"+1": "US/Canada", "+44": "UK", "+441481": "Guernsey", "+49": "Germany"}
    )
    assert codes.longest_prefix("+441481720000") == ("+441481", "Guernsey")
    assert codes.longest_prefix("+442079460000") == ("+44", "UK")
    assert codes.longest_prefix("+999") is None


def test_the_words_example_behaves_as_designed() -> None:
    words = Trie.fromkeys(["in", "inter", "interval", "tree"])
    assert words.prefixes_of("intervaltree") == [
        ("in", None),
        ("inter", None),
        ("interval", None),
    ]
    words["trie"] = None
    del words["tree"]
    assert list(words) == ["in", "inter", "interval", "trie"]


def test_the_examples_in_the_methods_written_in_python_run() -> None:
    # Doctest looks for a method's examples only in the module that defines
    # it, and the class names the public module, so pytest misses these.
    finder, runner = doctest.DocTestFinder(), doctest.DocTestRunner()
    methods = (Trie.fromkeys, Trie.items, Trie.values, Trie.__or__, Trie.__ror__)
    for method in methods:
        for test in finder.find(method, globs={"Trie": Trie}):
            runner.run(test)
    assert runner.summarize(verbose=False) == (0, 5)


# Behaviour.


def test_it_is_a_mutable_mapping_with_the_dict_calls() -> None:
    trie = Trie(plan=1)
    assert isinstance(trie, MutableMapping)
    trie["plot"] = 2
    trie["plan"] = 10
    assert trie["plan"] == 10 and len(trie) == 2 and "plot" in trie
    assert trie.get("plot") == 2 and trie.get("nope") is None
    assert trie.get("nope", 0) == 0
    assert trie.setdefault("poll", 3) == 3 and trie.setdefault("poll", 99) == 3
    assert trie.setdefault("none") is None and trie["none"] is None
    assert trie.pop("none") is None
    assert trie.pop("nope", "gone") == "gone"
    assert trie.pop("nope", None) is None
    trie.update({"b": 1}, c=2)
    trie.update([("d", 3)])
    trie.update(e=4)
    assert list(trie.items()) == [
        ("b", 1),
        ("c", 2),
        ("d", 3),
        ("e", 4),
        ("plan", 10),
        ("plot", 2),
        ("poll", 3),
    ]
    assert trie.popitem() == ("poll", 3)
    del trie["b"]
    trie.clear()
    assert len(trie) == 0 and not trie


def test_keys_values_and_items_are_views_in_key_order() -> None:
    trie = Trie({"b": 2, "a": 1, "c": 3})
    keys, values, items = trie.keys(), trie.values(), trie.items()
    assert isinstance(keys, KeysView) and isinstance(values, ValuesView)
    assert isinstance(items, ItemsView)
    assert list(keys) == ["a", "b", "c"]
    assert list(values) == [1, 2, 3]
    assert list(items) == [("a", 1), ("b", 2), ("c", 3)]
    assert keys & {"a", "z"} == {"a"}
    assert ("a", 1) in items and ("a", 2) not in items and (1, 1) not in items
    assert 2 in values and 4 not in values
    trie["d"] = 4
    assert len(keys) == 4 and list(values)[-1] == 4
    assert list(reversed(trie)) == ["d", "c", "b", "a"]


def test_iteration_is_sorted_by_code_point_as_sorted_sorts_strings() -> None:
    keys = ["b", "a", "", "ab", "Z", "é", "e\u0301", "\U0001f600", "\uffff", "aa"]
    trie = Trie.fromkeys(keys)
    assert list(trie) == sorted(keys)


def test_a_lone_surrogate_is_a_key_and_sorts_by_code_point() -> None:
    keys = ["\ud7ff", "\ud800", "\udfff", "\ue000", "\U00010000", "\ud83d\ude00", "😀"]
    trie = Trie((key, n) for n, key in enumerate(keys))
    assert list(trie) == sorted(keys)
    # Two lone surrogates are not the character they would pair into.
    assert trie["\ud83d\ude00"] == 5 and trie["😀"] == 6
    assert trie.with_prefix("\ud83d") == [("\ud83d\ude00", 5)]
    assert trie.longest_prefix("\ud800!") == ("\ud800", 1)


def test_the_empty_key_and_the_empty_prefix() -> None:
    trie = Trie({"": 0, "a": 1})
    assert trie[""] == 0
    assert trie.with_prefix("") == [("", 0), ("a", 1)]
    assert trie.count_prefix("") == 2 and trie.has_prefix("")
    assert trie.longest_prefix("zzz") == ("", 0)
    assert trie.prefixes_of("ab") == [("", 0), ("a", 1)]
    assert not Trie().has_prefix("")


def test_limit_stops_early() -> None:
    trie = Trie.fromkeys(["pa", "pb", "pc"], 0)
    assert trie.with_prefix("p", limit=0) == []
    assert trie.with_prefix("p", limit=1) == [("pa", 0)]
    assert trie.with_prefix("p", limit=10) == [("pa", 0), ("pb", 0), ("pc", 0)]
    assert trie.with_prefix("p", limit=None) == trie.with_prefix("p")
    assert trie.with_prefix_many(["p", "x"], limit=2) == [[("pa", 0), ("pb", 0)], []]


def test_prefix_questions_stop_inside_a_key() -> None:
    trie = Trie({"interval": 1, "intern": 2})
    assert trie.count_prefix("inte") == 2
    assert trie.count_prefix("interv") == 1
    assert trie.count_prefix("intervals") == 0
    assert trie.with_prefix("interv") == [("interval", 1)]
    assert trie.longest_prefix("interns") == ("intern", 2)
    assert trie.longest_prefix("inter") is None


def test_the_bulk_forms_answer_each_text() -> None:
    trie = Trie({"a": 1, "ab": 2, "b": 3})
    assert trie.with_prefix_many(["a", "c"]) == [[("a", 1), ("ab", 2)], []]
    assert trie.count_prefix_many(["a", "ab", "c"]) == [2, 1, 0]
    assert trie.has_prefix_many(("a", "c")) == [True, False]
    assert trie.longest_prefix_many(iter(["abc", "c"])) == [("ab", 2), None]
    assert trie.prefixes_of_many(["abc", "b"]) == [[("a", 1), ("ab", 2)], [("b", 3)]]
    assert trie.prefixes_of_many([]) == []


def test_results_give_back_the_stored_key_objects() -> None:
    first, second = "".join(["ke", "y"]), "".join(["k", "ey"])
    assert first == second and first is not second
    trie = Trie()
    trie[first] = 1
    trie[second] = 2
    # As in a dict, a key set again keeps its first key object.
    (key,) = trie
    assert key is first and trie[first] == 2
    assert trie.with_prefix("k")[0][0] is first
    assert trie.longest_prefix("keys")[0] is first


class Name(str):
    """A str subclass, which a trie stores as it is."""

    def encode(self, *args, **kwargs):  # type: ignore[override]
        raise AssertionError("the trie reads the characters, not encode()")


def test_a_str_subclass_is_a_key_and_is_given_back() -> None:
    trie = Trie()
    trie[Name("ab\ud800")] = 1
    trie[Name("ab")] = 2
    key = next(iter(trie))
    assert type(key) is Name and key == "ab"
    assert trie["ab\ud800"] == 1


def test_values_are_never_compared_or_hashed() -> None:
    trie = Trie({"a": [1], "b": {"x": 1}})
    trie["a"] = [2]
    assert trie["a"] == [2] and trie.with_prefix("") == [("a", [2]), ("b", {"x": 1})]


def test_update_and_the_constructor_take_a_trie_a_mapping_pairs_and_keywords() -> None:
    class Keyed:
        def keys(self) -> list[str]:
            return ["k"]

        def __getitem__(self, key: str) -> int:
            return 7

    base = Trie(a=1)
    assert Trie(base) == base and Trie(base) is not base
    assert Trie(Keyed()) == {"k": 7}
    assert Trie([["a", 1], ("b", 2)]) == {"a": 1, "b": 2}
    assert Trie({"a": 1}, a=2) == {"a": 2}
    trie = Trie()
    trie.update(base)
    trie.update(trie)
    assert trie == {"a": 1}


def test_a_key_given_twice_in_one_call_takes_its_last_value() -> None:
    assert Trie([("a", 1), ("a", 2)]) == {"a": 2}


def test_popitem_takes_the_last_key_in_order() -> None:
    trie = Trie({"b": 2, "c": 3, "ab": 1})
    assert [trie.popitem() for _ in range(3)] == [("c", 3), ("b", 2), ("ab", 1)]


# Errors.


@pytest.mark.parametrize(
    ("key", "fix"),
    [
        (1, r"convert it with str\(key\) first"),
        (b"ab", r"decode it first, as key\.decode\(\)"),
        (None, "convert it with str"),
    ],
)
def test_setting_a_key_that_is_not_a_str_is_refused_with_a_fix(
    key: object, fix: str
) -> None:
    trie = Trie()
    with pytest.raises(
        TypeError, match=rf"a Trie key must be a str, but got .*; {fix}"
    ):
        trie[key] = 1  # type: ignore[index]
    with pytest.raises(TypeError, match="a Trie key must be a str"):
        trie.setdefault(key)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="a Trie key must be a str"):
        Trie.fromkeys([key])  # type: ignore[list-item]
    assert len(trie) == 0


def test_looking_up_a_key_that_is_not_a_str_finds_nothing() -> None:
    trie = Trie(a=1)
    assert 1 not in trie and [1] not in trie
    assert trie.get(1) is None and trie.get(1, "x") == "x"  # type: ignore[call-overload]
    assert trie.pop(1, "x") == "x"  # type: ignore[call-overload]
    with pytest.raises(
        KeyError, match=r"1 \(int\) is not in the trie, whose keys are all str"
    ):
        trie[1]  # type: ignore[index]
    with pytest.raises(KeyError, match="whose keys are all str"):
        del trie[b"a"]  # type: ignore[arg-type]


def test_a_missing_key_raises_key_error_with_a_fix() -> None:
    trie = Trie(a=1)
    with pytest.raises(
        KeyError,
        match=(
            r"'b' \(str\) is not in the trie; check `key in trie` first, "
            r"or use trie\.get"
        ),
    ):
        trie["b"]
    with pytest.raises(
        KeyError, match=r"'b' \(str\) is not in the trie; .*trie\.pop\(key, None\)"
    ):
        del trie["b"]
    with pytest.raises(KeyError, match=r"pass a default, as trie\.pop\(key, None\)"):
        trie.pop("b")
    with pytest.raises(
        KeyError, match=r"popitem from an empty Trie.*check `if trie:` first"
    ):
        Trie().popitem()
    assert trie == {"a": 1}


@pytest.mark.parametrize(
    "call",
    ["with_prefix", "count_prefix", "has_prefix", "longest_prefix", "prefixes_of"],
)
def test_a_query_refuses_anything_but_a_str(call: str) -> None:
    trie = Trie(a=1)
    with pytest.raises(
        TypeError, match=rf"{call} takes a str as .*, but got 1 \(int\)"
    ):
        getattr(trie, call)(1)
    with pytest.raises(TypeError, match=r"decode it first, as text\.decode\(\)"):
        getattr(trie, call)(b"a")


@pytest.mark.parametrize(
    ("call", "single"),
    [
        ("with_prefix_many", "with_prefix"),
        ("count_prefix_many", "count_prefix"),
        ("has_prefix_many", "has_prefix"),
        ("longest_prefix_many", "longest_prefix"),
        ("prefixes_of_many", "prefixes_of"),
    ],
)
def test_a_bulk_query_given_one_str_is_shown_the_single_call(
    call: str, single: str
) -> None:
    trie = Trie(a=1)
    with pytest.raises(
        TypeError,
        match=(
            rf"{call} takes an iterable of texts, but got the str 'pol' \(str\), "
            r"which it would read one character at a time; "
            rf"for one text, call {single}\('pol'\)"
        ),
    ):
        getattr(trie, call)("pol")
    with pytest.raises(
        TypeError,
        match=(
            rf"{call} takes an iterable of texts, but got the bytes b'pol' \(bytes\), "
            r"which it would read one int at a time; "
            rf"for one text, call {single}\(b'pol'\.decode\(\)\)"
        ),
    ):
        getattr(trie, call)(b"pol")
    with pytest.raises(TypeError, match=rf"{call} takes an iterable of str, but got 5"):
        getattr(trie, call)(5)
    with pytest.raises(TypeError, match=rf"in element 1 of {call}, {call} takes a str"):
        getattr(trie, call)(["a", 2])


def test_fromkeys_given_one_str_is_shown_how_to_pass_it() -> None:
    with pytest.raises(
        TypeError, match=r"for one key, call Trie\.fromkeys\(\['abc'\]\)"
    ):
        Trie.fromkeys("abc")
    with pytest.raises(
        TypeError,
        match=(
            r"got the bytes b'ab' \(bytes\), .*; "
            r"for one key, call Trie\.fromkeys\(\[b'ab'\.decode\(\)\]\)"
        ),
    ):
        Trie.fromkeys(b"ab")


def test_bulk_writes_name_what_they_refuse_and_change_nothing() -> None:
    trie = Trie(a=1)
    with pytest.raises(
        TypeError,
        match=r"update takes \(key, value\) pairs, but element 1 is 'b' \(str\)",
    ):
        trie.update([("x", 1), "b"])
    with pytest.raises(
        TypeError, match=r"in element 1 of update, a Trie key must be a str"
    ):
        trie.update([("x", 1), (2, 2)])
    with pytest.raises(
        TypeError, match=r"in update, a Trie key must be a str, but got 2 \(int\)"
    ):
        trie.update({"x": 1, 2: 2})
    with pytest.raises(
        TypeError, match=r"update takes a mapping or an iterable .* got 5 \(int\)"
    ):
        trie.update(5)  # type: ignore[call-overload]
    with pytest.raises(
        TypeError,
        match=r"got the str 'ab' \(str\), .*; for one key, set trie\['ab'\] = value",
    ):
        trie.update("ab")  # type: ignore[call-overload]
    with pytest.raises(TypeError, match=r"got the bytes b'ab' \(bytes\), .* one int"):
        trie.update(b"ab")  # type: ignore[call-overload]
    with pytest.raises(
        TypeError, match=r"Trie takes \(key, value\) pairs, but element 0"
    ):
        Trie([("a", 1, 2)])
    assert trie == {"a": 1}


def test_one_pair_passed_alone_is_shown_how_to_set_it() -> None:
    with pytest.raises(
        TypeError,
        match=r"element 0 is 'plan' \(str\); for one key, set trie\['plan'\] = 1",
    ):
        Trie().update(("plan", 1))  # type: ignore[arg-type]


@pytest.mark.parametrize("items", [[1, 2], (None, 1), (b"plan", 1)])
def test_a_pair_whose_key_is_not_a_str_is_not_shown_as_one_to_set(
    items: object,
) -> None:
    with pytest.raises(TypeError, match=r"make each pair a tuple") as error:
        Trie(items)  # type: ignore[call-overload]
    assert "trie[" not in str(error.value)


def test_a_limit_too_large_for_a_machine_word_returns_everything() -> None:
    trie = Trie(a=1, ab=2)
    assert trie.with_prefix("a", limit=10**30) == [("a", 1), ("ab", 2)]
    assert trie.with_prefix_many(["a"], limit=10**30) == [[("a", 1), ("ab", 2)]]
    with pytest.raises(ValueError, match=r"limit must be 0 or more, but got -1000"):
        trie.with_prefix("a", limit=-(10**30))


@pytest.mark.parametrize(
    ("limit", "error", "message"),
    [
        (-1, ValueError, r"with_prefix's limit must be 0 or more, but got -1"),
        (1.5, TypeError, r"with_prefix's limit must be an int or None, but got 1\.5"),
        ("2", TypeError, r"limit must be an int or None, but got '2' \(str\)"),
    ],
)
def test_a_bad_limit_is_refused_with_a_fix(
    limit: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        Trie().with_prefix("a", limit=limit)  # type: ignore[arg-type]
    with pytest.raises(error, match=message.replace("with_prefix", "with_prefix_many")):
        Trie().with_prefix_many(["a"], limit=limit)  # type: ignore[arg-type]


def test_a_failing_iterable_changes_nothing() -> None:
    def pairs():
        yield ("x", 1)
        raise ArithmeticError("boom")

    trie = Trie(a=1)
    with pytest.raises(ArithmeticError, match="boom"):
        trie.update(pairs())
    assert trie == {"a": 1}


# What runs while the trie is locked.


def test_a_removed_value_may_use_the_trie_as_it_goes() -> None:
    trie: Trie[object] = Trie()
    seen: list[int] = []

    class Noted:
        def __del__(self) -> None:
            seen.append(len(trie))

    trie["a"] = Noted()
    trie["b"] = Noted()
    trie["c"] = Noted()
    trie["d"] = Noted()
    # Each call drops what it let go after unlocking, so these do not wait
    # forever for the lock the call holds.
    del trie["a"]
    trie["b"] = None
    trie.pop("c")
    trie.clear()
    gc.collect()
    assert seen == [3, 3, 2, 0]


# Protocols.


def test_equality_is_a_mappings() -> None:
    trie = Trie({"a": 1, "b": 2})
    assert trie == {"b": 2, "a": 1} and trie == {"a": 1, "b": 2}
    assert trie == Trie(trie) and trie != Trie(a=1)
    assert trie != {"a": 1, "b": 3} and trie != [("a", 1), ("b", 2)]
    assert isinstance(trie, Mapping)


def test_it_cannot_be_hashed() -> None:
    with pytest.raises(TypeError, match="unhashable"):
        hash(Trie())


def test_the_repr_rebuilds_the_trie() -> None:
    trie = Trie({"b": [1], "a": "x", "\ud800": None})
    assert repr(trie) == "Trie({'a': 'x', 'b': [1], '\\ud800': None})"
    assert eval(repr(trie)) == trie
    assert repr(Trie()) == "Trie()"


def test_a_value_that_prints_its_trie_shows_it_as_an_ellipsis() -> None:
    trie: Trie[object] = Trie()
    trie["self"] = trie
    assert repr(trie) == "Trie({'self': ...})"


class Commands(Trie[int]):
    __slots__ = ()


def test_a_subclass_prints_and_rebuilds_as_itself() -> None:
    commands = Commands(plan=1)
    assert repr(commands) == "Commands({'plan': 1})"
    assert type(pickle.loads(pickle.dumps(commands))) is Commands
    assert type(Commands.fromkeys(["a"])) is Commands
    assert type(copy.copy(commands)) is Commands
    assert type(commands.copy()) is Commands
    assert type(commands | {"a": 1}) is Commands
    assert type({"a": 1} | commands) is Commands


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_it_pickles_under_every_protocol(protocol: int) -> None:
    trie = Trie({"b": 2, "a": [1], "\ud800": None})
    copied = pickle.loads(pickle.dumps(trie, protocol=protocol))
    assert copied == trie and list(copied) == list(trie)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_a_pickle_names_the_public_class_not_the_compiled_one(protocol: int) -> None:
    data = pickle.dumps(Trie(a=1), protocol=protocol)
    assert b"aloy.structures" in data and b"_core" not in data


def test_a_copy_is_independent() -> None:
    trie = Trie(a=1)
    copied = copy.copy(trie)
    copied["b"] = 2
    assert trie == {"a": 1} and copied == {"a": 1, "b": 2}


def test_the_copy_method_is_an_independent_shallow_copy() -> None:
    first = "".join(["ke", "y"])
    trie = Trie({first: [1]})
    copied = trie.copy()
    assert next(iter(copied)) is first and copied["key"] is trie["key"]
    copied["z"] = 2
    assert trie == {"key": [1]} and copied == {"key": [1], "z": 2}


def test_or_merges_as_a_dict_does_and_changes_neither_side() -> None:
    trie = Trie(a=1, b=2)
    other = {"b": 3, "c": 4}
    assert trie | other == {"a": 1, "b": 3, "c": 4}
    assert other | trie == {"a": 1, "b": 2, "c": 4}
    assert type(other | trie) is Trie
    assert trie | Trie(c=5) == {"a": 1, "b": 2, "c": 5}
    assert trie | types.MappingProxyType({"c": 6}) == {"a": 1, "b": 2, "c": 6}
    assert trie == {"a": 1, "b": 2} and other == {"b": 3, "c": 4}


def test_or_keeps_the_left_sides_key_objects() -> None:
    first, second = "".join(["ke", "y"]), "".join(["k", "ey"])
    merged = Trie({first: 1}) | {second: 2}
    assert next(iter(merged)) is first and merged[first] == 2
    merged = {first: 1} | Trie({second: 2})
    assert next(iter(merged)) is first and merged[first] == 2


def test_or_takes_only_mappings_as_a_dict_does() -> None:
    trie = Trie(a=1)
    with pytest.raises(TypeError, match=r"unsupported operand type\(s\) for \|"):
        trie | [("b", 2)]  # type: ignore[operator]
    with pytest.raises(TypeError, match=r"unsupported operand type\(s\) for \|"):
        [("b", 2)] | trie  # type: ignore[operator]
    with pytest.raises(
        TypeError, match=r"in `\|`, a Trie key must be a str, but got 1 \(int\)"
    ):
        trie | {1: 2}  # type: ignore[dict-item]
    with pytest.raises(TypeError, match=r"in `\|`, a Trie key must be a str"):
        {1: 2} | trie  # type: ignore[operator]
    assert trie == {"a": 1}


def test_or_equals_updates_in_place_from_a_mapping_or_pairs() -> None:
    trie = Trie(a=1)
    same = trie
    trie |= {"b": 2}
    trie |= [("c", 3)]
    trie |= Trie(d=4)
    assert trie is same and trie == {"a": 1, "b": 2, "c": 3, "d": 4}


def test_or_equals_names_itself_in_what_it_refuses_and_changes_nothing() -> None:
    trie = Trie(a=1)
    with pytest.raises(
        TypeError, match=r"in element 1 of `\|=`, a Trie key must be a str"
    ):
        trie |= [("x", 1), (2, 2)]  # type: ignore[list-item]
    with pytest.raises(TypeError, match=r"`\|=` takes a mapping or an iterable"):
        trie |= 5  # type: ignore[call-overload]
    with pytest.raises(
        TypeError, match=r"`\|=` takes .* element 0 is 'plan' \(str\); for one key"
    ):
        trie |= ("plan", 1)  # type: ignore[call-overload]
    assert trie == {"a": 1}


def test_copy_shares_the_values_and_deepcopy_copies_them() -> None:
    trie = Trie(a=[1])
    assert copy.copy(trie)["a"] is trie["a"]
    deep = copy.deepcopy(trie)
    assert deep["a"] == [1] and deep["a"] is not trie["a"]


def test_deepcopy_keeps_a_values_link_to_its_trie() -> None:
    trie: Trie[object] = Trie()
    trie["self"] = trie
    deep = copy.deepcopy(trie)
    assert deep["self"] is deep


class Node:
    trie: object = None


def test_a_cycle_through_a_trie_is_collected() -> None:
    trie: Trie[Node] = Trie()
    node = Node()
    node.trie = trie
    trie["n"] = node
    alive = weakref.ref(node)
    del trie, node
    gc.collect()
    assert alive() is None


def test_a_cycle_through_a_key_is_collected() -> None:
    class Key(str):
        pass

    trie: Trie[int] = Trie()
    key = Key("k")
    key.trie = trie  # type: ignore[attr-defined]
    trie[key] = 1
    alive = weakref.ref(key)
    del trie, key
    gc.collect()
    assert alive() is None


def test_it_can_be_parametrised_for_type_checkers() -> None:
    alias = Trie[int]
    assert alias.__origin__ is Trie
    assert alias.__args__ == (int,)
    assert alias().__class__ is Trie


# Threads: on free-threaded builds these run truly in parallel.


def run_threads(count: int, work) -> None:
    start = threading.Barrier(count)

    def run(index: int) -> None:
        start.wait()
        work(index)

    workers = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()


def test_threads_sharing_a_trie_lose_no_key() -> None:
    trie: Trie[int] = Trie()
    threads, size = 8, 2_000

    def work(index: int) -> None:
        for n in range(size):
            key = f"{index}/{n}"
            trie[key] = n
            if n % 50 == 0:
                assert trie.longest_prefix(key + "!") == (key, n)
                del trie[key]
                trie[key] = n

    run_threads(threads, work)
    assert len(trie) == threads * size
    assert all(trie.count_prefix(f"{index}/") == size for index in range(threads))


def test_threads_racing_to_set_a_default_set_each_key_once() -> None:
    trie: Trie[int] = Trie()
    threads, keys = 8, 500
    winners: list[list[int]] = [[] for _ in range(keys)]

    def work(index: int) -> None:
        for n in range(keys):
            winners[n].append(trie.setdefault(f"k{n}", index))

    run_threads(threads, work)
    assert len(trie) == keys
    assert all(len(set(seen)) == 1 for seen in winners)


def test_threads_loading_and_asking_in_large_batches_lose_nothing() -> None:
    # Batches this large do their Rust work with the interpreter released.
    trie: Trie[int] = Trie()
    threads, batch = 4, 12_000

    def work(index: int) -> None:
        keys = [f"{index}/{n}/" for n in range(batch)]
        trie.update((key, n) for n, key in enumerate(keys))
        assert trie.count_prefix_many(keys) == [1] * batch
        found = trie.longest_prefix_many(key + "!" for key in keys)
        assert found == [(key, n) for n, key in enumerate(keys)]
        assert all(trie.has_prefix_many(keys))

    run_threads(threads, work)
    assert len(trie) == threads * batch


def test_a_copy_taken_while_another_thread_loads_holds_whole_batches() -> None:
    # Batches this large load with the interpreter released, so copies are
    # taken between and during loads on GIL builds too.
    trie: Trie[int] = Trie()
    batches, batch = 5, 10_000
    sizes: list[int] = []

    def load() -> None:
        for b in range(batches):
            trie.update((f"{b}/{n}", n) for n in range(batch))

    loader = threading.Thread(target=load)
    loader.start()
    while loader.is_alive():
        sizes.append(len(Trie(trie)))
    loader.join()
    assert all(size % batch == 0 for size in sizes)
    assert Trie(trie) == trie


# Against a plain model.

# Few characters, so that keys often prefix one another: a two-byte
# character, a four-byte one and a lone surrogate among them.
keys = st.text(alphabet=["a", "b", "é", "\U0001f600", "\ud800"], max_size=4)
texts = st.text(alphabet=["a", "b", "é", "\U0001f600", "\ud800"], max_size=7)
# A list among the values: they need not be hashable.
values = st.sampled_from([0, 1, ["c"]])
limits = st.one_of(st.none(), st.integers(0, 3))
operations = st.lists(
    st.one_of(
        st.tuples(st.just("set"), keys, values),
        st.tuples(st.just("update"), st.lists(st.tuples(keys, values), max_size=4)),
        st.tuples(st.just("setdefault"), keys, values),
        st.tuples(st.just("delete"), keys),
        st.tuples(st.just("pop"), keys),
        st.tuples(st.just("get"), keys),
        st.tuples(st.just("with_prefix"), keys, limits),
        st.tuples(st.just("with_prefix_many"), st.lists(keys, max_size=3), limits),
        st.tuples(st.just("count_prefix"), keys),
        st.tuples(st.just("count_prefix_many"), st.lists(keys, max_size=3)),
        st.tuples(st.just("has_prefix_many"), st.lists(keys, max_size=3)),
        st.tuples(st.just("longest_prefix"), texts),
        st.tuples(st.just("longest_prefix_many"), st.lists(texts, max_size=3)),
        st.tuples(st.just("prefixes_of"), texts),
        st.tuples(st.just("prefixes_of_many"), st.lists(texts, max_size=3)),
        st.tuples(st.just("popitem")),
        st.tuples(st.just("clear")),
        st.tuples(st.just("|="), st.dictionaries(keys, values, max_size=4)),
        st.tuples(st.just("|"), st.dictionaries(keys, values, max_size=4)),
        st.tuples(st.just("copy")),
    ),
    min_size=10,
    max_size=60,
)


def under(model: dict, prefix: str, limit: int | None = None) -> list[tuple]:
    found = [(key, model[key]) for key in sorted(model) if key.startswith(prefix)]
    return found[:limit]


def starting(model: dict, text: str) -> list[tuple]:
    return [(key, model[key]) for key in sorted(model) if text.startswith(key)]


@settings(derandomize=True, max_examples=300, deadline=None)
@given(steps=operations)
def test_matches_a_plain_model(steps) -> None:
    trie: Trie[object] = Trie()
    model: dict[str, object] = {}
    for step in steps:
        kind = step[0]
        if kind == "set":
            trie[step[1]] = step[2]
            model[step[1]] = step[2]
        elif kind == "update":
            trie.update(step[1])
            model.update(step[1])
        elif kind == "setdefault":
            assert trie.setdefault(step[1], step[2]) == model.setdefault(
                step[1], step[2]
            )
        elif kind == "delete":
            if step[1] in model:
                del trie[step[1]]
                del model[step[1]]
            else:
                with pytest.raises(KeyError, match="is not in the trie"):
                    del trie[step[1]]
        elif kind == "pop":
            assert trie.pop(step[1], "missing") == model.pop(step[1], "missing")
        elif kind == "get":
            assert trie.get(step[1], "missing") == model.get(step[1], "missing")
            assert (step[1] in trie) == (step[1] in model)
        elif kind == "with_prefix":
            assert trie.with_prefix(step[1], limit=step[2]) == under(model, *step[1:])
        elif kind == "with_prefix_many":
            expected = [under(model, prefix, step[2]) for prefix in step[1]]
            assert trie.with_prefix_many(step[1], limit=step[2]) == expected
        elif kind == "count_prefix":
            assert trie.count_prefix(step[1]) == len(under(model, step[1]))
            assert trie.has_prefix(step[1]) == bool(under(model, step[1]))
        elif kind == "count_prefix_many":
            expected = [len(under(model, prefix)) for prefix in step[1]]
            assert trie.count_prefix_many(step[1]) == expected
        elif kind == "has_prefix_many":
            expected = [bool(under(model, prefix)) for prefix in step[1]]
            assert trie.has_prefix_many(step[1]) == expected
        elif kind == "longest_prefix":
            found = starting(model, step[1])
            assert trie.longest_prefix(step[1]) == (found[-1] if found else None)
        elif kind == "longest_prefix_many":
            expected = [(starting(model, t) or [None])[-1] for t in step[1]]
            assert trie.longest_prefix_many(step[1]) == expected
        elif kind == "prefixes_of":
            assert trie.prefixes_of(step[1]) == starting(model, step[1])
        elif kind == "prefixes_of_many":
            expected = [starting(model, text) for text in step[1]]
            assert trie.prefixes_of_many(step[1]) == expected
        elif kind == "popitem":
            if model:
                last = max(model)
                assert trie.popitem() == (last, model.pop(last))
            else:
                with pytest.raises(KeyError, match="empty Trie"):
                    trie.popitem()
        elif kind == "clear":
            trie.clear()
            model.clear()
        elif kind == "|=":
            trie |= step[1]
            model |= step[1]
        elif kind == "|":
            for merged, expected in (
                (trie | step[1], model | step[1]),
                (step[1] | trie, step[1] | model),
            ):
                assert merged == expected and list(merged) == sorted(expected)
        elif kind == "copy":
            trie = trie.copy()
        assert len(trie) == len(model)
        assert list(trie) == sorted(model)
    # Loading the items rebuilds a trie equal to this one, and to the model.
    assert Trie(model) == trie == model
