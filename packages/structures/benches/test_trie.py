"""Trie against pygtrie, on autocomplete, routing and word-splitting workloads.

    just bench structures

Each workload is built once from a fixed seed and run on every
implementation, which must give the same answer before it is timed. Every
implementation adds its keys one call at a time and asks one question per
call, written the way that library's own documentation would have a user
write it, with the work inlined rather than behind helper functions.

- autocomplete: words made of syllables are loaded, then typed one
  character at a time, and each keystroke asks for the first ten words, in
  order, under what is typed. One typed word in twenty is new: it is added
  once typed, and the oldest word is removed.
- routing: digit codes of two to seven digits, half of them extending
  another, as area codes extend a country's, then the longest code that
  starts each of four twelve-digit numbers per code.
- splitting: texts of two or three words run together, as in hashtags or
  compound names, and the number of ways each splits into known words,
  from the words that start each of its suffixes.

The gate is twice the speed of pygtrie, the general-purpose rival, written
in pure Python. Reported whatever they show: aloy's bulk calls; datrie,
which needs its alphabet up front and publishes no wheels, so it is raced
only where it builds, and never on Windows; and the standard library's
idiom, a sorted list searched with bisect for prefixes and a dict asked
about each length of a text for the keys that start it.
"""

from __future__ import annotations

import bisect
import functools
import itertools
import random
import string
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from aloy.structures import Trie

SIZES = [1_000, 100_000]
SHOWN = 10

ONSETS = [
    "b",
    "c",
    "d",
    "f",
    "g",
    "h",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "w",
    "br",
    "ch",
    "pl",
    "st",
    "tr",
    "sh",
]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ou"]
CODAS = ["", "", "", "n", "r", "s", "t", "ng"]


@dataclass(frozen=True)
class Workload:
    """Keys to load, questions to ask, and the answer every rival must give."""

    keys: list[str]
    queries: list[Any]
    answer: Any


def words(rng: random.Random, count: int) -> list[str]:
    """Distinct words of one to four syllables."""
    seen: set[str] = set()
    found = []
    while len(found) < count:
        word = "".join(
            rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS)
            for _ in range(rng.randint(1, 4))
        )
        if word not in seen:
            seen.add(word)
            found.append(word)
    return found


# The answers come from plain models built on sorted lists and sets, so
# that no library under test decides what is right.


@functools.cache
def autocomplete(size: int) -> Workload:
    """size words, and size // 4 words typed, one in twenty of them new."""
    rng = random.Random(size)
    every = words(rng, size + size // 20)
    old, new = every[:size], iter(every[size:])
    typed = []
    for n in range(size // 4):
        word = next(new, None) if n % 20 == 0 else None
        typed.append((word, True) if word else (rng.choice(old), False))
    held = sorted(old)
    oldest = iter(old)
    shown = []
    for word, is_new in typed:
        for end in range(1, len(word) + 1):
            prefix = word[:end]
            start = bisect.bisect_left(held, prefix)
            following = held[start : start + SHOWN]
            shown.append([key for key in following if key.startswith(prefix)])
        if is_new:
            bisect.insort(held, word)
            held.remove(next(oldest))
    return Workload(old, typed, shown)


@functools.cache
def routing(size: int) -> Workload:
    """size codes, and four twelve-digit numbers per code."""
    rng = random.Random(size + 1)
    seen: set[str] = set()
    codes: list[str] = []
    while len(codes) < size:
        if not codes or rng.random() < 0.5:
            code = "".join(rng.choices(string.digits, k=rng.randint(2, 4)))
        else:
            extra = "".join(rng.choices(string.digits, k=rng.randint(1, 3)))
            code = (rng.choice(codes) + extra)[:7]
        if code not in seen:
            seen.add(code)
            codes.append(code)
    numbers = []
    for _ in range(4 * size):
        code = rng.choice(codes)
        numbers.append(code + "".join(rng.choices(string.digits, k=12 - len(code))))
    answer = [
        next((number[:n] for n in range(7, 1, -1) if number[:n] in seen), None)
        for number in numbers
    ]
    return Workload(codes, numbers, answer)


@functools.cache
def splitting(size: int) -> Workload:
    """size words, and size // 2 texts of two or three of them run together."""
    rng = random.Random(size + 2)
    known = words(rng, size)
    texts = ["".join(rng.choices(known, k=rng.randint(2, 3))) for _ in range(size // 2)]
    vocabulary = set(known)
    answer = []
    for text in texts:
        ways = [0] * len(text) + [1]
        for start in range(len(text) - 1, -1, -1):
            ways[start] = sum(
                ways[end]
                for end in range(start + 1, len(text) + 1)
                if text[start:end] in vocabulary
            )
        answer.append(ways[0])
    return Workload(known, texts, answer)


# autocomplete: the words shown at each keystroke.


def autocomplete_aloy(work: Workload) -> list[list[str]]:
    trie = Trie()
    for n, word in enumerate(work.keys):
        trie[word] = n
    oldest = iter(work.keys)
    shown = []
    for word, is_new in work.queries:
        for end in range(1, len(word) + 1):
            found = trie.with_prefix(word[:end], limit=SHOWN)
            shown.append([key for key, _ in found])
        if is_new:
            trie[word] = -1
            del trie[next(oldest)]
    return shown


def autocomplete_aloy_bulk(work: Workload) -> list[list[str]]:
    trie = Trie(zip(work.keys, itertools.count()))
    oldest = iter(work.keys)
    shown = []
    for word, is_new in work.queries:
        typed = [word[:end] for end in range(1, len(word) + 1)]
        for found in trie.with_prefix_many(typed, limit=SHOWN):
            shown.append([key for key, _ in found])
        if is_new:
            trie[word] = -1
            del trie[next(oldest)]
    return shown


def autocomplete_pygtrie(work: Workload) -> list[list[str]]:
    import pygtrie

    trie = pygtrie.CharTrie()
    trie.enable_sorting(True)
    for n, word in enumerate(work.keys):
        trie[word] = n
    oldest = iter(work.keys)
    shown = []
    for word, is_new in work.queries:
        for end in range(1, len(word) + 1):
            prefix = word[:end]
            # iterkeys raises KeyError for a prefix with no keys under it.
            if trie.has_subtrie(prefix) or prefix in trie:
                shown.append(list(itertools.islice(trie.iterkeys(prefix), SHOWN)))
            else:
                shown.append([])
        if is_new:
            trie[word] = -1
            del trie[next(oldest)]
    return shown


def autocomplete_datrie(work: Workload) -> list[list[str]]:
    import datrie

    trie = datrie.Trie(string.ascii_lowercase)
    for n, word in enumerate(work.keys):
        trie[word] = n
    oldest = iter(work.keys)
    shown = []
    for word, is_new in work.queries:
        for end in range(1, len(word) + 1):
            # keys(prefix) lists every key under the prefix before any can
            # be dropped, so the first ten are read with its iterator.
            prefix = word[:end]
            found = []
            state = datrie.State(trie)
            if state.walk(prefix):
                keys = datrie.Iterator(state)
                while len(found) < SHOWN and keys.next():
                    found.append(prefix + keys.key())
            shown.append(found)
        if is_new:
            trie[word] = -1
            del trie[next(oldest)]
    return shown


def autocomplete_idiom(work: Workload) -> list[list[str]]:
    held = sorted(work.keys)
    values = dict(zip(work.keys, itertools.count()))
    oldest = iter(work.keys)
    shown = []
    for word, is_new in work.queries:
        for end in range(1, len(word) + 1):
            prefix = word[:end]
            found = []
            index = bisect.bisect_left(held, prefix)
            while index < len(held) and len(found) < SHOWN:
                key = held[index]
                if not key.startswith(prefix):
                    break
                found.append(key)
                index += 1
            shown.append(found)
        if is_new:
            bisect.insort(held, word)
            values[word] = -1
            gone = next(oldest)
            del held[bisect.bisect_left(held, gone)]
            del values[gone]
    return shown


# routing: the code that matches each number.


def routing_aloy(work: Workload) -> list[str | None]:
    trie = Trie()
    for n, code in enumerate(work.keys):
        trie[code] = n
    found = []
    for number in work.queries:
        match = trie.longest_prefix(number)
        found.append(match[0] if match else None)
    return found


def routing_aloy_bulk(work: Workload) -> list[str | None]:
    trie = Trie(zip(work.keys, itertools.count()))
    return [
        match[0] if match else None for match in trie.longest_prefix_many(work.queries)
    ]


def routing_pygtrie(work: Workload) -> list[str | None]:
    import pygtrie

    trie = pygtrie.CharTrie()
    for n, code in enumerate(work.keys):
        trie[code] = n
    found = []
    for number in work.queries:
        step = trie.longest_prefix(number)
        found.append(step.key if step else None)
    return found


def routing_datrie(work: Workload) -> list[str | None]:
    import datrie

    trie = datrie.Trie(string.digits)
    for n, code in enumerate(work.keys):
        trie[code] = n
    found = []
    for number in work.queries:
        match = trie.longest_prefix_item(number, None)
        found.append(match[0] if match else None)
    return found


def routing_idiom(work: Workload) -> list[str | None]:
    codes = {}
    for n, code in enumerate(work.keys):
        codes[code] = n
    longest = max(map(len, codes))
    found = []
    for number in work.queries:
        match = None
        for end in range(min(len(number), longest), 0, -1):
            if number[:end] in codes:
                match = number[:end]
                break
        found.append(match)
    return found


# splitting: the number of ways each text splits into words.


def splitting_aloy(work: Workload) -> list[int]:
    trie = Trie()
    for word in work.keys:
        trie[word] = None
    answer = []
    for text in work.queries:
        ways = [0] * len(text) + [1]
        for start in range(len(text) - 1, -1, -1):
            ways[start] = sum(
                ways[start + len(word)] for word, _ in trie.prefixes_of(text[start:])
            )
        answer.append(ways[0])
    return answer


def splitting_aloy_bulk(work: Workload) -> list[int]:
    trie = Trie.fromkeys(work.keys)
    answer = []
    for text in work.queries:
        found = trie.prefixes_of_many([text[start:] for start in range(len(text))])
        ways = [0] * len(text) + [1]
        for start in range(len(text) - 1, -1, -1):
            ways[start] = sum(ways[start + len(word)] for word, _ in found[start])
        answer.append(ways[0])
    return answer


def splitting_pygtrie(work: Workload) -> list[int]:
    import pygtrie

    trie = pygtrie.CharTrie()
    for word in work.keys:
        trie[word] = None
    answer = []
    for text in work.queries:
        ways = [0] * len(text) + [1]
        for start in range(len(text) - 1, -1, -1):
            ways[start] = sum(
                ways[start + len(step.key)] for step in trie.prefixes(text[start:])
            )
        answer.append(ways[0])
    return answer


def splitting_datrie(work: Workload) -> list[int]:
    import datrie

    trie = datrie.Trie(string.ascii_lowercase)
    for word in work.keys:
        trie[word] = None
    answer = []
    for text in work.queries:
        ways = [0] * len(text) + [1]
        for start in range(len(text) - 1, -1, -1):
            ways[start] = sum(
                ways[start + len(word)] for word in trie.prefixes(text[start:])
            )
        answer.append(ways[0])
    return answer


def splitting_idiom(work: Workload) -> list[int]:
    vocabulary = set()
    for word in work.keys:
        vocabulary.add(word)
    longest = max(map(len, vocabulary))
    answer = []
    for text in work.queries:
        ways = [0] * len(text) + [1]
        for start in range(len(text) - 1, -1, -1):
            stop = min(len(text), start + longest)
            ways[start] = sum(
                ways[end]
                for end in range(start + 1, stop + 1)
                if text[start:end] in vocabulary
            )
        answer.append(ways[0])
    return answer


REPLAYS: dict[str, dict[str, Callable[[Workload], Any]]] = {
    "autocomplete": {
        "aloy": autocomplete_aloy,
        "aloy, bulk": autocomplete_aloy_bulk,
        "pygtrie": autocomplete_pygtrie,
        "datrie": autocomplete_datrie,
        "idiom": autocomplete_idiom,
    },
    "routing": {
        "aloy": routing_aloy,
        "aloy, bulk": routing_aloy_bulk,
        "pygtrie": routing_pygtrie,
        "datrie": routing_datrie,
        "idiom": routing_idiom,
    },
    "splitting": {
        "aloy": splitting_aloy,
        "aloy, bulk": splitting_aloy_bulk,
        "pygtrie": splitting_pygtrie,
        "datrie": splitting_datrie,
        "idiom": splitting_idiom,
    },
}
WORKLOADS = {"autocomplete": autocomplete, "routing": routing, "splitting": splitting}
RIVALS = ["aloy", "aloy, bulk", "pygtrie", "datrie", "idiom"]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("workload", list(REPLAYS))
@pytest.mark.parametrize("rival", RIVALS)
def test_replay(benchmark: Any, rival: str, workload: str, size: int) -> None:
    if rival in {"pygtrie", "datrie"}:
        pytest.importorskip(rival, reason="install the bench group")
    replay = REPLAYS[workload][rival]
    work = WORKLOADS[workload](size)
    assert replay(work) == work.answer
    benchmark.group = f"{workload}, {size:,} keys"
    rounds = 20 if size < 10_000 else 3
    benchmark.pedantic(replay, args=(work,), rounds=rounds, warmup_rounds=1)
