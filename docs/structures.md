# aloy-structures: design

The agreed design of `aloy-structures`, with the reasoning behind it. It is the reference for building the package. [`design.md`](design.md) holds the rules every package shares.

`aloy-structures` holds five data structures that the standard library lacks and that are slow or awkward to write by hand. Each is designed from worked examples: programs are written against it first, and its calls and rules come from what those programs needed. Each section also names the type's rivals and says how its benchmark treats them.

| Type | What it is |
| --- | --- |
| `PriorityQueue` | A queue that pops the smallest priority first and lets the priority of any queued item change |
| `DisjointSet` | Groups that merge, with a fast answer to whether two items share a group |
| `IntervalTree` | Values attached to ranges, with a fast answer to what overlaps a range |
| `Trie` | Strings stored by prefix, for prefix search |
| `RunningStats` | Windowed mean, moving average and variance over a stream of numbers |

## PriorityQueue

`PriorityQueue` holds each item once, with a priority that can change while the item is queued. A search keeps its frontier in one, and so does a job queue whose jobs are re-prioritised or cancelled.

```python
import math
from aloy.structures import PriorityQueue


def a_star(start, goal, neighbours, heuristic):
    cost = {start: 0.0}
    frontier = PriorityQueue()
    frontier.push(start, (heuristic(start), 0.0))
    while frontier:
        node, _ = frontier.pop()
        if node == goal:
            return cost[node]
        for nxt, step in neighbours(node):
            new_cost = cost[node] + step
            if new_cost < cost.get(nxt, math.inf):
                cost[nxt] = new_cost
                h = heuristic(nxt)
                frontier.push(nxt, (new_cost + h, h))   # insert, or re-prioritise if queued
    return None
```

With `heapq` the same loop pushes a duplicate entry each time a node improves, then has to recognise and skip stale entries as they come out. Here a node is queued at most once, so the queue never holds more entries than there are distinct nodes.

```python
jobs = PriorityQueue()
jobs.push_many({"report": 5, "backup": 9, "email": 2})

jobs.push("backup", 1)        # re-prioritise
jobs.remove("report")         # cancel
jobs["email"]                 # 2
"report" in jobs              # False

due = jobs.pop_through(2)     # [("backup", 1), ("email", 2)]
```

| Call | What it does | Cost |
| --- | --- | --- |
| `push(item, priority)` | Inserts the item, or changes its priority if it is already queued | O(log n) |
| `pop()` | Removes and returns the first item with its priority | O(log n) |
| `peek()` | Returns the first item with its priority, leaving it queued | O(1) |
| `remove(item)` | Removes any item | O(log n) |
| `queue[item]`, `item in queue`, `len(queue)` | Looks up a priority, tests membership, counts the items | O(1) |
| `push_many(items)`, `pop_many(n)`, `pop_through(limit)` | Does the same work on many items in one call | O(log n) per item |
| `PriorityQueue(items=None, *, reverse=None, ties=None)` | Makes a queue, loading `items` as `push_many` does. Settings not given are another queue's, if `items` is one, or else smallest first and first in, first out | As `push_many` |
| `for item in queue`, `items()` | Give the items, or the item and priority pairs, in the order they would pop, without removing them | O(n log n) |
| `clear()` | Removes every item | O(n) |
| `queue == other` | Tells whether two queues would pop the same | O(n log n) |

- **Verbs write, lookups read.** `push`, `pop`, `peek` and `remove` change the queue. Indexing, `in`, `len` and iteration read it. There is no `queue[item] = priority`, so there is one way to write.
- **Priorities are numbers, or tuples of numbers.** Rust compares these directly, which is where the speed comes from. Any other type raises an error that says to map it to a number. Arbitrary comparable objects would call back into Python for every comparison, and `heapq` already serves that case.
- **Smallest first.** The order matches `heapq`, and `reverse=True` pops the largest first.
- **Ties are first in, first out.** Equal priorities pop in the order they were pushed, with `reverse=True` too, so a search gives the same result on every run. `ties="lifo"` suits a search that prefers the most recently found node.
- **Re-pushing is a change, not a refresh.** Pushing a queued item with the priority it already has changes nothing, so it keeps its place among equal priorities. Pushing it with a new priority places it as though it had just been pushed.
- **Numbers compare exactly.** Ints and floats mix in one queue as they do in Python: `1 == 1.0`, and `2**53 + 1` sorts after `2.0**53`. `bool` and NumPy integers and floats count as ints and floats, and a priority comes back as an int or a float, whichever it went in as. Other types, such as `Decimal`, `Fraction` and NumPy's `bool_`, raise `TypeError`. `nan` raises `ValueError`, because it has no place in an order. An int outside the 64-bit range raises `OverflowError`.
- **One kind of priority at a time.** A queue holds numbers or tuples of numbers, not both at once. Pushing the other kind raises `TypeError`, as `heapq` would when it compared them. Tuples compare as Python compares them, element by element, so their lengths may differ.
- **Type checkers see both types.** `PriorityQueue[str, float]` names the items' type and the priorities', so a popped priority needs no narrowing before arithmetic. The priority type is `int`, `float` or a tuple of them, and both are inferred from the items a queue starts with. There is no one-parameter form, since the wide type it would give is what made narrowing necessary.
- **Iteration does not pop.** Looping over a queue, or calling `items()`, gives the items in the order they would pop. The order comes from a snapshot taken when the loop starts, so the queue can change during the loop. `reversed(queue)` raises `TypeError`, since Python would otherwise look items up by position, and `list(queue)[::-1]` gives that order. It is a `Collection`, not a `Mapping`, because its order is part of its value.
- **Equal means the same pops.** Two queues are equal when their settings match and they would pop the same items, with equal priorities, in the same order. A queue can change, so it cannot be hashed.
- **The `repr` rebuilds it.** `PriorityQueue([('email', 2), ('backup', 9)], ties='lifo')` lists the items in the order they were pushed, which rebuilds the same pop order under either tie rule. Settings at their defaults are left out.
- **Errors match the containers they resemble.** `pop` and `peek` on an empty queue raise `IndexError`, as `heapq.heappop` does. Looking up or removing an item that is not queued raises `KeyError`, as a dict does. An item that cannot be hashed raises `TypeError`.
- **Bulk calls are all or nothing.** `push_many` checks every priority before it changes anything, then applies the pairs in order, as repeated `push` calls would. `pop_many(n)` returns fewer than n items if the queue runs out. `pop_through(limit)` takes every item up to and including `limit`, or at and above it with `reverse=True`, and returns an empty list when nothing is due.
- **A queue is a source of pairs.** `PriorityQueue(queue)` copies a queue, settings included, as `copy.copy(queue)` does, and `reverse` or `ties` given with it replace the queue's own. `queue.push_many(other)` merges another queue in, under the receiving queue's settings. Both take the pairs in the order they were pushed, which rebuilds the same pops under either tie rule; pop order would reverse the ties of a `lifo` queue. Iterating a queue still gives items alone, as iterating a dict gives keys.
- **A queue cannot be used from inside its own items.** If an item's `__eq__` calls the same queue, that call raises `RuntimeError`. Otherwise it would wait forever for a lock the outer call already holds.
- **Batch calls cut the crossings.** Each call from Python into Rust has a cost, so loading many items or taking everything that is due is one call.
- **Every call is atomic.** That holds on free-threaded builds too. It is not a blocking queue: waiting for an item belongs to the channels in `aloy-concurrency`.

An updatable queue is not a new idea, so the benchmark names its rivals. [pqdict](https://pypi.org/project/pqdict) and [heapdict](https://pypi.python.org/pypi/heapdict) offer it in Python, and the gate is twice their speed. Two further comparisons are reported whatever they show: the `heapq` idiom of duplicate entries, which is hard to beat because `heapq` is written in C, and [rheaps](https://pypi.org/project/rheaps/), a set of Rust heaps for Python built around handles. If the queue does not beat the `heapq` idiom, its README makes the case on bounded memory and a simpler loop, not on speed.

## DisjointSet

`DisjointSet` tracks which items belong together as groups merge, and answers whether two items share a group in near-constant time. It finds a spanning tree, tells which devices can reach each other, and clusters records that belong to the same person.

```python
from aloy.structures import DisjointSet


def minimum_spanning_tree(edges):            # edges: (weight, u, v)
    groups = DisjointSet()
    tree = []
    for weight, u, v in sorted(edges):
        if groups.merge(u, v):               # True when u and v were in different groups
            tree.append((u, v, weight))
    return tree
```

```python
network = DisjointSet()
network.merge_many([("a", "b"), ("b", "c"), ("d", "e")])

network.connected("a", "c")      # True
network.connected("a", "d")      # False
network.merge("c", "d")          # True: two groups became one
network.size("a")                # 5
network.group("a")               # {"a", "b", "c", "d", "e"}
network.group_count              # 1
```

```python
people = DisjointSet()
first_seen = {}                              # an email or phone -> the first record with it
for record in records:
    people.add(record.id)                    # a record with no match is still a group of one
    for key in (record.email, record.phone):
        if key in first_seen:
            people.merge(record.id, first_seen[key])
        else:
            first_seen[key] = record.id

clusters = people.groups()                   # one set of record ids per person
```

```python
links = DisjointSet([("a", "b"), ("c", "d")])   # a pair is a group of two
links.add_many(["e", "f"])
links.connected_many([("a", "b"), ("a", "c")])  # [True, False]
links                                           # DisjointSet([['a', 'b'], ['c', 'd'], ['e'], ['f']])
```

| Call | What it does | Cost |
| --- | --- | --- |
| `merge(a, b)` | Joins the groups of two items and returns whether two groups became one | Near constant |
| `add(item)` | Adds an item as a group of one, or does nothing if it is already there | O(1) |
| `connected(a, b)` | Tells whether two items share a group | Near constant |
| `find(item)` | Returns the current representative of the item's group | Near constant |
| `size(item)`, `group_count`, `len(ds)` | Give the size of an item's group, the number of groups and the number of items | Near constant |
| `group(item)` | Returns the members of the item's group | The size of the group |
| `groups()` | Returns every group | O(n) |
| `merge_many(pairs)` | Merges many pairs in one call and returns how many joined two groups | Near constant per pair |
| `add_many(items)`, `connected_many(pairs)` | Do the same work as `add` and `connected` on many items in one call | As one call each |
| `DisjointSet(groups=None)` | Makes a set from groups, each an iterable of items, or copies another set | Near constant per item |
| `item in ds`, `for item in ds` | Test membership, or give the items in the order they were added | O(1), O(n) |
| `ds == other` | Tells whether two sets hold the same items in the same groups | O(n) |

Near constant means amortised inverse-Ackermann time, which stays below 5 for any input that fits in memory.

- **The names are `merge` and `connected`.** `union` on something called a set suggests the set operation that returns a new set. SciPy uses `merge` too.
- **Writes add, reads do not.** `merge` and `add` accept an unknown item. `connected`, `find`, `group` and `size` raise `KeyError` for one, as a dict would, which catches typos. A read never changes the structure.
- **`find` is for comparing, not storing.** A representative changes when groups merge. It is included because it is the name everyone knows, and it is a handy dictionary key for per-group totals.
- **`group` costs the size of the group.** A little bookkeeping per item avoids a scan of the whole structure.
- **Groups only merge.** There is no split and no removal, because the structure can do neither efficiently.
- **A set is made from groups.** The constructor takes an iterable of groups, each an iterable of items, so `DisjointSet(ds.groups())` rebuilds a set and a list of pairs loads as `merge_many` would load it. Overlapping groups join. A string or bytes is refused as a group, because its characters would silently become the items.
- **A set is a source of groups.** `DisjointSet(ds)` copies a set, as `copy.copy(ds)` does, keeping the order its items were added and each group's representative. `ds.merge_many(other)` merges another set's groups in, and counts the joins as it would for pairs.
- **Order is the order items were added.** Iterating gives the items in the order they were first added. `groups()` lists the groups in the order of their earliest items. A group is a `set`, because membership is what callers ask of one.
- **Equal means the same groups.** Two sets are equal when they hold the same items in the same groups, whatever the order they were added in or the representatives. A set can change, so it cannot be hashed.
- **The `repr` rebuilds it.** `DisjointSet([['a', 'b', 'c'], ['d']])` lists the groups, and the items in each, in the order they were added.
- **Adding, merging and asking whether two items are connected have bulk forms,** since those are the calls made in long loops. `add_many`, `merge_many` and `connected_many` each cross into Rust once; `find`, `size` and `group` are single calls. `add_many` and `merge_many` check every item before changing anything, so a failure changes nothing. `connected_many` returns a list of booleans.
- **Errors match the containers they resemble.** An unknown item raises `KeyError` from a read, and an item that cannot be hashed raises `TypeError`, as a dict does. An item whose `__eq__` uses the same set raises `RuntimeError` rather than waiting forever for a lock its own call holds.
- **Every call is atomic,** on free-threaded builds too.

`DisjointSet` is the type most likely to be cut. [SciPy ships one](https://docs.scipy.org/doc/scipy-1.6.2/reference/generated/scipy.cluster.hierarchy.DisjointSet.html) that accepts any hashable item, [fastdisjointset](https://pypi.org/project/fastdisjointset) is a C extension, and the structure is about thirty lines of Python to write by hand. This one adds the batch calls, group listing at the cost of the group, safety on free-threaded builds, and a place beside the other four types. Its gate is twice the speed of SciPy's on single calls, and twice that of the thirty lines written by hand, since those may beat SciPy's. It is the first type cut if it misses. The comparison with fastdisjointset is reported whatever it shows; it had wheels up to CPython 3.13 when checked on 2026-12-17.

## IntervalTree

`IntervalTree` holds ranges, each with a value, and answers what overlaps a range or covers a point. It books rooms, picks the rule that applies to a number, and tracks annotations over text.

```python
from aloy.structures import IntervalTree

bookings = IntervalTree()
bookings.add(540, 630, "planning")            # minutes since midnight: 09:00 to 10:30
bookings.add(780, 840, "review")              # 13:00 to 14:00

bookings.overlapping(600, 660)                # [(540, 630, "planning")]
bookings.overlaps(630, 780)                   # False: free between the two
bookings.add_if_free(600, 700, "interview")   # False: it clashes, so nothing is added
bookings.gaps(480, 1080)                      # [(480, 540), (630, 780), (840, 1080)]
bookings.overlaps_many([(600, 660), (630, 780)])   # [True, False]
```

```python
import math

bands = IntervalTree()
bands.add_many([(0, 12_570, "0%"), (12_570, 50_270, "20%"), (50_270, 125_140, "40%")])
bands.add(125_140, math.inf, "45%")           # no upper end, and ints and floats mix

bands.at(31_000)                              # [(12570, 50270, "20%")]
bands.at_many([9_000, 200_000])               # [[(0, 12570, "0%")], [(125140, inf, "45%")]]
```

```python
notes = IntervalTree()
notes.add(0, 14, "heading")
notes.add(5, 9, "misspelling")                # overlaps the heading, which is allowed
notes.add(5, 9, "link")                       # one range can hold several values

notes.at(7)                                   # all three, ordered by start
notes.remove(5, 9, "misspelling")
notes.overlapping_many([(0, 5), (9, 20)])     # one result list per query range
notes                                         # IntervalTree([(0, 14, 'heading'), (5, 9, 'link')])
```

| Call | What it does | Cost |
| --- | --- | --- |
| `add(start, end, value)` | Adds an entry | O(log n) |
| `add_if_free(start, end, value)` | Adds the entry only if nothing overlaps it, and returns whether it did | O(log n) |
| `remove(start, end, value)` | Removes the earliest added entry equal to this one | O(log n + m) for m entries on the same range |
| `overlapping(start, end)`, `at(point)` | Return the entries that overlap a range or cover a point | O(log n + k) for k results that are neighbours by start, O(k log n) at worst |
| `overlaps(start, end)` | Tells whether anything overlaps a range, without building a list | O(log n) |
| `gaps(start, end)` | Returns the free ranges inside a window | As `overlapping` over the window |
| `add_many(entries)`, `remove_many(entries)` | Add or remove many entries in one call | As one call each |
| `overlapping_many(ranges)`, `at_many(points)`, `overlaps_many(ranges)` | Ask the same question of many ranges or points in one call | As one call each |
| `IntervalTree(entries=None)` | Makes a tree from `(start, end, value)` entries, as `add_many` loads them, or copies another tree | As `add_many` |
| `len(tree)`, `entry in tree`, `for start, end, value in tree` | Count the entries, test for one, or give them all in order | O(1), as `remove`, O(n) |
| `clear()` | Removes every entry | O(n) |
| `tree == other` | Tells whether two trees list equal entries in the same order | O(n) |

The worst case of a query comes from matches scattered among entries that do not match, such as a few long ranges among many short ones. A calendar's matches sit together, and its queries cost O(log n + k).

- **Overlaps are allowed.** It is a collection of entries, not one value per point. A caller that needs exclusive ranges, such as a booking system, uses `add_if_free`.
- **It is named for what people search for.** "Map" would suggest one value per point. "Interval tree" is the familiar name for this behaviour, although it names a structure and not a promise about the implementation.
- **Ranges are half-open.** `add(540, 630)` covers 540 up to but not including 630, as slices and `range` do, so a booking that ends at 10:30 does not clash with one that starts then. `at(point)` finds the entries with `start <= point < end`. Every call that takes a range, a query included, raises `ValueError` for an empty or reversed one, which catches swapped arguments.
- **Coordinates are numbers, compared exactly.** Ints and floats mix in one tree as priorities do in a `PriorityQueue`: `2**53 + 1` sorts after `2.0**53`, and a coordinate comes back as an int or a float, whichever it went in as. Storing every coordinate as a float would silently lose precision on large integers such as nanosecond timestamps. `bool` and NumPy integers and floats count as ints and floats, and other types raise `TypeError`. `nan` raises `ValueError`, and an int outside the 64-bit range raises `OverflowError`. Infinities are allowed, so `math.inf` ends a range that has no end. Datetimes go in as timestamps, and native support is a later candidate.
- **Type checkers see both types.** `IntervalTree[int, str]` names the coordinates' type and the values'. Both are inferred from the entries a tree starts with, and an empty tree takes them from an annotation. A tree that mixes ints and floats has `float` for its coordinates, since a checker accepts an int wherever it expects a float. There is no one-parameter form.
- **Results are ordered.** A query returns a list of `(start, end, value)` tuples ordered by start, then by end, then by the order they were added, so the same query always gives the same answer. Iteration gives every entry in that order, from a snapshot taken when the loop starts, so the tree can change during the loop. Values need not be hashable.
- **`remove` takes the earliest match.** It removes the entry with an equal start, end and value that was added first. When none matches it raises `ValueError`, as `list.remove` does: entries can repeat and values need not be hashable, so an entry is an element and not a key. Coordinates match exactly, so `540.0` finds an entry added as `540`.
- **Equal means the same entries in the same order.** Two trees are equal when they list equal entries in the same order, so equal trees answer every query alike. Two trees that added the same values on one range in a different order are not equal, because their answers list those values differently. A tree can change, so it cannot be hashed.
- **The `repr` rebuilds it.** `IntervalTree([(0, 14, 'heading'), (5, 9, 'link')])` lists the entries in order, and adding them in that order rebuilds the same tree. An infinite coordinate prints as `float('inf')`.
- **A tree is a source of entries.** `IntervalTree(tree)` copies a tree, as `copy.copy(tree)` does. `tree.add_many(other)` adds another tree's entries in its order, after any entries already on the same ranges.
- **`add_if_free` is one atomic call.** Checking and then adding as two calls is a race on free-threaded builds.
- **`gaps` answers the calendar's commonest question.** Finding a free slot is fiddly to derive from overlap queries by hand. The gaps come in order, lie inside the window and are as wide as they can be, so entries that touch or overlap leave no gap between them.
- **Loading, removing and the three questions have bulk forms,** since those are the calls made in long loops. `add_many` and `remove_many` check every entry before changing anything, so a failure changes nothing, and otherwise act as repeated single calls would. `overlapping_many` and `at_many` return one list per range or point, and `overlaps_many` a list of booleans. `add_if_free` and `gaps` are single calls, because each answer usually decides what the caller does next.
- **Errors match the containers they resemble.** An entry that is not a `(start, end, value)` triple, or a coordinate that is not a number, raises `TypeError`. An empty or reversed range, `nan` and a `remove` that finds nothing raise `ValueError`. `in` raises nothing: anything that is not a stored entry is simply not in the tree. A value whose `__eq__` uses the same tree raises `RuntimeError` rather than waiting forever for a lock its own call holds.
- **Every call is atomic,** on free-threaded builds too.

The gap this fills is a fast, mutable, general-purpose structure with no NumPy requirement. [intervaltree](https://pypi.org/project/intervaltree/) is the general-purpose rival and the baseline for the twofold gate; it is pure Python, and its latest release was 3.2.1 when checked on 2026-12-18. The fast option is specialised: [ncls](https://pypi.org/project/ncls/) is built in C for genomics and NumPy arrays and cannot change once built, and its author now recommends [ruranges](https://pypi.org/project/ruranges/) in its place. Neither had a Windows wheel when checked on 2026-12-18, so neither is raced. For ranges that never overlap, such as bands that leave no gaps, the standard library's `bisect` over a sorted list of starts finds the range that holds a point in about half the time `at` takes, and the benchmark reports it. The tree is for ranges that overlap, or that arrive one at a time and must not clash, where a sorted list's inserts cost time in proportion to its length: at booking, the tree is 1.6x to 6x faster than one.

## Trie

`Trie` is a dictionary with string keys that also answers questions about prefixes. It drives autocomplete, picks the most specific rule for a string, and splits text into known words.

```python
from aloy.structures import Trie

commands = Trie({"plan": 1, "plot": 2, "poll": 3, "polygon": 4, "polyline": 5})

commands.with_prefix("pol")              # [("poll", 3), ("polygon", 4), ("polyline", 5)]
commands.with_prefix("pol", limit=2)     # [("poll", 3), ("polygon", 4)]
commands.count_prefix("pl")              # 2
commands.has_prefix("px")                # False
```

```python
codes = Trie({"+1": "US/Canada", "+44": "UK", "+441481": "Guernsey", "+49": "Germany"})

codes.longest_prefix("+441481720000")    # ("+441481", "Guernsey")
codes.longest_prefix("+442079460000")    # ("+44", "UK")
codes.longest_prefix("+999")             # None
```

```python
words = Trie.fromkeys(["in", "inter", "interval", "tree"])

words.prefixes_of("intervaltree")        # [("in", None), ("inter", None), ("interval", None)]

words["trie"] = None                     # it is a mapping: set, get, delete, len, in
del words["tree"]
list(words)                              # ["in", "inter", "interval", "trie"], always sorted
```

| Call | What it does | Cost for a key, prefix or text of length m |
| --- | --- | --- |
| `trie[key]`, `trie[key] = value`, `del trie[key]`, `key in trie`, `get`, `pop`, `setdefault` | Behave as a dict's do | O(m) |
| `with_prefix(prefix, *, limit=None)` | Returns the keys that start with a prefix, with their values, in order, stopping after `limit` | O(m + k) for k results |
| `count_prefix(prefix)`, `has_prefix(prefix)` | Count the keys under a prefix, or tell whether there are any, without building a list | O(m) |
| `longest_prefix(text)` | Returns the longest stored key that starts the text, with its value, or None | O(m) |
| `prefixes_of(text)` | Returns every stored key that starts the text, shortest first | O(m) |
| `with_prefix_many`, `count_prefix_many`, `has_prefix_many`, `longest_prefix_many`, `prefixes_of_many` | Ask the same question of many prefixes or texts in one call | As one call each |
| `Trie(items=None, /, **kwargs)`, `update(items=None, /, **kwargs)`, `Trie.fromkeys(keys, value=None)` | Load keys from a mapping, another trie, `(key, value)` pairs or keywords, as a dict does | O(m) per key |
| `trie \| other`, `trie \|= other`, `copy()` | Merge in another mapping, whose values win, or copy, as a dict does | O(m) per key |
| `popitem()` | Removes and returns the last key in order, with its value | O(m) |
| `len(trie)`, `for key in trie`, `reversed(trie)`, `keys()`, `values()`, `items()` | Count the keys, or give them in order | O(1), O(n) |
| `clear()` | Removes every key | O(n) |
| `trie == other` | Tells whether another mapping has the same keys and values | O(n) |

- **It is a mapping.** Each key has exactly one value, so the dict interface is the right one, and the prefix calls are additions to a dict, not a new vocabulary. It is a `MutableMapping`, and it equals any mapping with the same items, a dict included, as a dict does.
- **It is always sorted.** Iteration and every result come in key order, by code point, as `sorted` orders strings, so it also serves as a sorted map for string keys. `popitem` takes the last key in that order, where a dict takes the last one set.
- **Any string is a key, with no set-up.** There is no alphabet to declare, and no case folding or normalisation happens behind the caller's back. A caller who wants case-insensitive matching folds the keys first. The empty string is a key, and so is a lone surrogate, such as `os.fsdecode` leaves for a file name that does not decode; it sorts by its code point.
- **Keys are str, and lookups forgive.** Setting a key of another type raises `TypeError` that says how to convert it, since a bytes key is usually text that was not decoded. Looking one up finds nothing, as a dict finds nothing for a key it lacks: `1 in trie` is False and `trie[1]` raises `KeyError`. A query given anything but a str raises `TypeError`, and a bulk query given one str or bytes, which it would read a character or an int at a time, raises `TypeError` that names the single call.
- **Results give back the stored keys.** Setting a key that is already there keeps its first key object, as a dict does, so a str subclass comes back as itself. Values need not be hashable, and are never compared.
- **`limit` stops early.** Autocomplete takes the first few results without paying for all of them. A limit larger than any trie could hold gives every result.
- **The five questions have bulk forms,** since autocomplete, routing and splitting ask them in long loops. Each returns one answer per prefix or text. The dict calls keep a dict's interface, in which `update` is the bulk load.
- **It merges as a dict does.** `trie | other` makes a new trie, and takes any mapping where a dict takes only dicts, as its equality does. `other | trie` makes a trie too, as `OrderedDict` does for a dict on its left, and `|=` also takes pairs, as `update` does. The result of `|` and `copy()` is of the trie's own class, a subclass included.
- **Loading checks every key first.** `Trie(...)`, `update` and `fromkeys` read everything they are given before changing anything, so a failure changes nothing. A key given twice takes its last value.
- **Type checkers see the value type.** `Trie[int]` is inferred from the items a trie starts with, and an empty trie takes it from an annotation.
- **The `repr` rebuilds it.** `Trie({'plan': 1, 'plot': 2})` lists the items in order, and an empty trie prints `Trie()`. A trie pickles and copies, and `trie.copy()` and `Trie(trie)` copy it too. It changes, so it cannot be hashed.
- **Iteration uses a snapshot,** taken when the loop starts, so the trie can change during the loop.
- **Every call is atomic,** on free-threaded builds too.
- **Keys are read as UTF-8 where Python keeps it.** An ASCII str is read in place. For any other str, CPython makes a UTF-8 copy and keeps it inside the str for as long as the str lives, so a stored key that is not ASCII costs its UTF-8 length again, as does a query text until its caller drops it. Encoding each str afresh instead would add a copy to every call.

Three candidates are left for later: keys split on a separator, so that `/api/users` does not match `/api/users-old`; the top results by weight instead of by alphabet; and fuzzy matching for "did you mean".

`Trie` is the second most likely type to be cut, because compiled tries exist. [pygtrie](https://github.com/efiop/pygtrie) is pure Python and is the baseline for the twofold gate. [marisa-trie](https://github.com/BoboTiG/marisa-trie) is static and suits a fixed word list held in very little memory. [datrie](https://pypi.python.org/pypi/datrie/0.2) can be updated but needs its alphabet stated up front. A sorted list with `bisect` also finds everything under a prefix quickly. This one adds a mutable structure with all five queries, any Unicode key, any value, ordered results and safety on free-threaded builds. The comparisons with datrie and the `bisect` idiom are reported whatever they show, and the type is cut if it misses its gate.

It clears the gate: in autocomplete, routing and word splitting, at 1,000 and 100,000 keys, it is 3.9x to 17x faster than pygtrie and 1.2x to 8.3x faster than datrie, which publishes no wheels and is raced only where it builds. A sorted list with `bisect` keeps pace at autocomplete. For the longest match among 100,000 codes of up to seven digits, a dict asked about each length of the number takes 0.62x the trie's time, though among 1,000 codes it takes twice the trie's; the docstring says so.

## RunningStats

`RunningStats` summarises a stream of numbers as they arrive, without keeping more of the stream than the summary needs. It spots outliers, smooths a noisy signal, and reports the trend of a sensor.

```python
from aloy.structures import RunningStats

latency = RunningStats(window=200)             # the last 200 samples
for sample in samples:
    if latency.count >= 30 and abs(latency.zscore(sample)) > 3:
        report_outlier(sample)
    latency.push(sample)

latency.quantile(0.95)                         # p95 over the window
latency.min, latency.max                       # of the window
latency.all_time_max                           # of everything ever pushed
```

```python
battery = RunningStats(duration=60.0)          # the last 60 seconds, however many samples
battery.push(81.4)                             # timed by the clock
battery.mean                                   # of the 60 seconds before this read
battery.slope                                  # change per second: negative while draining

replay = RunningStats(duration=60.0)           # or timed by the caller
for record in records:
    replay.push(record.latency, time=record.time)
replay.quantile(0.95)                          # of the 60 seconds up to the newest record
```

```python
load = RunningStats(halflife=10)               # recent samples count for more
load.push_many(cpu_samples)
load.mean

total = RunningStats()                         # no window: the whole stream
for worker in workers:
    total.merge(worker.stats)                  # combine without revisiting the data
total.mean, total.stdev, total.skewness
```

| Made with | What it summarises |
| --- | --- |
| `RunningStats()` | Every value pushed |
| `RunningStats(window=n)` | The last n values |
| `RunningStats(duration=s)` | The values of the last s seconds |
| `RunningStats(halflife=n)` | Every value, weighted so that one pushed n values ago counts half as much |

| Call | What it gives | Where it works |
| --- | --- | --- |
| `push(value, time=None)`, `push_many(values, times=None)` | Adds one value, or many in one call | Every mode; `time` and `times` in a time window |
| `count`, `sum`, `mean`, `variance`, `stdev`, `min`, `max` | The basic summary | Every mode |
| `coefficient_of_variation` | The standard deviation as a fraction of the mean's size | Every mode |
| `zscore(value)`, `zscore_many(values)` | How many standard deviations a value lies from the mean | Every mode |
| `all_time_min`, `all_time_max` | The extremes of everything ever pushed | Every mode |
| `skewness`, `kurtosis` | The shape of the distribution | Whole stream and both windows |
| `slope` | The least-squares trend, per sample or per second | Both windows |
| `quantile(q)`, `quantile_many(qs)` | An exact percentile | Both windows |
| `values()` | The stored window, oldest first, as a block of floats that NumPy can wrap without converting each element | Both windows |
| `merge(other)` | Combines two summaries | Whole stream |
| `clear()` | Empties the summary and keeps its settings | Every mode |
| `snapshot()` | A copy that holds still, so that its figures are all of one moment | Every mode |
| `window`, `duration`, `halflife` | The mode's setting, or `None` in another mode | Every mode |
| `state()`, `RunningStats.from_state(state)` | The summary as a dict of plain numbers, and the summary rebuilt from one | Every mode |

- **One type, four modes.** The mode is chosen when the object is made, and the reads are the same in each. A read that a mode cannot support raises `TypeError`, whose message names a mode that can. `window`, `duration` and `halflife` exclude one another.
- **A time window is timed by the clock or by the caller.** Its first value decides which, starting values being timed by the clock, and `clear()` lets the next push decide again. `push(value)` stamps the value with `time.monotonic()`, and every later call, reads included, sees the last s seconds as of the moment it is made. A stream that stops therefore empties itself: a count of the requests of the last ten seconds falls to 0 unaided. Two reads are of two moments, so figures that must agree with one another are read from one `snapshot()`. `push(value, time=t)` is for values with times of their own, such as log records and sensor readings, with `t` in seconds on any scale. No clock is read then, and the window is the s seconds up to the newest time pushed, as a pandas time window is. The two scales share no zero, so giving `time` to a summary timed by the clock, or leaving it out of one timed by the caller, raises `ValueError`. The clock is looked up as `time.monotonic` at each call, so a test can put its own in place. A time is a number of seconds: a date raises `TypeError`, NumPy's too, although `float()` would take one in nanoseconds as that many seconds.
- **A snapshot holds still.** Two reads of one summary can disagree: the clock can empty a time window between its `count` and its `mean`, and in any mode another thread can push between them. `snapshot()` therefore copies the summary at one moment, and every read works on the copy, `quantile` and `zscore` included. It is another `RunningStats` rather than a fixed record of figures, which would be a second type to learn and would have to compute every figure whether or not it is read. The snapshot of a window timed by the clock is timed by the caller, which is what stops the clock from moving it. So it takes a push only with a `time`, on the scale of `time.monotonic()` that its values' times are on, and it is not equal to the original. A time window that has taken no value is not timed either way yet, so its snapshot is an ordinary copy, as it is in the other modes.
- **A value leaves once it is s seconds old.** The window holds the values timed after its end less s, so a value exactly s seconds old is out, as in pandas and rolling. Times must not go backwards: a time earlier than the newest value's raises `ValueError`, and equal times are fine. Two threads can read the clock out of order, so a push timed by the clock never lands before the newest value: it takes that value's time instead.
- **`push_many` takes times too.** `push_many(values, times=times)` gives each value its own time, the two being equally long. Without `times`, in a summary timed by the clock, the batch shares one reading of the clock, as do the starting values of `RunningStats(values, duration=s)`. It stays all or nothing.
- **A time window has no cap.** It holds however many values arrive in s seconds, so its memory follows the stream's rate, and the memory of a burst is given back once the burst has left.
- **A push pays only for the basic summary.** In the window modes, `skewness`, `kurtosis`, `slope` and `quantile` are computed from the stored window when they are read, and the answer is kept until its values change. On a whole stream, skewness and kurtosis need two extra running moments. They were to move behind a setting if carrying them slowed `push` by more than 5%. Measured on 2026-12-20, they cost nothing measurable, because their arithmetic runs while the processor waits on the mean's division, so they are always carried.
- **An empty summary reads as `nan`.** Monitoring code reads statistics before data arrives, so an exception would be hostile. This departs from the `statistics` module, which raises.
- **Definitions follow the libraries people check against.** Variance divides by n − 1, as `statistics.variance` does, and `stdev` takes its name from the same module. Skewness and kurtosis follow SciPy's defaults, so a normal distribution has a kurtosis of 0.
- **Pushing `nan` or infinity raises `ValueError`.** One bad value would otherwise poison every later result.
- **The minimum and maximum belong to the window.** They agree with the mean and variance beside them. The extremes of everything ever pushed have their own names.
- **`zscore` is safe to compare.** It is `(value - mean) / stdev`, and `nan` until there are two values. When the values summarised are all equal, `stdev` is 0 and that division has no answer, so `zscore` gives 0 for a value equal to them and `inf` or `-inf` for any other. A spike test such as `abs(z) > 3` then flags the first change in a steady stream, where `nan` would quietly compare False and an exception would stop the monitoring loop.
- **The half-life mode matches pandas.** `mean` and `variance` equal those of `pandas.Series.ewm(halflife=n)` at its defaults. Each value's weight is divided by the total weight, so the first values are averaged almost evenly and the result does not lean towards wherever it started. The variance carries pandas' correction for weighted values, which plays the part of n − 1.
- **Without a window, the extremes are all-time.** In the whole-stream and half-life modes, `min` and `max` equal `all_time_min` and `all_time_max`. In the half-life mode `count` is the number of values pushed and `sum` is their weighted sum, the newest counting 1, so `sum / count` is not the mean there.
- **`quantile` interpolates as NumPy does.** `q` runs from 0 to 1, and a quantile between two stored values is interpolated linearly, as `numpy.quantile` does by default.
- **`values()` is a copy.** It returns an `array.array('d')`, which NumPy wraps without converting each element and which later pushes leave unchanged.
- **`slope` is a fitted trend.** It is the least-squares line through the window: per sample in a count window and per second in a time window, where it is `nan` while every value has the same time.
- **`merge` works on whole-stream summaries only.** Two windows cannot be combined meaningfully.
- **A window stays accurate.** Its mean and variance slide as values come and go, and sliding rounds a little each time. They are recomputed from the stored values once every n pushes, which costs two reads a push, or in a time window once as many values have come and gone as it then held, and at once when their rounding could show, as when a burst of large values leaves a quiet window, or when values too large to square leave. Values are slid relative to one near their mean, so that the mean of values far from zero, such as timestamps, rounds in proportion to their spread rather than their size. Whole streams and half-lives keep their means the same way, and a batch's two passes correct the rounding of their first mean. Its extremes are kept in monotonic queues, so `min` and `max` cost O(1).
- **The mean stays within the extremes.** Rounding can leave a computed mean just outside the values: 0.1 + 0.1 + 0.1 is 0.30000000000000004, a third of which is above 0.1. Such a mean is put back at the nearer extreme, as is a sum of squares that rounding leaves just below zero, so that the mean of three 0.1s reads 0.1 and every state rebuilds.
- **Starting values and copies.** `RunningStats(values, window=200)` pushes the values first. `RunningStats(other)` copies another summary, settings included, unless settings are passed with it.
- **The `repr` rebuilds it.** Outside a window a summary keeps none of its values, so the `repr` cannot list them. `state()` gives the summary as a dict of numbers that JSON can store, `RunningStats.from_state(state)` rebuilds it, and the `repr` is `RunningStats.from_state({...})` in every mode, or the plain constructor for an empty summary. A whole stream's state holds `count`, `mean`, `m2`, `m3`, `m4`, `min` and `max`, where `m2` to `m4` are the sums of the deviations from the mean raised to those powers. An empty one holds only `count`. A count window's state holds `window`, its `values`, oldest first, and `all_time_min` and `all_time_max`; its mean and variance are recomputed from the values, so a rebuilt window can differ from the original in the last digit. A time window's state holds `duration`, its `times` and `values`, oldest first, `all_time_min` and `all_time_max`, and `timed_by`, which is `"clock"` or `"caller"`; one never pushed to holds only `duration`. Clock times are readings of `time.monotonic()`, which mean nothing on another machine or once this one restarts, so a stored window timed by the clock is good only until then. One that must outlive a restart is timed by the caller, with `time.time()` for instance. A half-life summary's state holds `halflife`, `count`, `weight` and `weight_sq` (the sums of the weights and of their squares), `mean`, `m2` (the weighted sum of squared deviations), `min` and `max`. A rebuilt summary reads the same as the original, but its later pushes can round differently in the last digit, since the original keeps its mean relative to its first value. Values beyond about 1e154 overflow the sums of their squares, so the variance reads inf and the state cannot be rebuilt. `copy.copy` and `RunningStats(other)` copy exactly. A summary pickles and copies. Two are equal when their mode, setting and state are equal, windows timed by the clock being compared as of one reading of it. A summary changes, so it cannot be hashed.
- **`push_many` reads a buffer as one block.** A one-dimensional NumPy array or `array.array` of 32- or 64-bit floats or ints is copied once, without converting each element, and two or more values are summarised in a batch: two passes over them, merged in once. That is faster than pushing them one at a time, and more accurate: the variance of 11, 12, 13, 14 and 15 comes out as the 2.5 that `statistics.variance` gives, where single pushes give 2.5000000000000004.
- **Every call is atomic, reads included,** on free-threaded builds too.

Both rivals have stopped, as checked on 13 December 2026. [runstats](https://pypi.org/project/runstats) covers whole-stream and exponential statistics, but its latest release is 2.0.0 of 11 June 2021 and the wheels listed stop at CPython 3.9, below aloy's floor of 3.12. Its source release lacks a file its Cython build needs, so on 3.12 it installs as pure Python, as found on 20 December 2026. [rolling](https://pypi.org/project/rolling) covers windows by count in pure Python, and its latest release is 0.5.0 of 16 September 2023. rolling also offers windows over an index, which are time windows when the index is a time: it takes (time, value) pairs and yields one statistic of them, as found on 25 December 2026. runstats has none. A third library is active: NumCircBuf, released as 1.4.0 on 28 October 2026 with a free-threaded wheel, offers numeric ring buffers with a running mean and mean square. It lists no variance, percentiles or time windows, and it is reported in the benchmark. The gate is twice the speed of rolling on windows, by count and by time, and of runstats' pure-Python version on whole streams. Most of the margin is expected from `push_many` and the window bookkeeping, because a single `push` from Python is mostly the cost of the call. Version 0.1.0 shipped without the time window, which clears the gate at 5.7x to 22x rolling's speed.
