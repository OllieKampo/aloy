# Benchmarks: aloy-structures

`just bench structures` races each type against its rivals. Every library
runs the same workload, written as its own documentation would have a user
write it, and must give the same answer before it is timed. A rival's time
is a multiple of aloy's, so a figure above 1 means aloy is faster.

## PriorityQueue

Every library replays the same recorded calls
([`test_priority_queue.py`](test_priority_queue.py)): Dijkstra's search on
a random graph, and a job queue whose jobs are re-prioritised and cancelled.
On Python 3.12.

| Workload | aloy | `heapq` idiom | rheaps | pqdict | heapdict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Search, 1,000 items | 0.47 ms | 1.8x | 2.2x | 9.2x | 11x |
| Search, 100,000 items | 95 ms | 4.2x | 2.3x | 11x | 15x |
| Jobs, 1,000 items | 1.4 ms | 2.3x | 2.2x | 9.5x | 18x |
| Jobs, 100,000 items | 318 ms | 7.4x | 2.4x | 9.9x | 19x |

## DisjointSet

Kruskal's algorithm on a random graph, devices joined by random links and
then asked which can reach which, and records linked into people by a
shared email or phone ([`test_disjoint_set.py`](test_disjoint_set.py)).
Every library makes one call at a time. The hand-written version is the
thirty lines of dicts, union by size and path halving that people write
when they need one. Medians of interleaved runs on Python 3.12.13, Windows
10 and an AMD Ryzen 5 3500X, 101 rounds at 1,000 items and 15 at
100,000.

| Workload | aloy | Hand-written | SciPy | fastdisjointset | aloy's bulk calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kruskal, 1,000 items | 0.68 ms | 3.0x | 5.1x | 3.4x | 0.90x |
| Kruskal, 100,000 items | 97 ms | 3.0x | 6.9x | 3.2x | 0.91x |
| Network, 1,000 items | 0.72 ms | 2.3x | 4.3x | 3.8x | 0.48x |
| Network, 100,000 items | 101 ms | 2.4x | 5.7x | 3.5x | 0.63x |
| Records, 1,000 items | 0.48 ms | 2.1x | 3.1x | 2.9x | 0.78x |
| Records, 100,000 items | 119 ms | 1.6x to 1.8x | 3.1x | 2.1x | 1.2x |

The last column is the same work with `add_many`, `merge_many` and
`connected_many` where the workload allows them; Kruskal needs each merge's
answer, so only its loading is in one call.

Records at 100,000 items is under twice the hand-written version's speed,
and varies between runs: 1.8x in the run above, 1.6x to 1.7x when it runs
alone. A third of aloy's time in it goes on the caller's own dict of emails
and phones, which costs both the same; aloy's own calls in it, timed apart
from the dict, are 1.9x to 2.0x faster. Its bulk calls lose their lead
there because the 73,803 pairs they collect set off the garbage collector,
which then scans every object the process holds. With the collector off
they take 0.8x the time of single calls.

## IntervalTree

Room bookings, each taken only if it clashes with nothing, then the free
slots in a day; contiguous bands, such as tax bands, and which band holds
each of four numbers per band; and notes over a text, most a word long,
read one screen at a time before and after a tenth of them are removed
([`test_interval_tree.py`](test_interval_tree.py)). intervaltree has no
call for free slots, so its booking replay sorts and walks the day's
bookings, and its `overlaps(begin, end)` reads every boundary in the tree,
so the replay asks the faster `overlap` instead. The `bisect` idiom keeps
a list of starts sorted, which serves only ranges that never overlap, so
annotations have none. Medians on Python 3.12.13, Windows 10 and an AMD
Ryzen 5 3500X, 20 rounds at 1,000 entries and 3 at 100,000.

| Workload | aloy | intervaltree | `bisect` idiom | aloy's bulk calls |
| --- | ---: | ---: | ---: | ---: |
| Booking, 1,000 entries | 0.54 ms | 40x | 1.6x | none |
| Booking, 100,000 entries | 150 ms | 31x | 6.1x | none |
| Bands, 1,000 entries | 2.2 ms | 12x | 0.44x | 1.2x |
| Bands, 100,000 entries | 530 ms | 10x | 0.53x | 1.2x |
| Annotations, 1,000 entries | 0.77 ms | 91x | none | 0.95x |
| Annotations, 100,000 entries | 173 ms | 81x | none | 1.4x |

Absolute times varied by up to a fifth between runs on this machine, and
the multiples by up to 15%.

intervaltree's range queries search once for every boundary inside the
range, which is why screens of 2,000 characters show the widest margin.

For bands that leave no gaps and never overlap, the `bisect` idiom takes
about half aloy's time: one `bisect_right` and an index answer a lookup,
where `at` builds a list and a tuple. Booking is where a sorted list pays:
each accepted booking is a list insert, which costs time in proportion to
the bookings already made.

The last column loads the tree in its constructor and asks with `at_many`
and `overlapping_many`, removing with `remove_many`; booking needs each
call's answer, so it has no bulk form. The bulk calls save little: a call
into Rust costs under 0.1 µs, against 0.5 µs to 1 µs for a lookup and the
tuple it returns. They lose at 100,000 entries because they make every
result before returning any, where a loop makes, uses and frees each in
turn, and they stay slower with the garbage collector off.

ncls is not raced: it cannot change once built, its author recommends
ruranges in its place, and neither had a Windows wheel when checked on
18 December 2026.

## Trie

Words typed one character at a time, each keystroke showing the first ten
words under what is typed, while one typed word in twenty is added and the
oldest word removed; digit codes of two to seven digits, half extending
another as area codes extend a country's, and the longest code that starts
each of four twelve-digit numbers per code; and texts of two or three words
run together, with the number of ways each splits into known words
([`test_trie.py`](test_trie.py)). The idiom is the standard library's: a
sorted list searched with `bisect` for autocomplete, and a dict or set
asked about each length of a text for routing and splitting. datrie needs
its alphabet up front, lower-case letters or digits here, and has no
wheels, so it is raced only where it builds. Medians on Python 3.12.3,
Linux and a 4-core Intel Xeon at 2.3 GHz, 20 rounds at 1,000 keys and 3 at
100,000.

| Workload | aloy | pygtrie | datrie | Idiom | aloy's bulk calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Autocomplete, 1,000 words | 1.5 ms | 17x | 4.2x | 1.05x | 1.0x |
| Autocomplete, 100,000 words | 442 ms | 13x | 5.8x | 1.04x | 1.3x |
| Routing, 1,000 codes | 0.81 ms | 12x | 2.8x | 2.0x | 1.2x |
| Routing, 100,000 codes | 282 ms | 6.6x | 8.3x | 0.62x | 0.97x |
| Splitting, 1,000 words | 4.4 ms | 3.9x | 1.2x | 2.9x | 1.1x |
| Splitting, 100,000 words | 716 ms | 5.6x | 2.6x | 2.5x | 1.1x |

An earlier run on the same machine gave multiples of pygtrie within a tenth
of these.

For routing among 100,000 codes, the dict idiom takes 0.62x aloy's time,
where among 1,000 it takes twice aloy's. No code is longer than seven
digits, so the idiom asks the dict at most six times per number. The trie
visits a node for each digit it matches, and those visits cost more as the
trie outgrows the processor's faster caches.

A sorted list keeps pace at autocomplete because only one typed word in
twenty changes it. Each change is a list insert or delete, which costs time
in proportion to the list's length.

The last column loads the trie in its constructor and asks with
`with_prefix_many`, `longest_prefix_many` and `prefixes_of_many`. They
save one call per question, but make every result before returning any,
where a loop makes, uses and frees each in turn.

## RunningStats

Readings near 100 with a spread of 10, one in a hundred with a spike of 60
added, on average 5 ms apart at random intervals
([`test_running_stats.py`](test_running_stats.py)). The monitor pushes each
reading and flags it when it lies more than three standard deviations above
the mean, once 200 readings are in. Batches push 100 readings at a time and
read the mean and standard deviation after each. Both run over the last 200
readings, against rolling and NumCircBuf; over the last second, against
rolling and a deque with running sums written by hand; and over every
reading so far, against runstats. Smoothing reads the mean weighted by a
half-life of 10 readings after each reading. rolling and runstats are pure
Python: runstats has no wheels after Python 3.9, and its source release
lacks a file its Cython build needs. Medians on Python 3.12.3, Linux and a
4-core Intel Xeon at 2.3 GHz, 20 rounds at 1,000 readings and 3 at 100,000.

| Workload | aloy | rolling | runstats | NumCircBuf | by hand | aloy's arrays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monitor, window, 1,000 readings | 0.14 ms | 4.4x | none | 1.4x | none | none |
| Monitor, window, 100,000 readings | 17 ms | 4.5x | none | 0.92x | none | none |
| Monitor, time, 1,000 readings | 0.19 ms | 6.5x | none | none | 1.2x | none |
| Monitor, time, 100,000 readings | 23 ms | 5.7x | none | none | 1.2x | none |
| Monitor, whole, 1,000 readings | 0.11 ms | none | 5.5x | none | none | none |
| Monitor, whole, 100,000 readings | 14 ms | none | 4.7x | none | none | none |
| Batches, window, 1,000 readings | 0.030 ms | 17x | none | 2.9x | none | 0.55x |
| Batches, window, 100,000 readings | 4.3 ms | 15x | none | 1.9x | none | 0.64x |
| Batches, time, 1,000 readings | 0.051 ms | 22x | none | none | 1.9x | 0.41x |
| Batches, time, 100,000 readings | 6.5 ms | 19x | none | none | 1.8x | 0.52x |
| Batches, whole, 1,000 readings | 0.018 ms | none | 28x | none | none | 0.26x |
| Batches, whole, 100,000 readings | 1.9 ms | none | 27x | none | none | 0.23x |
| Smoothing, half-life, 1,000 readings | 0.070 ms | none | 2.0x | none | none | none |
| Smoothing, half-life, 100,000 readings | 8.8 ms | none | 1.7x | none | none | none |

The figures are from the last of three runs. In the two before it rolling's
multiples were 4.3x to 6.7x on the monitor and 14x to 31x on batches,
runstats' 4.8x to 8.1x and 25x to 28x, and the hand-written window's 1.2x to
2.0x. Three more runs, on a busier machine and after a fix to how a window
recomputes its variance, put rolling at 4.2x to 7.2x and 15x to 29x,
runstats at 4.5x to 7.0x and 20x to 39x, and the hand-written window at 1.2x
to 2.8x.

The time window is raced on times given with each reading, as a replayed log
has, because a race by the clock would give a different answer each time. A
window timed by the clock reads it once in every call, pushes and reads
alike, which adds about 75 ns to a call of 25 ns to 65 ns. A hand-written
window is close behind on the monitor, where most of aloy's time is the
calls themselves. It keeps only two sums, which lose digits when the mean is
large beside the spread.

NumCircBuf keeps pace on the monitor, and is reported rather than raced: it
keeps only a mean and a mean square. A call into it takes about 13 ns,
where a call into aloy takes 25 ns to 45 ns: aloy locks the summary on
every call, so that threads can share it, and a window also keeps its
extremes. NumCircBuf returns NumPy scalars, which slow the caller's
own arithmetic, and a standard deviation worked out from the mean square
loses digits when the mean is large beside the spread: for readings near a
million with a spread of 1 it is wrong in the fourth significant figure,
and near a hundred million it is 0.

Smoothing is reported only. runstats' exponential statistics take a few
float operations per reading, so aloy, with a push and a read per reading,
is only about twice as fast. runstats' mean starts at zero, so the
means are compared from the 400th reading on, when the weight left on that
start is 2 ** -40 of the whole.

The last column pushes each batch as an `array.array`, which aloy reads as
one block, where a list's numbers are converted one at a time. That is
about twice as fast over a window and four times as fast over the whole
stream, where each number costs least.
