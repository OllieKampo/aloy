"""Data structures the Python standard library lacks, with Rust cores.

Every public name is listed in ``__all__`` and documented with a runnable
example. The compiled module ``_core`` is private.

>>> import aloy.structures
>>> isinstance(aloy.structures.__version__, str)
True
"""

from aloy.structures._core import __version__
from aloy.structures._disjoint_set import DisjointSet
from aloy.structures._interval_tree import IntervalTree
from aloy.structures._priority_queue import PriorityQueue
from aloy.structures._running_stats import RunningStats
from aloy.structures._trie import Trie

__all__ = [
    "DisjointSet",
    "IntervalTree",
    "PriorityQueue",
    "RunningStats",
    "Trie",
    "__version__",
]
