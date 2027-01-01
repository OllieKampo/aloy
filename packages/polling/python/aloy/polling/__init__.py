"""A fresh local copy of remote state, with its age and status.

Every public name is listed in ``__all__`` and documented with a runnable
example. The compiled module ``_core`` is private.

>>> import aloy.polling
>>> isinstance(aloy.polling.__version__, str)
True
"""

from aloy.polling._collector import Collector
from aloy.polling._core import __version__
from aloy.polling._derive import derive
from aloy.polling._fetched import Fetched
from aloy.polling._group import SourceGroup, derived, polled, pushed
from aloy.polling._health import Health, SourceHealth
from aloy.polling._hook import FetchEvent
from aloy.polling._manual_clock import ManualClock
from aloy.polling._poller import Poller
from aloy.polling._reading import EmptyReadingError, Reading
from aloy.polling._snapshot import Snapshot, snapshot, snapshot_async
from aloy.polling._source import Source

__all__ = [
    "Collector",
    "EmptyReadingError",
    "FetchEvent",
    "Fetched",
    "Health",
    "ManualClock",
    "Poller",
    "Reading",
    "Snapshot",
    "Source",
    "SourceGroup",
    "SourceHealth",
    "__version__",
    "derive",
    "derived",
    "polled",
    "pushed",
    "snapshot",
    "snapshot_async",
]
