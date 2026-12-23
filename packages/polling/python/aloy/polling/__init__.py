"""A fresh local copy of remote state, with its age and status.

Every public name is listed in ``__all__`` and documented with a runnable
example. The compiled module ``_core`` is private.

>>> import aloy.polling
>>> isinstance(aloy.polling.__version__, str)
True
"""

from aloy.polling._core import __version__
from aloy.polling._reading import EmptyReadingError, Reading

__all__ = ["EmptyReadingError", "Reading", "__version__"]
