"""__purpose__

Every public name is listed in ``__all__`` and documented with a runnable
example. The compiled module ``_core`` is private.

>>> import aloy.__area__
>>> isinstance(aloy.__area__.__version__, str)
True
"""

from aloy.__area__._core import __version__

__all__ = ["__version__"]
