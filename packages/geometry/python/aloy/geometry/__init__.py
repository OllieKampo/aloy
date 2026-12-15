"""Vectors, rotations and shapes to measure and query, with Rust cores.

Every public name is listed in ``__all__`` and documented with a runnable
example. The compiled module ``_core`` is private.

>>> import aloy.geometry
>>> isinstance(aloy.geometry.__version__, str)
True
"""

from aloy.geometry._core import __version__

__all__ = ["__version__"]
