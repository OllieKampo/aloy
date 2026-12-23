"""A fresh local copy of remote state, with its age and status.

Every public name is listed in ``__all__`` and documented with a runnable
example.

>>> import aloy.polling
>>> isinstance(aloy.polling.__version__, str)
True
"""

__all__ = ["__version__"]

# Also in pyproject.toml. A test holds the two together.
__version__ = "0.1.0"
