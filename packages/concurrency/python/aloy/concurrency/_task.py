"""Runs a task that has been woken. Private to the package."""

from __future__ import annotations

from typing import Any

from aloy.concurrency._core import Pending


def run(pending: Pending[Any]) -> None:
    """Run the task that sleeps on ``pending``. The event loop calls this.

    It is not in Rust, since the task may be on a daemon thread, and Python
    before 3.14 cannot end one that has Rust on its stack.
    """
    callback = pending._take_callback()
    if callback is not None:
        callback(pending)
