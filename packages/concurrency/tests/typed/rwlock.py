"""What a type checker sees of RWLock. Checked by mypy, never run."""

from typing import assert_type

from aloy.concurrency import RWLock


def a_with_statement_gives_nothing_and_swallows_no_error(lock: RWLock) -> int:
    with lock.read() as nothing:
        assert_type(nothing, None)
    with lock.write(timeout=0.5):
        return 1


def mismatches_are_refused(lock: RWLock) -> None:
    lock.read(0.5)  # type: ignore[call-arg]
    lock.write(timeout="1")  # type: ignore[arg-type]
    with lock:  # type: ignore[attr-defined]
        pass
