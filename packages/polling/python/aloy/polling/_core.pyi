"""Type stubs for the compiled module. Checked against it by stubtest."""

from collections.abc import Callable
from typing import Final, final

__all__ = ["LoopTicker", "Ticker", "__core_version__", "__version__"]

__version__: Final[str]
__core_version__: Final[str]

@final
class Ticker:
    def __new__(
        cls,
        on_tick: Callable[[int, float], object],
        sources: int,
        start: float,
        interval: float,
        threads: int,
    ) -> Ticker: ...
    def stop(self) -> None: ...

@final
class LoopTicker:
    def __new__(cls, sources: int, start: float, interval: float) -> LoopTicker: ...
    def socket(self) -> int: ...
    def take(self) -> list[tuple[int, float]]: ...
    def stop(self) -> None: ...
