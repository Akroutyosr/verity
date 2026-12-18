"""Pure-code analytics. No LLM here, ever. Every function is unit tested."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Comparison:
    current: float
    previous: float
    abs_change: float
    pct_change: float | None  # None when previous == 0


def compare_periods(current: float, previous: float) -> Comparison:
    abs_change = current - previous
    pct = None if previous == 0 else abs_change / abs(previous) * 100
    return Comparison(current, previous, abs_change, pct)
