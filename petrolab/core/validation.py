"""Small validation helpers for calculation modules."""

from __future__ import annotations

import math
from collections.abc import Iterable


def require_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def require_positive(value: float, name: str) -> None:
    require_finite(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def require_fraction(value: float, name: str, *, closed: bool = True) -> None:
    require_finite(value, name)
    if closed:
        ok = 0 <= value <= 1
    else:
        ok = 0 < value < 1
    if not ok:
        raise ValueError(f"{name} must be a fraction between 0 and 1")


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(upper, max(lower, value))


def same_length(*items: Iterable[object]) -> None:
    lengths = [len(list(item)) for item in items]
    if len(set(lengths)) != 1:
        raise ValueError("All input arrays must have the same length")
