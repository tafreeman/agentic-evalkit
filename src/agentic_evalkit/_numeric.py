"""Shared numeric validation for untrusted wire values."""

from __future__ import annotations

import math

__all__ = ["finite_float"]


def finite_float(value: object) -> float | None:
    """Return ``value`` as a finite ``float``, or ``None`` when it is not one.

    ``None`` covers booleans, non-numbers, NaN, infinities and ints beyond the
    float range (``float(10**400)`` raises ``OverflowError``). Callers turn
    ``None`` into their own documented validation error.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except OverflowError:
        return None
    return numeric if math.isfinite(numeric) else None
