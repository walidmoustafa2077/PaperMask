"""Width/height helpers.

Configuration accepts a scalar for square geometry (legacy configs and old
checkpoints) or ``[width, height]`` for the current 3:4 portrait contract.
Internally every consumer should work with an explicit ``(w, h)`` pair.
"""
from __future__ import annotations


def size_wh(value) -> tuple[int, int]:
    """Return ``(width, height)`` from an int or a 2-item sequence."""
    if isinstance(value, (int, float)):
        return int(value), int(value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"expected an int or [width, height], got {value!r}")


def size_hw(value) -> tuple[int, int]:
    """Return ``(height, width)`` from an int or a 2-item sequence."""
    w, h = size_wh(value)
    return h, w


def is_pair(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2
