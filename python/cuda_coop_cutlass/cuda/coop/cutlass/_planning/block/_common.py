# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Normalize dimensions and boolean options for CUB block specializations.

Integer dimensions accept integral scalar types, reject booleans, and become
ordinary Python integers. Boolean options accept only native or NumPy boolean
scalars. These checks keep the two kinds of template option distinct without
importing a compiler or NumPy.
"""

from __future__ import annotations

from math import prod
from numbers import Integral
from typing import Any

_MAX_TILE_ITEMS = (1 << 31) - 1


def normalize_boolean_option(name: str, value: Any) -> bool:
    """Accept native or NumPy boolean scalars without importing NumPy.

    Inspect the type hierarchy to recognize NumPy booleans while keeping the
    shared core free of that dependency. Reject general truthy values,
    including integers, so a specialization option cannot silently change its
    meaning.
    """

    if isinstance(value, bool):
        return value
    for value_type in type(value).__mro__:
        module_root = (value_type.__module__ or "").split(".", 1)[0]
        if module_root == "numpy" and value_type.__name__ in {"bool", "bool_"}:
            return bool(value)
    raise ValueError(f"{name} must be a boolean")


def normalize_positive_int(name: str, value: Any) -> int:
    """Return a positive integral option without accepting boolean values."""

    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def checked_tile_size(
    dimensions: tuple[int, ...], items_per_thread: int
) -> int:
    """Return the normalized tile extent representable by CUB's int indices."""

    tile_items = prod(dimensions) * items_per_thread
    if tile_items > _MAX_TILE_ITEMS:
        raise ValueError("tile size must fit a signed 32-bit integer")
    return tile_items


def normalize_block_dim(value: Any) -> tuple[int, int, int]:
    """Require three positive dimensions and return them as Python integers.

    CUB specialization receives an already resolved ``(x, y, z)`` shape.
    This check therefore requires all three entries instead of supplying
    missing dimensions as a kernel launch interface might do.
    """

    try:
        dimensions = tuple(value)
    except TypeError as exc:
        raise ValueError(
            "block_dim must contain three positive dimensions"
        ) from exc
    if len(dimensions) != 3:
        raise ValueError("block_dim must contain three positive dimensions")
    try:
        x, y, z = (
            normalize_positive_int("block_dim", dimension)
            for dimension in dimensions
        )
    except ValueError as exc:
        raise ValueError(
            "block_dim must contain three positive dimensions"
        ) from exc
    return x, y, z


__all__ = [
    "normalize_block_dim",
    "normalize_positive_int",
]
