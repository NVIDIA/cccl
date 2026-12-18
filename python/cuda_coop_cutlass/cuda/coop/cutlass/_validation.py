# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Validate static payload and shared-storage descriptions for CuTe tracing."""

from __future__ import annotations

import operator
from typing import Any, SupportsIndex


def _validate_output_region(output: Any, *, name: str) -> None:
    """Reject implicit SSA writes across a runtime control-flow boundary."""

    from cutlass._mlir import ir
    from cutlass.base_dsl.common import DSLUserCodeError

    try:
        block = ir.InsertionPoint.current.block
    except ValueError:
        return
    while True:
        if (
            output._creation_region is not None
            and block.region == output._creation_region
        ):
            return
        owner = block.owner.operation
        if owner.name.startswith("scf."):
            raise DSLUserCodeError(
                f"{name} must be created inside the current runtime branch "
                "or loop. Write the aggregate to a local ThreadData, then "
                "copy its items with an explicit subscript assignment to "
                "carry them across runtime control flow."
            )
        if owner.parent is None:
            return
        block = owner.block


def _is_dtype_selector(value: object) -> bool:
    """Return whether a value names a dtype rather than holding a number.

    Accept classes, such as ``cutlass.Int32``, ``np.int32``, and ``int``, and
    ``np.dtype`` instances. Numeric values, strings, and other objects do not
    select a dtype, even when a canonicalizer could map them to one.
    """

    import numpy as np

    return isinstance(value, (type, np.dtype))


def _normalize_alignment(alignment: SupportsIndex | None) -> int | None:
    """Normalize a payload or scratch alignment request to bytes.

    Preserve ``None`` so the compiler can choose the alignment. Explicit
    requests must be positive powers of two. Accept integer-like values
    through ``__index__``, but reject booleans as accidental requests.
    """

    if alignment is None:
        return None
    if isinstance(alignment, bool):
        raise TypeError("alignment must be an integer or None")
    try:
        alignment = operator.index(alignment)
    except TypeError as exc:
        raise TypeError("alignment must be an integer or None") from exc
    if alignment <= 0:
        raise ValueError("alignment must be a positive integer")
    if alignment & (alignment - 1):
        raise ValueError("alignment must be a power of 2")
    return alignment


def _validate_temp_storage(operation: str, value: Any) -> None:
    """Require the descriptor whose identity owns the shared allocation."""
    from ._temp_storage import TempStorage

    if not isinstance(value, TempStorage):
        raise TypeError(
            f"cuda.coop.cutlass.{operation} temp_storage must be TempStorage"
        )
