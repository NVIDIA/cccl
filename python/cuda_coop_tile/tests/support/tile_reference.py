# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""What each Tile primitive returns, computed on the host with plain lists.

The documentation explorers show these results, and the GPU documentation
tests compare them with what a kernel returns. Keep each function a direct
statement of the primitive's result. It models values only: element types,
overflow and floating-point rounding are outside it.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence

Number = int | float

SCAN_OPERATIONS: dict[str, Callable[[Number, Number], Number]] = {
    "+": operator.add,
    "*": operator.mul,
    "min": min,
    "max": max,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
}


def scan(
    values: Sequence[Number],
    *,
    inclusive: bool,
    scan_op: str = "+",
    start: Number | None = None,
) -> list[Number]:
    """Return the scan of one tile.

    ``start`` is the ``initial_value`` or the ``prefix_value``. An exclusive
    scan puts it at position 0 and addition starts from zero without one. An
    inclusive scan combines it with the first value, or starts from the first
    value without one.
    """
    combine = SCAN_OPERATIONS[scan_op]
    if start is None and not inclusive:
        if scan_op != "+":
            raise ValueError(f"an exclusive {scan_op!r} scan needs a start")
        start = 0
    result = []
    running = start
    for value in values:
        if inclusive:
            running = value if running is None else combine(running, value)
            result.append(running)
        else:
            result.append(running)
            running = combine(running, value)
    return result
