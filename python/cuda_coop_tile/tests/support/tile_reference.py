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

import functools
import itertools
import math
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


REDUCE_OPERATIONS = SCAN_OPERATIONS


def reduce(
    values: Sequence[Number],
    shape: tuple[int, ...],
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    broadcast: bool = False,
    binary_op: str = "+",
) -> tuple[list[Number], tuple[int, ...]]:
    """Return the values and the shape of a Python ``sum`` or ``reduce``.

    ``values`` holds a tile of ``shape`` in row-major order, and so does the
    result. ``axis`` is ``None`` for every axis, one axis or a tuple of axes,
    and a negative axis counts from the last. The result drops the reduced
    axes, keeps them with extent one for ``keepdims``, or repeats each result
    along them for ``broadcast``. An axis that the tile does not have, or
    that is named twice, is an error, as it is in a kernel.
    """
    rank = len(shape)
    if len(values) != math.prod(shape):
        raise ValueError(f"{len(values)} values do not fill shape {shape}")
    if axis is None:
        axes = tuple(range(rank))
    else:
        listed = (axis,) if isinstance(axis, int) else tuple(axis)
        if any(not -rank <= one < rank for one in listed):
            raise ValueError(f"axis {axis} is out of range for rank {rank}")
        axes = tuple(one % rank for one in listed)
        if len(set(axes)) != len(axes):
            raise ValueError(f"axis {axis} names an axis twice")
    combine = REDUCE_OPERATIONS[binary_op]

    def kept(index: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(i for d, i in enumerate(index) if d not in axes)

    groups: dict[tuple[int, ...], list[Number]] = {}
    for value, index in zip(values, itertools.product(*map(range, shape))):
        groups.setdefault(kept(index), []).append(value)
    reduced = {
        key: functools.reduce(combine, group) for key, group in groups.items()
    }
    if broadcast:
        indices = itertools.product(*map(range, shape))
        return [reduced[kept(index)] for index in indices], tuple(shape)
    result_shape = tuple(
        1 if d in axes else extent
        for d, extent in enumerate(shape)
        if keepdims or d not in axes
    )
    remaining = [extent for d, extent in enumerate(shape) if d not in axes]
    keys = itertools.product(*map(range, remaining))
    return [reduced[key] for key in keys], result_shape


def topk(
    keys: Sequence[Number],
    *,
    k: int,
    largest: bool,
    valid_items: int | None = None,
) -> list[Number]:
    """Return the keys a TopK selects, as a sorted list.

    Only the first ``valid_items`` keys take part. The result has
    ``min(k, valid_items)`` keys. The primitive may return them in any order,
    and among equal keys at the cutoff it may pick any of the positions, so
    a kernel's defined prefix is compared with this list after sorting.
    ``k`` and ``valid_items`` are from 0 to the number of keys.
    """
    valid = len(keys) if valid_items is None else valid_items
    if not (0 <= k <= len(keys) and 0 <= valid <= len(keys)):
        raise ValueError("k and valid_items are from 0 to the number of keys")
    ordered = sorted(keys[:valid], reverse=largest)
    return sorted(ordered[: min(k, valid)])


# -- Exchange and shuffle -----------------------------------------------------

# The exchange_shuffle model goes here.


# -- Adjacent difference and discontinuity ------------------------------------


def adjacent_difference_subtract_left(values: Sequence[Number]) -> list[Number]:
    """Return each value of one tile minus the value before it.

    Position 0 has no value before it and keeps its own value.
    """
    return [
        value if index == 0 else value - values[index - 1]
        for index, value in enumerate(values)
    ]


def adjacent_difference_subtract_right(
    values: Sequence[Number],
) -> list[Number]:
    """Return each value of one tile minus the value after it.

    The last position has no value after it and keeps its own value.
    """
    last = len(values) - 1
    return [
        value if index == last else value - values[index + 1]
        for index, value in enumerate(values)
    ]


def discontinuity_flag_heads(values: Sequence[Number]) -> list[int]:
    """Return 1 where a run of equal values begins in one tile, 0 elsewhere.

    Position 0 always begins a run. Any other position begins one when its
    value differs from the value before it. Values are compared with ``!=``,
    so a NaN differs from every value, itself included.
    """
    return [
        1 if index == 0 else int(value != values[index - 1])
        for index, value in enumerate(values)
    ]


def discontinuity_flag_tails(values: Sequence[Number]) -> list[int]:
    """Return 1 where a run of equal values ends in one tile, 0 elsewhere.

    The last position always ends a run. Any other position ends one when
    its value differs from the value after it.
    """
    last = len(values) - 1
    return [
        1 if index == last else int(value != values[index + 1])
        for index, value in enumerate(values)
    ]


def discontinuity_flag_heads_and_tails(
    values: Sequence[Number],
) -> tuple[list[int], list[int]]:
    """Return the head flags of one tile, then its tail flags."""
    return discontinuity_flag_heads(values), discontinuity_flag_tails(values)


# -- Histogram ----------------------------------------------------------------

# The bin counts a histogram takes. ``histogram_256`` always uses the last.
HISTOGRAM_BINS = (32, 64, 128, 256)


def histogram(samples: Sequence[int], *, bins: int = 256) -> list[int]:
    """Return the counts of one tile, one for each bin.

    ``counts[b]`` is the number of positions whose sample equals ``b``. The
    result has ``bins`` positions whatever the length of the tile, and a bin
    that no sample names holds zero. Every position of the tile is a sample,
    the zeros of a padded load included. A sample of ``bins`` or more has no
    bin and makes the primitive's behavior undefined, so the model refuses it.
    """
    if bins not in HISTOGRAM_BINS:
        raise ValueError(f"a histogram takes {HISTOGRAM_BINS} bins, not {bins}")
    counts = [0] * bins
    for sample in samples:
        if not 0 <= sample < bins:
            raise ValueError(f"sample {sample} is outside {bins} bins")
        counts[sample] += 1
    return counts


def histogram_256(samples: Sequence[int]) -> list[int]:
    """Return the counts of one tile in 256 bins, as ``histogram`` does."""
    return histogram(samples, bins=256)


# -- Run-length decode --------------------------------------------------------

# The run_length_decode model goes here.


# -- Merge sort ---------------------------------------------------------------

# The merge_sort model goes here.


# -- Radix sort and rank ------------------------------------------------------

# The radix_sort_rank model goes here.
