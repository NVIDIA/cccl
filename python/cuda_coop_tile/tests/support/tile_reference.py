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


def _exchange_runs(values: Sequence[Number], block_threads: int) -> int:
    """How many runs of ``block_threads`` values a tile divides into."""
    if block_threads <= 0 or len(values) % block_threads:
        raise ValueError(
            f"block_threads={block_threads} does not divide {len(values)}"
        )
    return len(values) // block_threads


def exchange_striped_to_blocked(
    values: Sequence[Number], *, block_threads: int
) -> list[Number]:
    """Return the tile ``exchange_striped_to_blocked`` returns.

    The tile is read as runs of ``block_threads`` values. The result holds
    groups with one value from each run: position ``p`` of the result takes
    ``values[(p % runs) * block_threads + p // runs]``.
    """
    runs = _exchange_runs(values, block_threads)
    return [
        values[(p % runs) * block_threads + p // runs]
        for p in range(len(values))
    ]


def exchange_blocked_to_striped(
    values: Sequence[Number], *, block_threads: int
) -> list[Number]:
    """Return the tile ``exchange_blocked_to_striped`` returns.

    The result holds runs of ``block_threads`` values, and the tile is read
    as groups with one value for each run: position ``p`` of the result
    takes ``values[(p % block_threads) * runs + p // block_threads]``. It
    undoes ``exchange_striped_to_blocked`` with the same ``block_threads``.
    """
    runs = _exchange_runs(values, block_threads)
    return [
        values[(p % block_threads) * runs + p // block_threads]
        for p in range(len(values))
    ]


def shuffle_up(values: Sequence[Number]) -> list[Number]:
    """Return the tile ``shuffle_up`` returns.

    Each position takes the value before it. Position 0 keeps its own.
    """
    return [values[max(i - 1, 0)] for i in range(len(values))]


def shuffle_down(values: Sequence[Number]) -> list[Number]:
    """Return the tile ``shuffle_down`` returns.

    Each position takes the value after it. The last keeps its own.
    """
    last = len(values) - 1
    return [values[min(i + 1, last)] for i in range(len(values))]


def shuffle_offset(
    values: Sequence[Number], *, distance: int = 1
) -> list[Number]:
    """Return the tile ``shuffle_offset`` returns.

    Position ``i`` takes ``values[i + distance]``, or keeps its own value
    when that position is outside the tile. ``distance`` is more than
    ``-len(values)`` and less than ``len(values)``.
    """
    size = len(values)
    if not -size < distance < size:
        raise ValueError(f"distance={distance} is outside a tile of {size}")
    return [
        values[i + distance] if 0 <= i + distance < size else values[i]
        for i in range(size)
    ]


def shuffle_rotate(
    values: Sequence[Number], *, distance: int = 1
) -> list[Number]:
    """Return the tile ``shuffle_rotate`` returns.

    Position ``i`` takes ``values[(i + distance) % len(values)]``.
    ``distance`` is at least 0 and less than ``len(values)``.
    """
    size = len(values)
    if not 0 <= distance < size:
        raise ValueError(f"distance={distance} is outside a tile of {size}")
    return [values[(i + distance) % size] for i in range(size)]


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
    corresponding count in the result.
    """
    if bins not in HISTOGRAM_BINS:
        raise ValueError(f"a histogram takes {HISTOGRAM_BINS} bins, not {bins}")
    counts = [0] * bins
    for sample in samples:
        if not 0 <= sample < 256:
            raise ValueError(
                f"sample {sample} is outside the unsigned byte range"
            )
        if sample < bins:
            counts[sample] += 1
    return counts


def histogram_256(samples: Sequence[int]) -> list[int]:
    """Return the counts of one tile in 256 bins, as ``histogram`` does."""
    return histogram(samples, bins=256)


# -- Run-length decode --------------------------------------------------------


def run_length_starts(run_lengths: Sequence[int]) -> list[int]:
    """Return where each run starts in the expanded sequence, then its length.

    The runs expand in order: ``run_lengths[0]`` items, then
    ``run_lengths[1]`` and so on. Entry ``k`` is the index of the first item
    of run ``k``, and the last entry is the number of items in the sequence.
    """
    return list(itertools.accumulate(run_lengths, initial=0))


def run_length_decode_with_offsets(
    run_values: Sequence[Number],
    run_lengths: Sequence[int],
    *,
    decoded_items: int,
    decoded_window_offset: int = 0,
    length_bits: int = 32,
) -> tuple[list[Number], list[int]]:
    """Return one window of the expanded runs: its values and its offsets.

    The sequence is ``run_values[0]`` repeated ``run_lengths[0]`` times, then
    ``run_values[1]`` repeated ``run_lengths[1]`` times and so on. Position
    ``p`` of the window holds item ``decoded_window_offset + p`` of that
    sequence: its value, and its offset, which is its place in its own run
    counted from 0. A position past the end of the sequence holds the value 0
    and the largest offset the length type holds, ``2**length_bits - 1``.

    The model describes valid runs only. A run of length zero may only come
    after every longer run, and the lengths must add up to a value of the
    length type. A kernel checks neither and returns other values for such
    runs, so the model raises ``ValueError`` for them.
    """
    maximum = 2**length_bits - 1
    starts = run_length_starts(run_lengths)
    total = starts[-1]
    if any(length < 0 for length in run_lengths) or total > maximum:
        raise ValueError(f"the run lengths must add up to at most {maximum}")
    positive = [length > 0 for length in run_lengths]
    if positive != sorted(positive, reverse=True):
        raise ValueError("a run of length zero comes before a longer run")
    if not 0 <= decoded_window_offset <= maximum:
        raise ValueError(f"the offset must be from 0 to {maximum}")
    values: list[Number] = []
    offsets = []
    run = 0
    for index in range(
        decoded_window_offset, decoded_window_offset + decoded_items
    ):
        if index >= total:
            values.append(0)
            offsets.append(maximum)
            continue
        while index >= starts[run + 1]:
            run += 1
        values.append(run_values[run])
        offsets.append(index - starts[run])
    return values, offsets


def run_length_decode(
    run_values: Sequence[Number],
    run_lengths: Sequence[int],
    *,
    decoded_items: int,
    decoded_window_offset: int = 0,
    length_bits: int = 32,
) -> list[Number]:
    """Return the values of one window of the expanded runs.

    They are the values that ``run_length_decode_with_offsets`` returns for
    the same runs and offset.
    """
    values, _ = run_length_decode_with_offsets(
        run_values,
        run_lengths,
        decoded_items=decoded_items,
        decoded_window_offset=decoded_window_offset,
        length_bits=length_bits,
    )
    return values


# -- Merge sort ---------------------------------------------------------------


def merge_sort_input(
    keys: Sequence[Number],
    *,
    valid_items: int | None = None,
    oob_default: Number | None = None,
) -> list[Number]:
    """Return the keys a merge sort reads.

    Without ``valid_items`` they are the keys of the tile. With it, the first
    ``valid_items`` positions keep their keys and every later position is
    read as ``oob_default``. The two arguments come together, and
    ``valid_items`` is from 0 to the length of the tile.
    """
    if (valid_items is None) != (oob_default is None):
        raise ValueError("valid_items and oob_default are passed together")
    if valid_items is None:
        return list(keys)
    if not 0 <= valid_items <= len(keys):
        raise ValueError(f"valid_items must be from 0 to {len(keys)}")
    return [*keys[:valid_items], *[oob_default] * (len(keys) - valid_items)]


def merge_sort_order(
    keys: Sequence[Number],
    *,
    descending: bool = False,
    valid_items: int | None = None,
    oob_default: Number | None = None,
) -> list[int]:
    """Return the position each position of a merge sort's result came from.

    Positions that hold equal keys are listed in increasing order, which is
    one of the orders the primitive may return them in.
    """
    read = merge_sort_input(
        keys, valid_items=valid_items, oob_default=oob_default
    )
    # sorted() keeps equal keys in the order of their positions, also with
    # reverse=True.
    return sorted(range(len(read)), key=read.__getitem__, reverse=descending)


def merge_sort_keys(
    keys: Sequence[Number],
    *,
    descending: bool = False,
    valid_items: int | None = None,
    oob_default: Number | None = None,
) -> list[Number]:
    """Return what ``merge_sort_keys`` returns for one tile.

    The result holds every key the sort reads (see ``merge_sort_input``),
    from the smallest to the largest, or from the largest to the smallest
    for ``descending``. Every position is defined.
    """
    read = merge_sort_input(
        keys, valid_items=valid_items, oob_default=oob_default
    )
    return sorted(read, reverse=descending)


def merge_sort_pairs(
    keys: Sequence[Number],
    values: Sequence[Number],
    *,
    descending: bool = False,
    valid_items: int | None = None,
    oob_default: Number | None = None,
) -> tuple[list[Number], list[Number]]:
    """Return the keys and the values that ``merge_sort_pairs`` returns.

    The keys are those of ``merge_sort_keys``. Each value stays at the
    position of its key, and a position read as ``oob_default`` has the
    value 0. The primitive may return the values of equal keys in any order.
    This returns them in the order of their positions, so compare a kernel's
    keys with these keys, and its pairs with these pairs as sorted lists.
    """
    if len(values) != len(keys):
        raise ValueError("keys and values have the same length")
    read = merge_sort_input(
        keys, valid_items=valid_items, oob_default=oob_default
    )
    valid = len(keys) if valid_items is None else valid_items
    carried = [*values[:valid], *[0] * (len(keys) - valid)]
    order = merge_sort_order(
        keys,
        descending=descending,
        valid_items=valid_items,
        oob_default=oob_default,
    )
    return [read[p] for p in order], [carried[p] for p in order]


# -- Radix sort and rank ------------------------------------------------------

RADIX_KINDS = ("unsigned", "signed", "float")


def radix_digits(
    keys: Sequence[int],
    *,
    key_bits: int,
    begin_bit: int = 0,
    end_bit: int | None = None,
    kind: str = "unsigned",
) -> list[int]:
    """Return the number a radix sort or rank compares for each key.

    ``kind`` says how the element type of the keys is read. An ``"unsigned"``
    key is compared by its own bits. A ``"signed"`` key has its top bit
    flipped first, which puts negative keys before the others. A ``"float"``
    key is given as its bit pattern, an unsigned integer. Its top bit is
    flipped when the sign bit is clear and every bit is flipped when it is
    set, and ``-0.0`` is read as ``+0.0``.

    The result holds bits ``[begin_bit, end_bit)`` of that value, bit 0 the
    lowest. ``end_bit`` is ``key_bits`` when it is ``None``.
    """
    if kind not in RADIX_KINDS:
        raise ValueError(f"kind is one of {RADIX_KINDS}, got {kind!r}")
    end_bit = key_bits if end_bit is None else end_bit
    if not 0 <= begin_bit <= end_bit <= key_bits:
        raise ValueError("needs 0 <= begin_bit <= end_bit <= key_bits")
    top = 1 << (key_bits - 1)
    ones = (1 << key_bits) - 1
    digits = []
    for key in keys:
        bits = key & ones
        if kind == "signed":
            bits ^= top
        elif kind == "float":
            if bits == top:
                bits = 0
            bits ^= ones if bits & top else top
        digits.append((bits >> begin_bit) & ((1 << (end_bit - begin_bit)) - 1))
    return digits


def radix_order(
    keys: Sequence[int],
    *,
    key_bits: int,
    begin_bit: int = 0,
    end_bit: int | None = None,
    descending: bool = False,
    kind: str = "unsigned",
) -> list[int]:
    """Return, for each position of a radix sort's result, the position of
    the key that goes there.

    The keys are ordered by ``radix_digits``, smallest first or, for
    ``descending``, largest first. Keys with equal digits keep the order they
    have in the tile, in both directions.
    """
    digits = radix_digits(
        keys, key_bits=key_bits, begin_bit=begin_bit, end_bit=end_bit, kind=kind
    )
    # sorted() keeps equal items in their first order, reversed or not.
    return sorted(range(len(keys)), key=digits.__getitem__, reverse=descending)


def radix_sort_keys(
    keys: Sequence[int],
    *,
    key_bits: int,
    begin_bit: int = 0,
    end_bit: int | None = None,
    descending: bool = False,
    kind: str = "unsigned",
) -> list[int]:
    """Return the keys in the order of bits ``[begin_bit, end_bit)``.

    The result holds whole keys. An empty range returns them as they are.
    """
    order = radix_order(
        keys,
        key_bits=key_bits,
        begin_bit=begin_bit,
        end_bit=end_bit,
        descending=descending,
        kind=kind,
    )
    return [keys[position] for position in order]


def radix_sort_pairs(
    keys: Sequence[int],
    values: Sequence[Number],
    *,
    key_bits: int,
    begin_bit: int = 0,
    end_bit: int | None = None,
    descending: bool = False,
    kind: str = "unsigned",
) -> tuple[list[int], list[Number]]:
    """Return the sorted keys and, at the same positions, their values."""
    order = radix_order(
        keys,
        key_bits=key_bits,
        begin_bit=begin_bit,
        end_bit=end_bit,
        descending=descending,
        kind=kind,
    )
    return (
        [keys[position] for position in order],
        [values[position] for position in order],
    )


def radix_rank_keys(
    keys: Sequence[int],
    *,
    key_bits: int,
    begin_bit: int = 0,
    end_bit: int | None = None,
    radix_bits: int = 4,
    descending: bool = False,
    kind: str = "unsigned",
) -> list[int]:
    """Return, for each key, the position a radix sort on the same bits
    gives it.

    A rank compares at most ``radix_bits`` bits of integer keys, and at least
    one. ``end_bit`` is ``min(key_bits, begin_bit + radix_bits)`` when it is
    ``None``.
    """
    if kind == "float":
        raise ValueError("a rank takes integer keys")
    if end_bit is None:
        end_bit = min(key_bits, begin_bit + radix_bits)
    if not begin_bit < end_bit <= begin_bit + radix_bits:
        raise ValueError("needs 0 < end_bit - begin_bit <= radix_bits")
    order = radix_order(
        keys,
        key_bits=key_bits,
        begin_bit=begin_bit,
        end_bit=end_bit,
        descending=descending,
        kind=kind,
    )
    ranks = [0] * len(keys)
    for position, source in enumerate(order):
        ranks[source] = position
    return ranks
