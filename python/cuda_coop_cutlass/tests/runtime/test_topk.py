# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check selected keys and pair identity without requiring sorted output.

Host comparisons sort only the defined output prefix. Pair values carry
original indices, which identify selected keys even when keys tie. Exact
bit comparisons check preservation of inputs and signed zeros. Positions
beyond the selected prefix are never read from the result.
"""

from collections import Counter
from contextlib import ExitStack

import cutlass
import ml_dtypes
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime_support import (
    FLOAT_DTYPES,
    NUMPY_DTYPES,
    cutlass_dtype,
    device_array,
    is_float_dtype,
    parametrize_sweep,
    values_for,
)
from tests.runtime_support import (
    rebuilt as rebuilt_payload,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


def _assert_bits(actual, expected):
    """Compare exact bits so numeric equality cannot hide changed zeros."""

    np.testing.assert_array_equal(
        actual.view(np.uint8), expected.view(np.uint8)
    )


def _bit_counts(values):
    """Count exact key representations without imposing a tie order.

    Multiset subtraction detects a selected bit pattern that was absent from
    the valid input prefix, including either representation of floating zero.
    """

    return Counter(row.tobytes() for row in values.reshape(-1, 1))


def _pair_bit_counts(keys, values):
    """Count exact (key_bytes, value_bytes) pairs without ordering them."""

    return Counter(
        zip(
            (row.tobytes() for row in keys.reshape(-1, 1)),
            (row.tobytes() for row in values.reshape(-1, 1)),
        )
    )


def _rank_scalar(value, *, float_key):
    if float_key:
        scalar = float(value)
        return 0.0 if scalar == 0.0 else scalar
    return int(value)


def _check_result(result, source, dtype, items_per_thread, alignment):
    """Require a new payload with the input extent, dtype, and alignment.

    Selection changes which positions contain valid results; it does not
    shrink the per-thread payload or reuse the input object.
    """

    assert isinstance(result, coop.ThreadData)
    assert result is not source
    assert result.dtype is dtype
    assert len(result) == items_per_thread
    assert result.alignment == alignment


def _run(
    *,
    mode="min",
    pairs=True,
    dtype=np.int32,
    value_dtype=np.int64,
    k=17,
    valid_items=None,
    controls="runtime",
    control_type=cutlass.Int64,
    threads=64,
    items_per_thread=2,
    blocks=2,
    rebuilt=False,
    inferred=False,
    reuse=False,
    sharing=None,
    capacity=None,
    alignment=64,
    auto_sync=True,
    chain=False,
    sorted_flag=False,
    tie_break="any",
    compile_options=(),
    source=None,
    values_source=None,
    cases=None,
):
    """Check each block's selection and verify that its inputs are unchanged.

    Only min(k, valid_items) output positions are observed. Sorting those keys
    on the host checks membership without requiring device output order. Pair
    indices must be distinct, in range, and retain exact key and value bits.

    ``controls`` selects static counts or Int64 kernel arguments. Runtime
    cases reuse a compiled kernel with different counts. Reuse loops repeat
    the original input. Chained calls select one opposite extreme from the
    first result's defined prefix. Manual barriers protect scratch when
    automatic synchronization is disabled.
    """

    key_type, value_type = cutlass_dtype(dtype), cutlass_dtype(value_dtype)
    tile, size = threads * items_per_thread, blocks * threads * items_per_thread
    topk = getattr(coop, f"topk_{mode}_{'pairs' if pairs else 'keys'}")
    opposite = "max" if mode == "min" else "min"
    next_topk = getattr(coop, f"topk_{opposite}_{'pairs' if pairs else 'keys'}")
    if cases is None:
        cases = [(k, tile if valid_items is None else valid_items)]
    else:
        assert controls == "runtime" and valid_items is not None

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        payload: cute.Pointer,
        output: cute.Pointer,
        associations: cute.Pointer,
        key_check: cute.Pointer,
        value_check: cute.Pointer,
        dynamic_k: control_type,
        dynamic_count: control_type,
        selected_count: cutlass.Int64,
        output_count: cutlass.Int64,
        repeats: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block_index, _, _ = cute.arch.block_idx()
        offset = block_index * tile
        sources = cute.recast_tensor(
            cute.make_tensor(source, cute.make_layout(size)), key_type
        )
        payloads = cute.recast_tensor(
            cute.make_tensor(payload, cute.make_layout(size)), value_type
        )
        outputs = cute.recast_tensor(
            cute.make_tensor(output, cute.make_layout(size)), key_type
        )
        associated = cute.recast_tensor(
            cute.make_tensor(associations, cute.make_layout(size)), value_type
        )
        keys_check = cute.recast_tensor(
            cute.make_tensor(key_check, cute.make_layout(size)), key_type
        )
        values_check = cute.recast_tensor(
            cute.make_tensor(value_check, cute.make_layout(size)), value_type
        )
        group = coop.this_block()
        keys = coop.ThreadData(
            items_per_thread,
            dtype=None if inferred else key_type,
            alignment=alignment,
        )
        values = coop.ThreadData(
            items_per_thread,
            dtype=None if inferred else value_type,
            alignment=alignment,
        )
        for item in cutlass.range_constexpr(items_per_thread):
            keys[item] = sources[offset + thread * items_per_thread + item]
            values[item] = payloads[offset + thread * items_per_thread + item]
        if cutlass.const_expr(rebuilt):
            key_input, value_input = (
                rebuilt_payload(keys),
                rebuilt_payload(values),
            )
        else:
            key_input, value_input = keys, values
        if cutlass.const_expr(sharing is None):
            storage = None
        else:
            storage = coop.TempStorage(
                capacity,
                sharing=sharing,
                auto_sync=auto_sync,
                alignment=alignment,
            )
        if cutlass.const_expr(controls in {"runtime", "runtime-k"}):
            keep = dynamic_k
        else:
            keep = k
        if cutlass.const_expr(valid_items is None):
            count = None
        elif cutlass.const_expr(controls in {"runtime", "runtime-count"}):
            count = dynamic_count
        else:
            count = valid_items
        result, result_values = keys, values
        for iteration in range(repeats):
            if cutlass.const_expr(pairs):
                result, result_values = topk(
                    group,
                    key_input,
                    value_input,
                    k=keep,
                    valid_items=count,
                    sorted=sorted_flag,
                    tie_break=tie_break,
                    temp_storage=storage,
                )
            else:
                result = topk(
                    group,
                    key_input,
                    k=keep,
                    valid_items=count,
                    sorted=sorted_flag,
                    temp_storage=storage,
                )
            if cutlass.const_expr(sharing is not None and not auto_sync):
                storage.sync()
            if cutlass.const_expr(chain):
                if cutlass.const_expr(pairs):
                    result, result_values = next_topk(
                        group,
                        result,
                        result_values,
                        k=1,
                        valid_items=selected_count,
                        sorted=sorted_flag,
                        tie_break=tie_break,
                        temp_storage=storage,
                    )
                else:
                    result = next_topk(
                        group,
                        result,
                        k=1,
                        valid_items=selected_count,
                        sorted=sorted_flag,
                        temp_storage=storage,
                    )
                if cutlass.const_expr(sharing is not None and not auto_sync):
                    storage.sync()
        _check_result(result, keys, key_type, items_per_thread, alignment)
        if cutlass.const_expr(pairs):
            _check_result(
                result_values, values, value_type, items_per_thread, alignment
            )
        for item in cutlass.range_constexpr(items_per_thread):
            index = thread * items_per_thread + item
            if index < output_count:
                outputs[offset + index] = result[item]
                if cutlass.const_expr(pairs):
                    associated[offset + index] = result_values[item]
            keys_check[offset + index] = keys[item]
            values_check[offset + index] = values[item]

    @cute.jit
    def launch(
        source: cute.Pointer,
        payload: cute.Pointer,
        output: cute.Pointer,
        associations: cute.Pointer,
        key_check: cute.Pointer,
        value_check: cute.Pointer,
        dynamic_k: control_type,
        dynamic_count: control_type,
        selected_count: cutlass.Int64,
        output_count: cutlass.Int64,
        repeats: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(
            source,
            payload,
            output,
            associations,
            key_check,
            value_check,
            dynamic_k,
            dynamic_count,
            selected_count,
            output_count,
            repeats,
            items_per_thread,
        ).launch(grid=blocks, block=threads)

    original = (
        values_for(dtype, size)
        if source is None
        else np.ascontiguousarray(source, dtype=dtype)
    )
    assert len(original) == size
    default_indices = values_source is None
    if default_indices:
        payload = np.tile(np.arange(tile), blocks).astype(value_dtype)
        np.testing.assert_array_equal(payload[:tile], np.arange(tile))
    else:
        payload = np.ascontiguousarray(values_source, dtype=value_dtype)
        assert len(payload) == size
    float_key = is_float_dtype(dtype)
    compiled = None
    for keep, count in cases:
        selected = min(keep, count)
        written = min(1, selected) if chain else selected
        source, input_values = original.copy(), payload.copy()
        observed, associated = (
            np.empty_like(source),
            np.empty_like(input_values),
        )
        preserved_keys, preserved_values = (
            np.empty_like(source),
            np.empty_like(payload),
        )
        arrays = (
            source,
            input_values,
            observed,
            associated,
            preserved_keys,
            preserved_values,
        )
        with ExitStack() as stack:
            pointers = [
                stack.enter_context(device_array(array)) for array in arrays
            ]
            args = (
                *pointers,
                control_type(keep),
                control_type(count),
                cutlass.Int64(selected),
                cutlass.Int64(written),
                cutlass.Int32(3 if reuse else 1),
            )
            if compiled is None:
                compiled = (
                    cute.compile[compile_options](
                        launch, *args, items_per_thread
                    )
                    if compile_options
                    else cute.compile(launch, *args, items_per_thread)
                )
            compiled(*args)
        _assert_bits(source, original)
        _assert_bits(input_values, payload)
        _assert_bits(preserved_keys, original)
        _assert_bits(preserved_values, payload)
        for start in range(0, size, tile):
            candidates = original[start : start + count]
            cand_values = payload[start : start + count]
            ordered = np.sort(candidates)
            expected = (
                ordered[:selected]
                if mode == "min"
                else ordered[count - selected :]
            )
            if chain and selected:
                expected = expected[-1:] if mode == "min" else expected[:1]
            actual = observed[start : start + written]
            np.testing.assert_array_equal(np.sort(actual), expected)
            assert not (_bit_counts(actual) - _bit_counts(candidates))
            if sorted_flag and not chain:
                ordered_expected = expected if mode == "min" else expected[::-1]
                np.testing.assert_array_equal(actual, ordered_expected)
            if pairs:
                selected_values = associated[start : start + written]
                if default_indices:
                    indices = selected_values.astype(np.int64)
                    assert len(set(indices)) == written
                    assert np.all((0 <= indices) & (indices < count))
                    _assert_bits(selected_values, payload[start + indices])
                    _assert_bits(actual, original[start + indices])
                if tie_break == "lowest_index" and not chain:
                    sign = 1 if mode == "min" else -1
                    ranked_pos = sorted(
                        range(count),
                        key=lambda pos: (
                            sign
                            * _rank_scalar(
                                candidates[pos], float_key=float_key
                            ),
                            int(cand_values[pos]),
                            pos,
                        ),
                    )[:selected]
                    exp_keys = candidates[ranked_pos]
                    exp_vals = cand_values[ranked_pos]
                    if sorted_flag:
                        _assert_bits(actual, exp_keys)
                        _assert_bits(selected_values, exp_vals)
                    else:
                        assert _pair_bit_counts(
                            actual, selected_values
                        ) == _pair_bit_counts(exp_keys, exp_vals)
    return observed, associated


@pytest.mark.parametrize("dtype", NUMPY_DTYPES)
@pytest.mark.parametrize("mode", ("min", "max"))
def test_numeric_counts(dtype, mode):
    _run(
        dtype=dtype,
        mode=mode,
        pairs=False,
        valid_items=128,
        cases=[(0, 128), (0, 0), (17, 0), (17, 7), (128, 128), (7, 91)],
    )


@pytest.mark.parametrize("value_dtype", NUMPY_DTYPES)
def test_independent_pair_value_types(value_dtype):
    _run(dtype=np.float64, value_dtype=value_dtype, valid_items=59, threads=32)


@pytest.mark.parametrize("mode", ("min", "max"))
@pytest.mark.parametrize("pairs", (False, True))
@pytest.mark.parametrize("items_per_thread", (1, 4))
def test_entrypoints(mode, pairs, items_per_thread):
    _run(
        mode=mode,
        pairs=pairs,
        valid_items=64 * items_per_thread - 25,
        items_per_thread=items_per_thread,
    )


@pytest.mark.parametrize(
    "threads,items_per_thread", ((1, 3), (16, 1), (32, 4), (128, 2))
)
@pytest.mark.parametrize("mode", ("min", "max"))
def test_static_controls_block_sizes_and_chaining(
    threads, items_per_thread, mode
):
    _run(
        mode=mode,
        threads=threads,
        items_per_thread=items_per_thread,
        k=min(3, threads * items_per_thread),
        controls="static",
        chain=True,
    )


@pytest.mark.parametrize("controls", ("static", "runtime-k", "runtime-count"))
@pytest.mark.parametrize("pairs", (False, True))
def test_mixed_count_bindings(controls, pairs):
    _run(controls=controls, pairs=pairs, k=7, valid_items=91)


@pytest.mark.parametrize("pairs", (False, True))
def test_rebuilt_inferred_composition(pairs):
    _run(
        pairs=pairs,
        dtype=np.uint32,
        value_dtype=np.float32,
        valid_items=103,
        rebuilt=True,
        inferred=True,
        chain=True,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("mode", ("min", "max"))
def test_selected_signed_zero_pairs_preserve_original_bits(dtype, mode):
    """Select tied zeros while retaining each chosen pair's original bits.

    The host treats both zero signs as equal, so either may be selected.
    Pair indices require each returned zero to keep its original input bits,
    without requiring a stable order among ties.
    """

    nonzero = 1 if mode == "min" else -1
    source = np.tile(
        np.array([-0.0, 0.0, nonzero, 2 * nonzero], dtype=dtype), 64
    )
    _run(mode=mode, dtype=dtype, source=source)


@pytest.mark.parametrize("mode", ("min", "max"))
@pytest.mark.parametrize("pairs", (False, True))
def test_duplicate_keys_do_not_require_stable_or_sorted_results(mode, pairs):
    source = np.tile(np.array([5, 5, 2, 9, 2, 5, 9, 2], dtype=np.int32), 32)
    _run(mode=mode, pairs=pairs, source=source, k=43, valid_items=103)


@parametrize_sweep(
    "dtype,mode,pairs",
    [
        (dtype, mode, pairs)
        for dtype in NUMPY_DTYPES
        for mode in ("min", "max")
        for pairs in (False, True)
    ],
    pr_cases={
        (np.int32, "min", False),
        (np.uint64, "max", False),
        (ml_dtypes.bfloat16, "min", True),
        (np.float32, "max", True),
    },
)
def test_sorted_output_order(dtype, mode, pairs):
    _run(
        dtype=dtype,
        value_dtype=np.float32,
        mode=mode,
        pairs=pairs,
        sorted_flag=True,
        valid_items=128,
        cases=[
            (0, 128),
            (1, 128),
            (17, 0),
            (17, 1),
            (17, 7),
            (128, 128),
            (19, 91),
        ],
    )


@pytest.mark.parametrize("threads,items_per_thread", ((48, 3), (192, 1)))
@pytest.mark.parametrize("mode", ("min", "max"))
def test_non_power_of_two_sorted_lowest_index(threads, items_per_thread, mode):
    tile = threads * items_per_thread
    source = ((np.arange(2 * tile, dtype=np.int32) * 7) % 11 - 5).astype(
        ml_dtypes.bfloat16
    )
    _run(
        mode=mode,
        pairs=True,
        dtype=ml_dtypes.bfloat16,
        value_dtype=np.int32,
        threads=threads,
        items_per_thread=items_per_thread,
        sorted_flag=True,
        tie_break="lowest_index",
        source=source,
        valid_items=tile,
        cases=[(1, tile), (13, tile - 7), (tile, tile)],
    )


@parametrize_sweep(
    "dtype,value_dtype,mode,sorted_flag",
    [
        (dtype, value_dtype, mode, sorted_flag)
        for dtype in (
            np.int16,
            np.uint64,
            np.float16,
            ml_dtypes.bfloat16,
            np.float32,
            np.float64,
        )
        for value_dtype in (np.int16, np.int32, np.uint32, np.int64, np.uint64)
        for mode in ("min", "max")
        for sorted_flag in (False, True)
    ],
    pr_cases={
        (np.int16, np.int32, "min", False),
        (np.uint64, np.uint32, "max", True),
        (np.float16, np.int16, "max", False),
        (ml_dtypes.bfloat16, np.int32, "max", True),
        (np.float32, np.int64, "min", True),
        (np.float64, np.uint64, "max", True),
    },
)
def test_lowest_index_tie_breaking(dtype, value_dtype, mode, sorted_flag):
    tile = 128
    # Block 0 has dense boundary ties across threads; block 1 is all equal.
    block0 = ((np.arange(tile, dtype=np.int64) * 5) % 6 - 2).astype(dtype)
    block1 = np.full(tile, 3, dtype=dtype)
    source = np.concatenate([block0, block1])
    _run(
        mode=mode,
        pairs=True,
        dtype=dtype,
        value_dtype=value_dtype,
        sorted_flag=sorted_flag,
        tie_break="lowest_index",
        source=source,
        valid_items=tile,
        cases=[(1, tile), (7, 91), (25, 91), (91, 91), (tile, tile)],
    )


@pytest.mark.parametrize("mode", ("min", "max"))
@pytest.mark.parametrize("sorted_flag", (False, True))
def test_lowest_index_non_monotonic_and_duplicate_values(mode, sorted_flag):
    """Break equal-key ties by smallest integer value, then tile position."""

    tile, blocks = 64, 2
    size = tile * blocks
    keys = np.tile(np.array([4, 1, 4, 1, 7, 4, 1, 7], dtype=np.int32), 16)
    # Include negative indices, INT32 extremes, reversed order, and duplicate
    # (key, value) pairs so both value ranking and tile-position fallback run.
    base_vals = np.array(
        [
            200,
            (1 << 31) - 1,
            -50,
            42,
            10,
            -50,
            -(1 << 31),
            10,
        ],
        dtype=np.int32,
    )
    values = np.tile(base_vals, 16)
    assert len(keys) == size and len(values) == size
    _run(
        mode=mode,
        pairs=True,
        dtype=np.int32,
        value_dtype=np.int32,
        threads=32,
        items_per_thread=2,
        blocks=blocks,
        sorted_flag=sorted_flag,
        tie_break="lowest_index",
        source=keys,
        values_source=values,
        valid_items=tile,
        cases=[(3, 53), (9, 53), (17, tile)],
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("mode", ("min", "max"))
@pytest.mark.parametrize("sorted_flag", (False, True))
def test_lowest_index_signed_zero_ties_preserve_winning_bits(
    dtype, mode, sorted_flag
):
    """Treat -0.0 and +0.0 as equal keys while keeping the winning zero bits."""

    tile, blocks = 64, 2
    nonzero = 2.0 if mode == "min" else -2.0
    pattern = np.array([nonzero, +0.0, -0.0, +0.0, -0.0, nonzero], dtype=dtype)
    keys = np.resize(pattern, tile * blocks)
    # Reverse index payload so later tile positions carry smaller global IDs.
    values = np.tile(np.arange(tile - 1, -1, -1, dtype=np.int32), blocks)
    _run(
        mode=mode,
        pairs=True,
        dtype=dtype,
        value_dtype=np.int32,
        threads=32,
        items_per_thread=2,
        blocks=blocks,
        sorted_flag=sorted_flag,
        tie_break="lowest_index",
        source=keys,
        values_source=values,
        valid_items=tile,
        cases=[(3, 47), (7, 47), (15, tile)],
    )


@pytest.mark.parametrize("mode", ("min", "max"))
@pytest.mark.parametrize("sorted_flag", (False, True))
def test_lowest_index_equal_values_choose_first_zero(mode, sorted_flag):
    """Each block's first zero has the opposite sign to every later zero."""

    keys = np.zeros((2, 64), dtype=np.float32)
    keys[0, 0] = -0.0
    keys[1, 1:] = -0.0
    _run(
        mode=mode,
        dtype=np.float32,
        value_dtype=np.int32,
        threads=64,
        items_per_thread=1,
        sorted_flag=sorted_flag,
        tie_break="lowest_index",
        source=keys.ravel(),
        values_source=np.zeros(keys.size, dtype=np.int32),
        valid_items=64,
        k=1,
    )
