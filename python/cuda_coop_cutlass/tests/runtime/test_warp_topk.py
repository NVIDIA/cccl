# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check sorted striped ownership and independent logical-warp counts."""

import cutlass
import ml_dtypes
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime.test_topk import _assert_bits, _bit_counts
from tests.runtime_support import cutlass_dtype, device_array, is_float_dtype

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize(
    "width,items,mode,pairs,max_k,partial,dtype",
    [
        (32, 3, "min", False, None, False, np.uint64),
        (16, 4, "max", True, 16, False, np.uint64),
        (8, 4, "min", True, 24, True, np.float32),
        (4, 3, "max", False, None, True, np.uint64),
        (32, 2, "min", False, None, False, np.float16),
        (32, 2, "min", True, None, False, np.float16),
        (8, 2, "max", False, 8, True, ml_dtypes.bfloat16),
        (8, 2, "max", True, 8, True, ml_dtypes.bfloat16),
    ],
)
def test_striped_selection(width, items, mode, pairs, max_k, partial, dtype):
    _run_warp_selection(width, items, mode, pairs, max_k, partial, dtype=dtype)


def _run_warp_selection(
    width, items, mode, pairs, max_k, partial, *, dtype=np.uint64, controls=None
):
    tile = width * items
    groups = 64 // width
    key_type = cutlass_dtype(dtype)
    # Cross the two 16-bit formats to exercise independent key/value ABIs.
    value_dtype = {
        np.float16: ml_dtypes.bfloat16,
        ml_dtypes.bfloat16: np.float16,
    }.get(dtype, np.int32)
    value_type = cutlass_dtype(value_dtype)
    # Fractional floating-point IDs include -0.0 at source index zero.
    id_scale = -0.5 if is_float_dtype(value_dtype) else 1
    # Exercise width rounding, including the 64-to-16 MiniMax shape.
    static_k = width if max_k else width + 1
    operation = getattr(coop, f"topk_{mode}_{'pairs' if pairs else 'keys'}")

    @cute.kernel
    def select(
        source: cute.Pointer,
        output: cute.Pointer,
        indices: cute.Pointer,
        preserved: cute.Pointer,
        counts: cute.Pointer,
    ):
        thread, _, _ = cute.arch.thread_idx()
        group_id, lane = thread // width, thread % width
        group = coop.this_warp()
        if cutlass.const_expr(width < 32):
            group = group.group_by(width)
        offset = group_id * tile
        layout = cute.make_layout(groups * tile)
        src = cute.recast_tensor(cute.make_tensor(source, layout), key_type)
        out = cute.recast_tensor(cute.make_tensor(output, layout), key_type)
        assoc = cute.recast_tensor(
            cute.make_tensor(indices, layout), value_type
        )
        saved = cute.recast_tensor(
            cute.make_tensor(preserved, layout), key_type
        )
        bounds = cute.recast_tensor(
            cute.make_tensor(counts, cute.make_layout(groups * 2)),
            cutlass.Int64,
        )
        keys = coop.ThreadData(items, dtype=key_type)
        ids = coop.ThreadData(items, dtype=value_type)
        for i in cutlass.range_constexpr(items):
            index = i * width + lane
            keys[i] = src[offset + index]
            ids[i] = value_type(index) * value_type(id_scale)
        if cutlass.const_expr(partial):
            k = bounds[group_id * 2]
            valid = bounds[group_id * 2 + 1]
            selected = min(k, valid)
        else:
            k = static_k
            valid = None
            selected = static_k
        if cutlass.const_expr(pairs):
            result, payload = operation(
                group, keys, ids, k=k, max_k=max_k, valid_items=valid
            )
        else:
            result = operation(group, keys, k=k, max_k=max_k, valid_items=valid)
        for i in cutlass.range_constexpr(items):
            index = i * width + lane
            saved[offset + index] = keys[i]
            if index < selected:
                out[offset + index] = result[i]
                if cutlass.const_expr(pairs):
                    assoc[offset + index] = payload[i]

    @cute.jit
    def launch(
        source: cute.Pointer,
        output: cute.Pointer,
        indices: cute.Pointer,
        preserved: cute.Pointer,
        counts: cute.Pointer,
    ):
        select(source, output, indices, preserved, counts).launch(
            grid=1, block=64
        )

    if is_float_dtype(dtype):
        # Keep both signs of zero and repeated negative keys in valid prefixes.
        pattern = np.array([-2.0, 0.0, -0.0, 1.0, -1.0, -2.0], dtype=dtype)
        original = np.resize(pattern, groups * tile)
    else:
        # Ties cross lanes and registers. The high bit checks unsigned ranking.
        original = (np.arange(groups * tile, dtype=dtype) * 7 % 11) + np.uint64(
            1 << 63
        )
    output = np.zeros_like(original)
    preserved = np.zeros_like(original)
    indices = np.full(len(original), -1, dtype=value_dtype)
    bound = max_k or tile
    if controls is None:
        controls = [
            (0, tile),
            (bound, 0),
            (bound, width - 1),
            (bound, tile - 1),
        ]
    counts = np.array(
        [controls[g % len(controls)] for g in range(groups)], dtype=np.int64
    )
    with (
        device_array(original.copy()) as src,
        device_array(output) as out,
        device_array(indices) as ids,
        device_array(preserved) as saved,
        device_array(counts) as ctl,
    ):
        launch(src, out, ids, saved, ctl)

    _assert_bits(preserved, original)
    for g in range(groups):
        k, valid = counts[g] if partial else (static_k, tile)
        n = min(k, valid)
        start = g * tile
        candidates = original[start : start + valid]
        ordered = np.sort(candidates)
        expected = ordered if mode == "min" else ordered[::-1]
        actual = output[start : start + n]
        np.testing.assert_array_equal(actual, expected[:n])
        assert not (_bit_counts(actual) - _bit_counts(candidates))
        if pairs:
            values = indices[start : start + n]
            winners = (values.astype(np.float64) / id_scale).astype(np.int64)
            _assert_bits(
                values, winners.astype(value_dtype) * value_dtype(id_scale)
            )
            assert len(np.unique(winners)) == n
            assert np.all((0 <= winners) & (winners < valid))
            _assert_bits(actual, candidates[winners])
