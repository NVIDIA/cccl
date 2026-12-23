# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the scalar returned to each member of a warp reduction."""

import cutlass
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime_support import (
    FLOAT_DTYPES,
    NUMPY_DTYPES,
    cutlass_dtype,
    device_array,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize("width", (1, 2, 4, 8, 16, 17, 24, 31, 32))
def test_broadcast_members(width):
    """Only members call. Even members past the dynamic count get a result."""

    @cute.kernel
    def kernel(output: cute.Pointer, count: cutlass.Int32):
        thread = coop.this_block().rank_as(int)
        lanes = coop.this_warp().group_by(width, exhaustive=False)
        if lanes.is_member():
            output[thread] = coop.sum(lanes, thread, broadcast=True)
            output[64 + thread] = coop.reduce(
                lanes,
                thread,
                binary_op="max",
                valid_items=count,
                broadcast=True,
            )

    @cute.jit
    def launch(output: cute.Pointer, count: cutlass.Int32):
        kernel(output, count).launch(grid=1, block=(8, 4, 2))

    count = max(width - 2, 1)
    observed = np.full(128, -1, dtype=np.int32)
    expected = observed.copy().reshape(2, 64)
    for warp in range(2):
        for group in range(32 // width):
            start = warp * 32 + group * width
            members = slice(start, start + width)
            expected[0, members] = sum(range(start, start + width))
            expected[1, members] = start + count - 1
    with device_array(observed) as output:
        launch(output, count)
    np.testing.assert_array_equal(observed, expected.ravel())


@pytest.mark.parametrize("dtype", NUMPY_DTYPES)
def test_broadcast_payload_dtype(dtype):
    """Feed a broadcast scalar to a second reduction without a cast."""
    value_type = cutlass_dtype(dtype)

    @cute.kernel
    def kernel(source: cute.Pointer, output: cute.Pointer):
        thread = coop.this_block().rank()
        lanes = coop.this_warp().group_by(8)
        # CuTe pointer arguments lose integer signedness.
        inputs = cute.recast_tensor(
            cute.make_tensor(source, cute.make_layout(128)), value_type
        )
        outputs = cute.recast_tensor(
            cute.make_tensor(output, cute.make_layout(128)), value_type
        )
        values = coop.load(lanes, inputs, items_per_thread=2)
        total = coop.sum(lanes, values, broadcast=True)
        assert isinstance(total, value_type)
        outputs[thread] = total
        largest = coop.reduce(
            coop.this_warp(),
            total,
            binary_op="max",
            valid_items=24,
            broadcast=True,
        )
        assert isinstance(largest, value_type)
        outputs[64 + thread] = largest

    @cute.jit
    def launch(source: cute.Pointer, output: cute.Pointer):
        kernel(source, output).launch(grid=1, block=64)

    values = np.repeat(np.arange(8), 16).astype(dtype)
    observed = np.zeros(128, dtype=dtype)
    with device_array(values) as src, device_array(observed) as dst:
        launch(src, dst)
    totals = np.repeat(np.arange(8) * 16, 8)
    np.testing.assert_array_equal(observed[:64], totals)
    np.testing.assert_array_equal(observed[64:], np.repeat([32, 96], 32))


@pytest.mark.parametrize("valid", (None, 5))
def test_broadcast_and_scan_aggregate(valid):
    """Only alternate groups participate. Compare every lane and each root."""

    @cute.kernel
    def kernel(output: cute.Pointer):
        thread = coop.this_block().rank_as(int)
        lanes = coop.this_warp().group_by(8)
        if lanes.rank("warp") % 2 == 1:
            root = coop.sum(lanes, thread, valid_items=valid)
            total = coop.sum(lanes, thread, valid_items=valid, broadcast=True)
            aggregate = coop.ThreadData(1)
            coop.inclusive_sum(
                lanes, thread, valid_items=valid, aggregate_output=aggregate
            )
            output[thread] = total
            output[64 + thread] = aggregate[0]
            if lanes.rank() == 0:
                output[128 + thread] = root

    @cute.jit
    def launch(output: cute.Pointer):
        kernel(output).launch(grid=1, block=64)

    observed = np.full(192, -1, dtype=np.int32)
    expected = observed.copy().reshape(3, 8, 8)
    totals = np.arange(64).reshape(-1, 8)[:, :valid].sum(axis=1)
    expected[:2, 1::2] = totals[1::2, None]
    expected[2, 1::2, 0] = totals[1::2]
    with device_array(observed) as output:
        launch(output)
    np.testing.assert_array_equal(observed, expected.ravel())


def test_broadcast_preserves_lane_order():
    """Selecting the right operand is associative and order-sensitive."""

    @cute.jit
    def last(a, b) -> cutlass.Int32:
        return b

    op = coop.compile_operator(last, cutlass.Int32)

    @cute.kernel
    def kernel(output: cute.Pointer):
        thread = coop.this_block().rank_as(int)
        output[thread] = coop.reduce(
            coop.this_warp(), thread, binary_op=op, broadcast=True
        )

    @cute.jit
    def launch(output: cute.Pointer):
        kernel(output).launch(grid=1, block=64)

    observed = np.full(64, -1, dtype=np.int32)
    with device_array(observed) as output:
        launch(output)
    np.testing.assert_array_equal(observed, np.repeat([31, 63], 32))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_broadcast_min_max(dtype):
    """Every lane agrees on zero's sign and on groups containing NaNs."""

    @cute.kernel
    def kernel(source: cute.Pointer, output: cute.Pointer):
        lane = coop.this_warp().rank()
        group = coop.this_warp().group_by(8)
        value = source[lane]
        output[lane] = coop.reduce(
            group, value, binary_op="min", broadcast=True
        )
        output[32 + lane] = coop.reduce(
            group, value, binary_op="max", broadcast=True
        )

    @cute.jit
    def launch(source: cute.Pointer, output: cute.Pointer):
        kernel(source, output).launch(grid=1, block=32)

    values = np.array(
        [0.0, -0.0] * 4
        + [-0.0, 0.0] * 4
        + [np.nan, 3, -1, 2] * 2
        + [np.nan] * 8,
        dtype=dtype,
    )
    observed = np.empty(64, dtype=dtype)
    with device_array(values) as src, device_array(observed) as dst:
        launch(src, dst)
    results = observed.astype(np.float64).reshape(2, 4, 8)
    np.testing.assert_array_equal(results[:, :2], 0)
    signs = np.signbit(results[:, :2])
    np.testing.assert_array_equal(signs, np.repeat(signs[:, :, :1], 8, axis=2))
    np.testing.assert_array_equal(results[0, 2], -1)
    np.testing.assert_array_equal(results[1, 2], 3)
    assert np.isnan(results[:, 3]).all()
