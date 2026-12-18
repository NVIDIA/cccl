# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exercise host scalar selectors and floating prefix semantics on device."""

import cutlass
import ml_dtypes
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime_support import FLOAT_DTYPES, cutlass_dtype, device_array

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize(
    "value", (np.int16(-3), np.uint8(3), np.int32(3), np.float32(0.5))
)
def test_numpy_scalar_reduction(value):
    @cute.kernel
    def kernel(destination: cute.Pointer):
        total = coop.sum(coop.this_warp(), value)
        if cute.arch.thread_idx()[0] == 0:
            cute.make_tensor(destination, cute.make_layout(1))[0] = (
                cutlass.Float64(total)
            )

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    observed = np.zeros(1, dtype=np.float64)
    with device_array(observed) as destination:
        launch(destination)
    assert observed[0] == float(value) * 32


@pytest.mark.parametrize(
    "operation,seed",
    (
        ("min", np.float32(np.inf)),
        ("max", np.float32(-np.inf)),
        ("sum", np.float32(np.nan)),
    ),
)
def test_typed_nonfinite_scan_seed(operation, seed):
    @cute.kernel
    def kernel(destination: cute.Pointer):
        thread = cute.arch.thread_idx()[0]
        result = coop.exclusive_scan(
            coop.this_block(),
            cutlass.Float32(thread + 1),
            scan_op=operation,
            initial_value=seed,
        )
        cute.make_tensor(destination, cute.make_layout(32))[thread] = result

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    observed = np.zeros(32, dtype=np.float32)
    with device_array(observed) as destination:
        launch(destination)
    if operation == "sum":
        assert np.isnan(observed).all()
    elif operation == "min":
        np.testing.assert_array_equal(observed, np.r_[np.inf, np.ones(31)])
    else:
        np.testing.assert_array_equal(
            observed, np.r_[-np.inf, np.arange(1, 32)]
        )


@pytest.mark.parametrize(
    "dtype,bits", ((np.float16, 0xFC21), (ml_dtypes.bfloat16, 0xFF91))
)
def test_host_float16_bits(dtype, bits):
    """Preserve signaling NaNs and distinguish signed zeros while tracing."""

    key = np.uint16(bits).view(dtype)
    positive_zero, negative_zero = dtype(0.0), dtype(-0.0)
    value_type = cutlass_dtype(dtype)

    @cute.kernel
    def kernel(destination: cute.Pointer):
        group = coop.this_block()
        coop.store(group, destination, key)
        ordered = coop.radix_sort_keys(group, key)
        coop.store(group, destination, ordered, offset=32)
        payload = coop.ThreadData.from_fn(1, lambda i: key, dtype=value_type)
        coop.store(group, destination, payload, offset=64)
        tensor = coop.ThreadData.from_values(key).to_register_tensor(
            dtype=value_type
        )
        coop.store(group, destination, tensor, offset=96)
        coop.store(group, destination, positive_zero, offset=128)
        coop.store(group, destination, negative_zero, offset=160)
        zeros = coop.ThreadData.from_values(-0.0, 0.0, dtype=value_type)
        coop.store(group, destination, zeros, offset=192)

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    observed = np.ones(256, dtype=dtype)
    with device_array(observed) as destination:
        launch(destination)
    expected = np.repeat([bits, bits, bits, bits, 0, 0x8000], 32)
    np.testing.assert_array_equal(observed[:192].view(np.uint16), expected)
    np.testing.assert_array_equal(
        observed[192:].view(np.uint16), np.tile([0x8000, 0], 32)
    )


def test_bfloat16_partial_load_default():
    default = ml_dtypes.bfloat16(1.5)

    @cute.kernel
    def kernel(memory: cute.Pointer):
        group = coop.this_block()
        payload = coop.load(
            group,
            memory,
            items_per_thread=1,
            valid_items=28,
            oob_default=default,
        )
        coop.store(group, memory, payload)

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=32)

    observed = np.ones(32, dtype=ml_dtypes.bfloat16)
    with device_array(observed) as memory:
        launch(memory)
    np.testing.assert_array_equal(observed[:28], 1)
    np.testing.assert_array_equal(observed[28:], default)


@pytest.mark.parametrize("pairs", (False, True))
def test_numpy_radix_bounds(pairs):
    @cute.kernel
    def kernel(destination: cute.Pointer):
        thread = cute.arch.thread_idx()[0]
        value = cutlass.Int32(31 - thread)
        if cutlass.const_expr(pairs):
            result, original = coop.radix_sort_pairs(
                coop.this_block(),
                value,
                cutlass.Int32(thread),
                begin_bit=np.int32(0),
                end_bit=np.int64(5),
            )
            output = cute.make_tensor(destination, cute.make_layout(64))
            output[32 + thread] = original
        else:
            result = coop.radix_sort_keys(
                coop.this_block(),
                value,
                begin_bit=np.int32(0),
                end_bit=np.int64(5),
            )
            output = cute.make_tensor(destination, cute.make_layout(64))
        output[thread] = result

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    observed = np.zeros(64, dtype=np.int32)
    with device_array(observed) as destination:
        launch(destination)
    np.testing.assert_array_equal(observed[:32], np.arange(32))
    if pairs:
        np.testing.assert_array_equal(observed[32:], np.arange(31, -1, -1))


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("operation", ("min", "max"))
@pytest.mark.parametrize("group_kind", ("warp", "logical", "block"))
@pytest.mark.parametrize("runtime", (False, True))
def test_nan_only_valid_prefix(dtype, operation, group_kind, runtime):
    value_type = cutlass_dtype(dtype)

    @cute.kernel
    def kernel(destination: cute.Pointer, count: cutlass.Int32):
        thread = cute.arch.thread_idx()[0]
        if cutlass.const_expr(group_kind == "warp"):
            group = coop.this_warp()
        elif cutlass.const_expr(group_kind == "logical"):
            group = coop.this_warp().group_by(8)
        else:
            group = coop.this_block()
        value = value_type(float("nan"))
        if cutlass.const_expr(runtime):
            result = coop.reduce(
                group, value, binary_op=operation, valid_items=count
            )
        else:
            result = coop.reduce(
                group, value, binary_op=operation, valid_items=4
            )
        if thread == 0:
            cute.make_tensor(destination, cute.make_layout(1))[0] = result

    @cute.jit
    def launch(destination: cute.Pointer, count: cutlass.Int32):
        kernel(destination, count).launch(grid=1, block=64)

    observed = np.zeros(1, dtype=dtype)
    with device_array(observed) as destination:
        launch(destination, cutlass.Int32(4))
    assert np.isnan(observed[0])


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("operation", ("min", "max"))
@pytest.mark.parametrize("group_kind", ("warp", "logical", "block"))
def test_number_wins_over_nan(dtype, operation, group_kind):
    """Reduce and scan with ``fmin`` and ``fmax`` semantics."""

    @cute.kernel
    def kernel(source: cute.Pointer, destination: cute.Pointer):
        thread = cute.arch.thread_idx()[0]
        if cutlass.const_expr(group_kind == "warp"):
            group = coop.this_warp()
        elif cutlass.const_expr(group_kind == "logical"):
            group = coop.this_warp().group_by(8)
        else:
            group = coop.this_block()
        value = cute.make_tensor(source, cute.make_layout(64))[thread]
        total = coop.reduce(group, value, binary_op=operation)
        prefix = coop.reduce(group, value, binary_op=operation, valid_items=5)
        output = cute.make_tensor(destination, cute.make_layout(192))
        output[thread] = coop.inclusive_scan(group, value, scan_op=operation)
        if group.rank() == 0:
            output[64 + thread] = total
            output[128 + thread] = prefix

    @cute.jit
    def launch(source: cute.Pointer, destination: cute.Pointer):
        kernel(source, destination).launch(grid=1, block=64)

    # The full reduction must pick a value outside the first five lanes.
    source = np.arange(64).astype(dtype)
    if operation == "min":
        source = -source
    source[::3] = np.nan
    observed = np.zeros(192, dtype=dtype)
    with device_array(source) as src, device_array(observed) as dst:
        launch(src, dst)
    width = {"warp": 32, "logical": 8, "block": 64}[group_kind]
    rows = source.astype(np.float64).reshape(-1, width)
    function = np.fmin if operation == "min" else np.fmax
    np.testing.assert_array_equal(
        observed[:64].astype(np.float64),
        function.accumulate(rows, axis=1).reshape(-1),
    )
    np.testing.assert_array_equal(
        observed[64:128:width].astype(np.float64), function.reduce(rows, axis=1)
    )
    np.testing.assert_array_equal(
        observed[128::width].astype(np.float64),
        function.reduce(rows[:, :5], axis=1),
    )


@pytest.mark.parametrize("region", ("branch", "loop"))
def test_scan_aggregate_explicit_copy(region):
    @cute.kernel
    def kernel(destination: cute.Pointer, count: cutlass.Int32):
        thread = cute.arch.thread_idx()[0]
        aggregate = coop.ThreadData.from_values(cutlass.Int32(0))
        total = cutlass.Int32(0)
        if cutlass.const_expr(region == "loop"):
            for _ in cutlass.range(count):
                total = total + aggregate[0]
                temporary = coop.ThreadData(1)
                coop.inclusive_sum(
                    coop.this_block(),
                    cutlass.Int32(thread + 1),
                    aggregate_output=temporary,
                )
                aggregate[0] = temporary[0]
        else:
            if count > 0:
                temporary = coop.ThreadData(1)
                coop.inclusive_sum(
                    coop.this_block(),
                    cutlass.Int32(thread + 1),
                    aggregate_output=temporary,
                )
                aggregate[0] = temporary[0]
            total = aggregate[0]
        cute.make_tensor(destination, cute.make_layout(32))[thread] = total

    @cute.jit
    def launch(destination: cute.Pointer, count: cutlass.Int32):
        kernel(destination, count).launch(grid=1, block=32)

    observed = np.zeros(32, dtype=np.int32)
    with device_array(observed) as destination:
        launch(destination, cutlass.Int32(3))
    np.testing.assert_array_equal(observed, 1056 if region == "loop" else 528)


@pytest.mark.parametrize("payload", (False, True))
def test_numpy_scalar_store(payload):
    value = np.uint32(0xFEDCBA98)

    @cute.kernel
    def kernel(destination: cute.Pointer):
        if cutlass.const_expr(payload):
            coop.store(
                coop.this_block(),
                destination,
                coop.ThreadData.from_values(value),
                dtype=cutlass.Uint32,
            )
        else:
            coop.store(
                coop.this_block(), destination, value, dtype=cutlass.Uint32
            )

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    observed = np.zeros(32, dtype=np.uint32)
    with device_array(observed) as destination:
        launch(destination)
    np.testing.assert_array_equal(observed, np.full_like(observed, value))
