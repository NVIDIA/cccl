# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check IEEE-754 ordered-key examples and exact bit-level total ordering."""

import cutlass
import ml_dtypes
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime_support import cutlass_dtype, device_array

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


def _host_to_ordered_bits(
    raw_bits: np.ndarray, *, signed_zero: bool
) -> np.ndarray:
    """Reference IEEE-754 totalOrder unsigned encoding on raw bit arrays."""

    width = raw_bits.dtype.itemsize * 8
    uint_dtype = raw_bits.dtype
    high_bit = uint_dtype.type(1 << (width - 1))
    mag_mask = uint_dtype.type((1 << (width - 1)) - 1)
    all_ones = uint_dtype.type((1 << width) - 1)
    bits = raw_bits.copy()
    if not signed_zero:
        bits = np.where((bits & mag_mask) == 0, uint_dtype.type(0), bits)
    negative = (bits & high_bit) != 0
    return np.where(negative, bits ^ all_ones, bits ^ high_bit)


def test_ordered_key_documentation_example():
    # cutlass-ordered-key-example-begin
    from cutlass import cute

    import cuda.coop.cutlass as coop

    @cute.kernel
    def rank_ordered_floats(
        source: cute.Pointer,
        ranks_out: cute.Pointer,
        restored_out: cute.Pointer,
    ):
        block = coop.this_block()
        keys = coop.load(block, source, items_per_thread=2)
        ordered = coop.to_ordered_key(keys, signed_zero=False)
        ranks = coop.radix_rank_keys(block, ordered, begin_bit=28, radix_bits=4)
        restored = coop.from_ordered_key(ordered)
        coop.store(block, ranks_out, ranks)
        coop.store(block, restored_out, restored)

    @cute.jit
    def launch(
        source: cute.Pointer,
        ranks_out: cute.Pointer,
        restored_out: cute.Pointer,
    ):
        rank_ordered_floats(source, ranks_out, restored_out).launch(
            grid=1, block=64
        )

    # cutlass-ordered-key-example-end
    values = np.linspace(-32.0, 31.5, 128, dtype=np.float32)
    values[5] = -0.0
    values[6] = 0.0
    ranks = np.full(128, -1, dtype=np.int32)
    restored = np.full(128, np.nan, dtype=np.float32)
    with (
        device_array(values) as src,
        device_array(ranks) as r_out,
        device_array(restored) as f_out,
    ):
        launch(src, r_out, f_out)

    expected_ord = _host_to_ordered_bits(
        values.view(np.uint32), signed_zero=False
    )
    high_digits = (expected_ord >> np.uint32(28)) & np.uint32(0xF)
    stable_order = np.argsort(high_digits, kind="stable")
    expected_ranks = np.empty_like(ranks)
    expected_ranks[stable_order] = np.arange(len(values), dtype=np.int32)
    np.testing.assert_array_equal(ranks, expected_ranks)
    np.testing.assert_array_equal(restored, values)
    assert restored.view(np.uint32)[5] == np.uint32(0)


@pytest.mark.parametrize(
    "float_dtype,uint_dtype,ordered_raw_patterns",
    (
        (
            np.dtype(np.float16),
            np.dtype(np.uint16),
            [
                0xFFFF,  # -qNaN (max payload)
                0xFE01,  # -qNaN
                0xFC01,  # -sNaN (signaling bit preserved)
                0xFC00,  # -inf
                0xFBFF,  # -max normal
                0xBC00,  # -1.0
                0x8400,  # -min normal
                0x8001,  # -min subnormal
                0x8000,  # -0.0
                0x0000,  # +0.0
                0x0001,  # +min subnormal
                0x0400,  # +min normal
                0x3C00,  # +1.0
                0x7BFF,  # +max normal
                0x7C00,  # +inf
                0x7C01,  # +sNaN (signaling bit preserved)
                0x7E01,  # +qNaN
                0x7FFF,  # +qNaN (max payload)
            ],
        ),
        (
            np.dtype(ml_dtypes.bfloat16),
            np.dtype(np.uint16),
            [
                0xFFFF,  # -qNaN
                0xFF81,  # -sNaN
                0xFF80,  # -inf
                0xFF7F,  # -max normal
                0xBF80,  # -1.0
                0x8080,  # -min normal
                0x8001,  # -min subnormal
                0x8000,  # -0.0
                0x0000,  # +0.0
                0x0001,  # +min subnormal
                0x0080,  # +min normal
                0x3F80,  # +1.0
                0x7F7F,  # +max normal
                0x7F80,  # +inf
                0x7F81,  # +sNaN
                0x7FFF,  # +qNaN
            ],
        ),
        (
            np.dtype(np.float32),
            np.dtype(np.uint32),
            [
                0xFFFFFFFF,  # -qNaN
                0xFF800001,  # -sNaN
                0xFF800000,  # -inf
                0xFF7FFFFF,  # -max normal
                0xBF800000,  # -1.0
                0x80800000,  # -min normal
                0x80000001,  # -min subnormal
                0x80000000,  # -0.0
                0x00000000,  # +0.0
                0x00000001,  # +min subnormal
                0x00800000,  # +min normal
                0x3F800000,  # +1.0
                0x7F7FFFFF,  # +max normal
                0x7F800000,  # +inf
                0x7F800001,  # +sNaN
                0x7FFFFFFF,  # +qNaN
            ],
        ),
        (
            np.dtype(np.float64),
            np.dtype(np.uint64),
            [
                0xFFFFFFFFFFFFFFFF,  # -qNaN
                0xFFF0000000000001,  # -sNaN
                0xFFF0000000000000,  # -inf
                0xFFEFFFFFFFFFFFFF,  # -max normal
                0xBFF0000000000000,  # -1.0
                0x8010000000000000,  # -min normal
                0x8000000000000001,  # -min subnormal
                0x8000000000000000,  # -0.0
                0x0000000000000000,  # +0.0
                0x0000000000000001,  # +min subnormal
                0x0010000000000000,  # +min normal
                0x3FF0000000000000,  # +1.0
                0x7FEFFFFFFFFFFFFF,  # +max normal
                0x7FF0000000000000,  # +inf
                0x7FF0000000000001,  # +sNaN
                0x7FFFFFFFFFFFFFFF,  # +qNaN
            ],
        ),
    ),
)
@pytest.mark.parametrize("signed_zero", (True, False))
def test_ieee754_total_order_and_bit_exact_roundtrip(
    float_dtype, uint_dtype, ordered_raw_patterns, signed_zero
):
    """Verify strict IEEE-754 totalOrder monotonicity and sNaN/zero fidelity."""

    f_type = cutlass_dtype(float_dtype)
    u_type = cutlass_dtype(uint_dtype)
    needs_dtype = u_type is cutlass.Uint16
    raw_in = np.array(ordered_raw_patterns, dtype=uint_dtype)
    # Pad to 32 elements (1 warp × 2 items/thread on 16 threads).
    padded_raw = np.pad(raw_in, (0, 32 - len(raw_in)), mode="edge")
    floats_in = padded_raw.view(float_dtype)
    ordered_payload_out = np.zeros_like(padded_raw)
    ordered_scalar_out = np.zeros_like(padded_raw)
    restored_payload_raw = np.zeros_like(padded_raw)
    restored_scalar_raw = np.zeros_like(padded_raw)

    @cute.kernel
    def kernel(
        src_ptr: cute.Pointer,
        ord_payload_ptr: cute.Pointer,
        ord_scalar_ptr: cute.Pointer,
        back_payload_ptr: cute.Pointer,
        back_scalar_ptr: cute.Pointer,
    ):
        block = coop.this_block()
        src_f = cute.recast_tensor(
            cute.make_tensor(src_ptr, cute.make_layout(32)), f_type
        )
        ord_p = cute.recast_tensor(
            cute.make_tensor(ord_payload_ptr, cute.make_layout(32)), u_type
        )
        ord_s = cute.recast_tensor(
            cute.make_tensor(ord_scalar_ptr, cute.make_layout(32)), u_type
        )
        back_p = cute.recast_tensor(
            cute.make_tensor(back_payload_ptr, cute.make_layout(32)), f_type
        )
        back_s = cute.recast_tensor(
            cute.make_tensor(back_scalar_ptr, cute.make_layout(32)), f_type
        )
        loaded = coop.load(block, src_f, items_per_thread=2)
        ord_td = coop.to_ordered_key(loaded, signed_zero=signed_zero)
        if cutlass.const_expr(needs_dtype):
            back_td = coop.from_ordered_key(ord_td, dtype=f_type)
        else:
            back_td = coop.from_ordered_key(ord_td)
        coop.store(block, ord_p, ord_td)
        coop.store(block, back_p, back_td)

        tid = block.rank()
        for i in cutlass.range_constexpr(2):
            idx = tid * 2 + i
            u_val = coop.to_ordered_key(loaded[i], signed_zero=signed_zero)
            ord_s[idx] = u_val
            if cutlass.const_expr(needs_dtype):
                back_s[idx] = coop.from_ordered_key(u_val, f_type)
            else:
                back_s[idx] = coop.from_ordered_key(u_val)

    @cute.jit
    def launch(
        src_ptr: cute.Pointer,
        ord_payload_ptr: cute.Pointer,
        ord_scalar_ptr: cute.Pointer,
        back_payload_ptr: cute.Pointer,
        back_scalar_ptr: cute.Pointer,
    ):
        kernel(
            src_ptr,
            ord_payload_ptr,
            ord_scalar_ptr,
            back_payload_ptr,
            back_scalar_ptr,
        ).launch(grid=1, block=16)

    with (
        device_array(floats_in) as d_src,
        device_array(ordered_payload_out) as d_ord_p,
        device_array(ordered_scalar_out) as d_ord_s,
        device_array(restored_payload_raw.view(float_dtype)) as d_back_p,
        device_array(restored_scalar_raw.view(float_dtype)) as d_back_s,
    ):
        launch(d_src, d_ord_p, d_ord_s, d_back_p, d_back_s)

    n = len(raw_in)
    expected_ord = _host_to_ordered_bits(raw_in, signed_zero=signed_zero)
    np.testing.assert_array_equal(ordered_payload_out[:n], expected_ord)
    np.testing.assert_array_equal(ordered_scalar_out[:n], expected_ord)

    if signed_zero:
        # Strict total order across all test patterns and lossless bit recovery.
        assert np.all(expected_ord[:-1] < expected_ord[1:])
        np.testing.assert_array_equal(restored_payload_raw[:n], raw_in)
        np.testing.assert_array_equal(restored_scalar_raw[:n], raw_in)
    else:
        # Non-zero order stays strict, while -0.0 and +0.0 map to +0.0's key.
        width = uint_dtype.itemsize * 8
        minus_zero = uint_dtype.type(1 << (width - 1))
        expected_raw = np.where(
            raw_in == minus_zero, uint_dtype.type(0), raw_in
        )
        assert np.all(expected_ord[:-1] <= expected_ord[1:])
        assert np.sum(expected_ord[:-1] == expected_ord[1:]) == 1
        np.testing.assert_array_equal(restored_payload_raw[:n], expected_raw)
        np.testing.assert_array_equal(restored_scalar_raw[:n], expected_raw)


def test_literal_signed_zero_constants_preserve_sign_in_trace():
    """Ensure literal -0.0 and +0.0 in the same trace do not share IR bits."""

    observed = np.zeros(8, dtype=np.uint64)

    @cute.kernel
    def kernel(out_ptr: cute.Pointer):
        out = cute.make_tensor(out_ptr, cute.make_layout(8))
        out[0] = cutlass.Uint64(coop.to_ordered_key(cutlass.Float16(-0.0)))
        out[1] = cutlass.Uint64(coop.to_ordered_key(cutlass.Float16(0.0)))
        out[2] = cutlass.Uint64(coop.to_ordered_key(cutlass.BFloat16(-0.0)))
        out[3] = cutlass.Uint64(coop.to_ordered_key(cutlass.BFloat16(0.0)))
        out[4] = cutlass.Uint64(coop.to_ordered_key(cutlass.Float32(-0.0)))
        out[5] = cutlass.Uint64(coop.to_ordered_key(cutlass.Float32(0.0)))
        out[6] = cutlass.Uint64(coop.to_ordered_key(cutlass.Float64(-0.0)))
        out[7] = cutlass.Uint64(coop.to_ordered_key(cutlass.Float64(0.0)))

    @cute.jit
    def launch(out_ptr: cute.Pointer):
        kernel(out_ptr).launch(grid=1, block=1)

    with device_array(observed) as d_out:
        launch(d_out)

    assert observed[0] == 0x7FFF and observed[1] == 0x8000
    assert observed[2] == 0x7FFF and observed[3] == 0x8000
    assert observed[4] == 0x7FFFFFFF and observed[5] == 0x80000000
    assert (
        observed[6] == 0x7FFFFFFFFFFFFFFF and observed[7] == 0x8000000000000000
    )
