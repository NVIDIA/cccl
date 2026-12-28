# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check radix ordering, stable ranks, exact key bits, and input preservation.

Host checks transform keys into ordered digits before selecting the bit
window. Stable permutations distinguish equal digits by input order. Byte
comparisons detect changes to NaN payloads and signed zeros that numeric
equality cannot distinguish. Blocks must produce independent tile results.
"""

from contextlib import ExitStack
from itertools import product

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

_INTEGER_KEYS = (np.int32, np.uint32, np.int64, np.uint64)


def _keys(dtype, size):
    """Build keys with numeric boundaries and repeated bit patterns.

    Integer inputs include repeated extrema. Floating inputs include signed
    zeros, infinities, finite extrema, and distinct NaN payloads. Repeated and
    shuffled patterns expose unstable ties or changes to the original bits.
    """

    dtype = np.dtype(dtype)
    result = values_for(dtype, size, shift=19)
    if is_float_dtype(dtype):
        unsigned = np.dtype(f"uint{dtype.itemsize * 8}")
        if dtype == np.float16:
            patterns = [
                0x0000,
                0x8000,
                0x7C00,
                0xFC00,
                0x7E01,
                0x7E23,
                0xFE05,
                0xFE19,
                0x7BFF,
                0xFBFF,
                0x3E00,
                0xBE00,
            ]
        elif dtype.itemsize == 2:
            patterns = [
                0x0000,
                0x8000,
                0x7F80,
                0xFF80,
                0x7FC1,
                0x7FD3,
                0xFFC5,
                0xFFD9,
                0x7F7F,
                0xFF7F,
                0x3FC0,
                0xBFC0,
            ]
        elif dtype.itemsize == 4:
            patterns = [
                0x00000000,
                0x80000000,
                0x7F800000,
                0xFF800000,
                0x7FC00001,
                0x7FC00123,
                0xFFC00005,
                0xFFC00019,
                0x7F7FFFFF,
                0xFF7FFFFF,
                0x3FC00000,
                0xBFC00000,
            ]
        else:
            patterns = [
                0x0000000000000000,
                0x8000000000000000,
                0x7FF0000000000000,
                0xFFF0000000000000,
                0x7FF8000000000001,
                0x7FF8000000000123,
                0xFFF8000000000005,
                0xFFF8000000000019,
                0x7FEFFFFFFFFFFFFF,
                0xFFEFFFFFFFFFFFFF,
                0x3FF8000000000000,
                0xBFF8000000000000,
            ]
        bits = result.view(unsigned)
        bits[: len(patterns)] = patterns
        # Repeat signed zeros and NaN payloads to expose unstable ties.
        bits[len(patterns) : 2 * len(patterns)] = patterns[::-1]
    else:
        limits = np.iinfo(dtype)
        result[:6] = [limits.min, limits.max, 0, 1, limits.min, limits.max]
    permutation = np.random.default_rng(23).permutation(size)
    return result[permutation].copy()


def _digits(keys, begin, end):
    """Extract a bit window from ordered host key representations.

    The transform matches CUB's ordered key representation. Signed integers
    flip the sign bit. Negative floating-point values invert all bits; other
    values flip only the sign bit. Both zeros use the same ordering key, while
    the original arrays keep their distinct bits for the result comparison.
    """

    unsigned = np.dtype(f"uint{keys.dtype.itemsize * 8}")
    bits = keys.view(unsigned).copy()
    sign = unsigned.type(1 << (keys.dtype.itemsize * 8 - 1))
    if keys.dtype.kind == "i":
        bits ^= sign
    elif is_float_dtype(keys.dtype):
        bits = np.where(bits & sign, ~bits, bits ^ sign)
        # Signed zeros compare equally while retaining their original bits.
        bits[keys == 0] = sign
    return (bits >> begin) & unsigned.type((1 << (end - begin)) - 1)


def _permutation(keys, begin, end, descending):
    """Sort selected digits while retaining input order for equal digits.

    For descending order, sorting complemented digits reverses the digit order
    but keeps equal digits in input order. Reversing an ascending result would
    also reverse those equal-digit runs.
    """

    digits = _digits(keys, begin, end)
    return np.argsort(~digits if descending else digits, kind="stable")


def _assert_bits(actual, expected):
    """Compare exact representations, including NaN payloads and signed zeros.

    Viewing bytes avoids numeric equality rules that lose these distinctions.
    """

    np.testing.assert_array_equal(
        actual.view(np.uint8), expected.view(np.uint8)
    )


def _check_result(result, source, dtype, items_per_thread, scalar, alignment):
    """Check returned scalar types or independent payload ownership.

    Payload results must retain their extent, dtype, and alignment while using
    a different object from the input. Scalar forms return the typed value.
    """

    if scalar:
        assert isinstance(result, dtype)
    else:
        assert isinstance(result, coop.ThreadData)
        assert result is not source
        assert result.dtype is dtype
        assert len(result) == items_per_thread
        assert result.alignment == alignment


def _run_sort(
    *,
    dtype=np.int32,
    value_dtype=np.float64,
    pairs=True,
    descending=False,
    begin_bit=0,
    end_bit=None,
    bounds="static",
    control_type=cutlass.Int64,
    scalar=False,
    striped=False,
    rebuilt=False,
    inferred=False,
    block=(8, 4, 2),
    blocks=2,
    items_per_thread=3,
    compile_options=(),
    reuse=False,
    sharing=None,
    capacity=None,
    auto_sync=True,
    alignment=64,
    chain=False,
):
    """Check each block's stable sort and key/value permutation independently.

    Plain CuTe supplies inputs and collects blocked or striped output. Byte
    comparisons check sorted keys, associated values, and original payloads.
    Runtime-loop cases repeat the same input. Chained cases sort the result
    again to check composition and storage reuse.
    """

    key_type, value_type = cutlass_dtype(dtype), cutlass_dtype(value_dtype)
    items_per_thread = 1 if scalar else items_per_thread
    threads = int(np.prod(block))
    tile, size = threads * items_per_thread, blocks * threads * items_per_thread
    resolved_end = np.dtype(dtype).itemsize * 8 if end_bit is None else end_bit

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        payload: cute.Pointer,
        output: cute.Pointer,
        associations: cute.Pointer,
        key_check: cute.Pointer,
        value_check: cute.Pointer,
        dynamic_begin: control_type,
        dynamic_end: control_type,
        repeats: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        x, y, z = cute.arch.thread_idx()
        thread = x + block[0] * (y + block[1] * z)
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
        if cutlass.const_expr(scalar):
            keys = sources[offset + thread]
            values = payloads[offset + thread]
        else:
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
                values[item] = payloads[
                    offset + thread * items_per_thread + item
                ]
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
        if cutlass.const_expr(bounds in {"runtime", "runtime-begin"}):
            begin = dynamic_begin
        else:
            begin = begin_bit
        if cutlass.const_expr(bounds in {"runtime", "runtime-end"}):
            end = dynamic_end
        else:
            end = end_bit
        result, result_values = keys, values
        for iteration in range(repeats):
            if cutlass.const_expr(pairs):
                result, result_values = coop.radix_sort_pairs(
                    group,
                    key_input,
                    value_input,
                    begin_bit=begin,
                    end_bit=end,
                    descending=descending,
                    temp_storage=storage,
                    blocked_to_striped=striped,
                )
            else:
                result = coop.radix_sort_keys(
                    group,
                    key_input,
                    begin_bit=begin,
                    end_bit=end,
                    descending=descending,
                    temp_storage=storage,
                    blocked_to_striped=striped,
                )
            if cutlass.const_expr(sharing is not None and not auto_sync):
                storage.sync()
            if cutlass.const_expr(chain):
                if cutlass.const_expr(pairs):
                    result, result_values = coop.radix_sort_pairs(
                        group,
                        result,
                        result_values,
                        begin_bit=begin,
                        end_bit=end,
                        descending=descending,
                        temp_storage=storage,
                    )
                else:
                    result = coop.radix_sort_keys(
                        group,
                        result,
                        begin_bit=begin,
                        end_bit=end,
                        descending=descending,
                        temp_storage=storage,
                    )
                if cutlass.const_expr(sharing is not None and not auto_sync):
                    storage.sync()
        _check_result(
            result, keys, key_type, items_per_thread, scalar, alignment
        )
        if cutlass.const_expr(pairs):
            _check_result(
                result_values,
                values,
                value_type,
                items_per_thread,
                scalar,
                alignment,
            )
        if cutlass.const_expr(scalar):
            outputs[offset + thread] = result
            associated[offset + thread] = result_values
            keys_check[offset + thread] = keys
            values_check[offset + thread] = values
        else:
            for item in cutlass.range_constexpr(items_per_thread):
                if cutlass.const_expr(striped):
                    index = offset + item * threads + thread
                else:
                    index = offset + thread * items_per_thread + item
                outputs[index] = result[item]
                associated[index] = result_values[item]
                keys_check[offset + thread * items_per_thread + item] = keys[
                    item
                ]
                values_check[offset + thread * items_per_thread + item] = (
                    values[item]
                )

    @cute.jit
    def launch(
        source: cute.Pointer,
        payload: cute.Pointer,
        output: cute.Pointer,
        associations: cute.Pointer,
        key_check: cute.Pointer,
        value_check: cute.Pointer,
        dynamic_begin: control_type,
        dynamic_end: control_type,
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
            dynamic_begin,
            dynamic_end,
            repeats,
            items_per_thread,
        ).launch(grid=blocks, block=block)

    source = _keys(dtype, size)
    payload = (np.arange(size) % 113).astype(value_dtype)
    if is_float_dtype(value_dtype):
        payload = np.arange(size, dtype=value_dtype) + np.dtype(
            value_dtype
        ).type(0.25)
    observed, associated = np.empty_like(source), np.empty_like(payload)
    preserved_keys, preserved_values = (
        np.empty_like(source),
        np.empty_like(payload),
    )
    arrays = (
        source,
        payload,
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
            control_type(begin_bit),
            control_type(resolved_end),
            cutlass.Int32(3 if reuse else 1),
        )
        compiled = (
            cute.compile[compile_options](launch, *args, items_per_thread)
            if compile_options
            else cute.compile(launch, *args, items_per_thread)
        )
        compiled(*args)
    _assert_bits(preserved_keys, source)
    _assert_bits(preserved_values, payload)
    for start in range(0, size, tile):
        order = _permutation(
            source[start : start + tile], begin_bit, resolved_end, descending
        )
        _assert_bits(
            observed[start : start + tile], source[start : start + tile][order]
        )
        if pairs:
            _assert_bits(
                associated[start : start + tile],
                payload[start : start + tile][order],
            )
    return observed, associated


def _run_rank(
    *,
    dtype=np.int32,
    begin_bit=0,
    radix_bits=4,
    descending=False,
    prefix=False,
    prefix_inferred=False,
    scalar=False,
    rebuilt=False,
    inferred=False,
    block=(8, 4, 2),
    blocks=2,
    items_per_thread=3,
    compile_options=(),
    reuse=False,
    chain=False,
):
    """Compare stable ranks and digit prefixes independently for each block.

    A rank counts keys whose digits come first in the requested order, plus
    earlier keys with the same digit. Chained cases sort the returned ranks
    and require every tile index exactly once. Prefix slots keep ascending
    bin ownership in both directions; only their counts change. Slots beyond
    the bin count have no output assertion.
    """

    key_type = cutlass_dtype(dtype)
    items_per_thread = 1 if scalar else items_per_thread
    threads = int(np.prod(block))
    tile, size = threads * items_per_thread, blocks * threads * items_per_thread
    bins = 1 << radix_bits
    prefix_items = max(1, (bins + threads - 1) // threads)
    prefix_tile = threads * prefix_items

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        output: cute.Pointer,
        prefix_output: cute.Pointer,
        preserved: cute.Pointer,
        ordered: cute.Pointer,
        repeats: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        x, y, z = cute.arch.thread_idx()
        thread = x + block[0] * (y + block[1] * z)
        block_index, _, _ = cute.arch.block_idx()
        offset = block_index * tile
        sources = cute.recast_tensor(
            cute.make_tensor(source, cute.make_layout(size)), key_type
        )
        outputs = cute.make_tensor(output, cute.make_layout(size))
        checks = cute.recast_tensor(
            cute.make_tensor(preserved, cute.make_layout(size)), key_type
        )
        ordered_out = cute.make_tensor(ordered, cute.make_layout(size))
        prefixes = cute.make_tensor(
            prefix_output, cute.make_layout(blocks * prefix_tile)
        )
        group = coop.this_block()
        if cutlass.const_expr(scalar):
            keys = sources[offset + thread]
        else:
            keys = coop.ThreadData(
                items_per_thread,
                dtype=None if inferred else key_type,
                alignment=64,
            )
            for item in cutlass.range_constexpr(items_per_thread):
                keys[item] = sources[offset + thread * items_per_thread + item]
        if cutlass.const_expr(rebuilt):
            input_keys = rebuilt_payload(keys)
        else:
            input_keys = keys
        if cutlass.const_expr(scalar):
            result = cutlass.Int32(0)
        else:
            result = coop.ThreadData(
                items_per_thread, dtype=cutlass.Int32, alignment=64
            )
            for item in cutlass.range_constexpr(items_per_thread):
                result[item] = cutlass.Int32(0)
        for iteration in range(repeats):
            if cutlass.const_expr(prefix):
                digit_prefix = coop.ThreadData(
                    items_per_thread=prefix_items,
                    dtype=None if prefix_inferred else cutlass.Int32,
                )
                result = coop.radix_rank_keys(
                    group,
                    input_keys,
                    begin_bit=begin_bit,
                    radix_bits=radix_bits,
                    descending=descending,
                    exclusive_digit_prefix=digit_prefix,
                )
            else:
                result = coop.radix_rank_keys(
                    group,
                    input_keys,
                    begin_bit=begin_bit,
                    radix_bits=radix_bits,
                    descending=descending,
                )
            if cutlass.const_expr(prefix):
                for item in cutlass.range_constexpr(prefix_items):
                    prefixes[
                        block_index * prefix_tile + thread * prefix_items + item
                    ] = digit_prefix[item]
        _check_result(result, keys, cutlass.Int32, items_per_thread, scalar, 64)
        if cutlass.const_expr(chain):
            sorted_ranks = coop.radix_sort_keys(group, result)
        if cutlass.const_expr(scalar):
            outputs[offset + thread] = result
            checks[offset + thread] = keys
            if cutlass.const_expr(chain):
                ordered_out[offset + thread] = sorted_ranks
        else:
            for item in cutlass.range_constexpr(items_per_thread):
                outputs[offset + thread * items_per_thread + item] = result[
                    item
                ]
                checks[offset + thread * items_per_thread + item] = keys[item]
                if cutlass.const_expr(chain):
                    ordered_out[offset + thread * items_per_thread + item] = (
                        sorted_ranks[item]
                    )

    @cute.jit
    def launch(
        source: cute.Pointer,
        output: cute.Pointer,
        prefix_output: cute.Pointer,
        preserved: cute.Pointer,
        ordered: cute.Pointer,
        repeats: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(
            source,
            output,
            prefix_output,
            preserved,
            ordered,
            repeats,
            items_per_thread,
        ).launch(grid=blocks, block=block)

    source = _keys(dtype, size)
    observed = np.empty(size, dtype=np.int32)
    prefixes = np.full(blocks * prefix_tile, -777, dtype=np.int32)
    preserved, ordered = np.empty_like(source), np.empty(size, dtype=np.int32)
    with ExitStack() as stack:
        pointers = [
            stack.enter_context(device_array(array))
            for array in (source, observed, prefixes, preserved, ordered)
        ]
        args = (*pointers, cutlass.Int32(3 if reuse else 1))
        compiled = (
            cute.compile[compile_options](launch, *args, items_per_thread)
            if compile_options
            else cute.compile(launch, *args, items_per_thread)
        )
        compiled(*args)
    _assert_bits(preserved, source)
    for block_index, start in enumerate(range(0, size, tile)):
        digits = _digits(
            source[start : start + tile], begin_bit, begin_bit + radix_bits
        )
        expected = np.empty(tile, dtype=np.int32)
        for index, digit in enumerate(digits):
            preceding = digits > digit if descending else digits < digit
            expected[index] = np.count_nonzero(preceding) + np.count_nonzero(
                digits[:index] == digit
            )
        np.testing.assert_array_equal(observed[start : start + tile], expected)
        if chain:
            np.testing.assert_array_equal(
                ordered[start : start + tile], np.arange(tile, dtype=np.int32)
            )
        if prefix:
            counts = np.bincount(digits.astype(np.int64), minlength=bins)
            expected_prefix = (
                tile - np.cumsum(counts)
                if descending
                else np.r_[0, np.cumsum(counts[:-1])]
            )
            # Both directions retain ascending bin ownership; trailing slots
            # are undefined.
            first = block_index * prefix_tile
            np.testing.assert_array_equal(
                prefixes[first : first + bins], expected_prefix
            )
    return observed, prefixes


@parametrize_sweep(
    "items_per_thread, pairs, descending, dtype",
    product((1, 4), (False, True), (False, True), _INTEGER_KEYS),
    pr_cases={
        (1, False, False, np.int32),
        (4, True, True, np.uint32),
        (1, False, True, np.int64),
        (4, True, False, np.uint64),
    },
)
def test_integral_sort(dtype, descending, pairs, items_per_thread):
    _run_sort(
        dtype=dtype,
        descending=descending,
        pairs=pairs,
        items_per_thread=items_per_thread,
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("descending", (False, True))
@pytest.mark.parametrize("striped", (False, True))
@pytest.mark.parametrize("selected", (False, True))
def test_float_bits_and_stable_ties(dtype, descending, striped, selected):
    """Keep floating key bits and stable ties through both output layouts.

    Full-key and high-byte windows exercise different equal-digit groups. The
    same stable oracle checks ascending and descending output, including the
    repeated signed zeros and distinct NaN payloads supplied by the harness.
    """

    width = np.dtype(dtype).itemsize * 8
    _run_sort(
        dtype=dtype,
        descending=descending,
        striped=striped,
        begin_bit=width - 8 if selected else 0,
        end_bit=width,
    )


@pytest.mark.parametrize("value_dtype", NUMPY_DTYPES)
def test_independent_pair_value_dtypes(value_dtype):
    _run_sort(value_dtype=value_dtype, begin_bit=2, end_bit=6, blocks=1)


@pytest.mark.parametrize(
    "bounds", ("static", "runtime", "runtime-begin", "runtime-end")
)
def test_mixed_bit_bounds(bounds):
    _run_sort(
        dtype=np.int64, begin_bit=59, end_bit=64, bounds=bounds, descending=True
    )


@pytest.mark.parametrize("dtype", (np.int32, np.uint64))
def test_nonzero_begin_with_default_end(dtype):
    _run_sort(dtype=dtype, begin_bit=3, end_bit=None, bounds="runtime-begin")


@pytest.mark.parametrize("pairs", (False, True))
def test_rebuilt_inferred_sort_composes(pairs):
    _run_sort(
        dtype=np.int64,
        pairs=pairs,
        rebuilt=True,
        inferred=True,
        chain=True,
    )


@pytest.mark.parametrize(
    "dtype,pairs,descending",
    (
        (np.int32, False, False),
        (np.uint64, True, True),
        (np.float16, True, False),
        (ml_dtypes.bfloat16, False, True),
        (np.float32, False, True),
        (np.float64, True, False),
    ),
)
def test_scalar_sort(dtype, pairs, descending):
    _run_sort(
        dtype=dtype,
        pairs=pairs,
        descending=descending,
        scalar=True,
    )


@parametrize_sweep(
    "items_per_thread, sign_window, descending, dtype",
    product((1, 4), (False, True), (False, True), _INTEGER_KEYS),
    pr_cases={
        (1, False, False, np.int32),
        (4, True, True, np.uint32),
        (1, False, True, np.int64),
        (4, True, False, np.uint64),
    },
)
def test_rank_stability_and_sign_window(
    dtype, descending, sign_window, items_per_thread
):
    begin = np.dtype(dtype).itemsize * 8 - 4 if sign_window else 0
    _run_rank(
        dtype=dtype,
        descending=descending,
        begin_bit=begin,
        chain=True,
        items_per_thread=items_per_thread,
    )


@pytest.mark.parametrize(
    "bits,block",
    (
        (1, (8, 4, 2)),
        (4, (8, 4, 2)),
        (7, (8, 4, 2)),
        (8, (8, 4, 1)),
    ),
)
@pytest.mark.parametrize("descending", (False, True))
def test_prefix_ascending_bin_ownership(bits, block, descending):
    """Distribute digit bins across per-thread prefix payloads.

    Different digit widths need one or several slots per thread. Descending
    order changes the number of preceding keys, but slot ownership still runs
    from the lowest bin to the highest. The output dtype is inferred as Int32.
    """

    _run_rank(
        dtype=np.int64,
        radix_bits=bits,
        block=block,
        descending=descending,
        prefix=True,
        prefix_inferred=True,
    )


def test_rebuilt_inferred_rank_composes():
    _run_rank(dtype=np.uint64, rebuilt=True, inferred=True, chain=True)


@pytest.mark.parametrize("descending", (False, True))
def test_scalar_rank(descending):
    _run_rank(
        dtype=np.int32,
        scalar=True,
        descending=descending,
        prefix=True,
        chain=True,
    )


def test_non_power_of_two_multidimensional_block():
    _run_sort(block=(8, 3, 2), begin_bit=1, end_bit=9)
    _run_rank(block=(8, 3, 2), radix_bits=4)
