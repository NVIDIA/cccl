# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import numpy as np
import pytest
from _utils.device_array import DeviceArray

import cuda.compute
from cuda.compute import OpKind
from cuda.compute.iterators import (
    CountingIterator,
    ReverseIterator,
    StridedIterator,
    TransformIterator,
)


def test_strided_iterator_kind_equality():
    ary1 = DeviceArray.from_numpy(np.asarray([0, 1, 2, 3], dtype="int32"))
    ary2 = DeviceArray.from_numpy(np.asarray([4, 5, 6, 7], dtype="int32"))
    ary3 = DeviceArray.from_numpy(np.asarray([0, 1, 2, 3], dtype="int64"))

    it1 = StridedIterator(ary1, 2)
    it2 = StridedIterator(ary1, 3)
    it3 = StridedIterator(ary2, -1)
    it4 = StridedIterator(ary3, 2)

    # Runtime stride is stored in state, not kind, so different strides share compiled ops.
    assert it1.kind == it2.kind == it3.kind
    assert it1.kind != it4.kind


@pytest.mark.parametrize("stride", [1, 2, 3, 5])
def test_strided_input_reduce(stride):
    h_input = np.arange(1, 31, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    expected_slice = h_input[::stride]

    d_output = DeviceArray.empty(1, np.int32)
    h_init = np.array([0], dtype=np.int32)

    cuda.compute.reduce_into(
        d_in=StridedIterator(d_input, stride),
        d_out=d_output,
        op=OpKind.PLUS,
        num_items=len(expected_slice),
        h_init=h_init,
    )

    assert d_output.copy_to_host()[0] == expected_slice.sum()


@pytest.mark.parametrize("stride", [1, 2, 4])
def test_strided_input_transform(stride):
    h_input = np.arange(20, dtype=np.int64)
    d_input = DeviceArray.from_numpy(h_input)
    expected = h_input[::stride]

    d_output = DeviceArray.empty(len(expected), np.int64)
    cuda.compute.unary_transform(
        d_in=StridedIterator(d_input, stride),
        d_out=d_output,
        op=OpKind.IDENTITY,
        num_items=len(expected),
    )

    np.testing.assert_array_equal(d_output.copy_to_host(), expected)


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_strided_output_transform(stride):
    num_items = 6
    h_input = np.arange(10, 10 + num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)

    out_len = (num_items - 1) * stride + 1
    h_output = np.full(out_len, -1, dtype=np.int32)
    d_output = DeviceArray.from_numpy(h_output)

    cuda.compute.unary_transform(
        d_in=d_input,
        d_out=StridedIterator(d_output, stride),
        op=OpKind.IDENTITY,
        num_items=num_items,
    )

    expected = np.full(out_len, -1, dtype=np.int32)
    expected[::stride] = h_input
    np.testing.assert_array_equal(d_output.copy_to_host(), expected)


def test_strided_negative_stride():
    h_input = np.arange(10, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)

    # Start at the last element and step backward by 2: indices 9, 7, 5, 3, 1
    strided_it = StridedIterator(d_input, -2)
    # Advance to index 9 using underlying PointerIterator offset via ReverseIterator or __add__
    start_it = StridedIterator(StridedIterator(d_input, 1) + (len(h_input) - 1), -2)
    expected = h_input[::-2]

    d_output = DeviceArray.empty(len(expected), np.int32)
    cuda.compute.unary_transform(
        d_in=start_it,
        d_out=d_output,
        op=OpKind.IDENTITY,
        num_items=len(expected),
    )

    np.testing.assert_array_equal(d_output.copy_to_host(), expected)
    # Also verify stride=-2 with CountingIterator starting at 9
    d_output2 = DeviceArray.empty(len(expected), np.int32)
    cuda.compute.unary_transform(
        d_in=StridedIterator(CountingIterator(np.int32(9)), -2),
        d_out=d_output2,
        op=OpKind.IDENTITY,
        num_items=len(expected),
    )
    np.testing.assert_array_equal(d_output2.copy_to_host(), expected)
    # Also verify stride=-2 with float32 CountingIterator starting at 9.0
    d_output_f32 = DeviceArray.empty(len(expected), np.float32)
    cuda.compute.unary_transform(
        d_in=StridedIterator(CountingIterator(np.float32(9.0)), -2),
        d_out=d_output_f32,
        op=OpKind.IDENTITY,
        num_items=len(expected),
    )
    np.testing.assert_array_equal(
        d_output_f32.copy_to_host(), expected.astype(np.float32)
    )
    assert strided_it.is_input_iterator
    assert strided_it.is_output_iterator


def test_strided_zero_stride():
    h_input = np.array([42, 99, 100], dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)

    num_items = 5
    d_output = DeviceArray.empty(num_items, np.int32)
    cuda.compute.unary_transform(
        d_in=StridedIterator(d_input, 0),
        d_out=d_output,
        op=OpKind.IDENTITY,
        num_items=num_items,
    )

    np.testing.assert_array_equal(
        d_output.copy_to_host(), np.full(num_items, 42, dtype=np.int32)
    )


def test_strided_add_offset():
    h_input = np.arange(12, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)

    # Stride 2 starting from logical offset 2 => elements at indices 4, 6, 8, 10
    it = StridedIterator(d_input, 2) + 2
    expected = h_input[4::2]

    d_output = DeviceArray.empty(len(expected), np.int32)
    cuda.compute.unary_transform(
        d_in=it,
        d_out=d_output,
        op=OpKind.IDENTITY,
        num_items=len(expected),
    )

    np.testing.assert_array_equal(d_output.copy_to_host(), expected)


def test_strided_composition():
    # StridedIterator over CountingIterator
    num_items = 6
    d_output = DeviceArray.empty(num_items, np.int32)
    cuda.compute.unary_transform(
        d_in=StridedIterator(CountingIterator(np.int32(1)), 3),
        d_out=d_output,
        op=OpKind.IDENTITY,
        num_items=num_items,
    )
    np.testing.assert_array_equal(
        d_output.copy_to_host(), np.array([1, 4, 7, 10, 13, 16], dtype=np.int32)
    )

    # Nested StridedIterator: stride 2 over stride 3 => stride 6
    d_output2 = DeviceArray.empty(4, np.int32)
    cuda.compute.unary_transform(
        d_in=StridedIterator(StridedIterator(CountingIterator(np.int32(0)), 3), 2),
        d_out=d_output2,
        op=OpKind.IDENTITY,
        num_items=4,
    )
    np.testing.assert_array_equal(
        d_output2.copy_to_host(), np.array([0, 6, 12, 18], dtype=np.int32)
    )

    # StridedIterator over TransformIterator
    h_input = np.arange(10, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output3 = DeviceArray.empty(5, np.int64)
    cuda.compute.unary_transform(
        d_in=StridedIterator(TransformIterator(d_input, lambda x: x * 10), 2),
        d_out=d_output3,
        op=OpKind.IDENTITY,
        num_items=5,
    )
    np.testing.assert_array_equal(
        d_output3.copy_to_host(), np.array([0, 20, 40, 60, 80], dtype=np.int64)
    )

    # ReverseIterator over StridedIterator starting at logical index 4 (element 8)
    d_output4 = DeviceArray.empty(5, np.int32)
    cuda.compute.unary_transform(
        d_in=ReverseIterator(StridedIterator(d_input, 2) + 4),
        d_out=d_output4,
        op=OpKind.IDENTITY,
        num_items=5,
    )
    np.testing.assert_array_equal(
        d_output4.copy_to_host(), np.array([8, 6, 4, 2, 0], dtype=np.int32)
    )


def test_strided_iterator_numpy_integer_stride():
    h_input = np.arange(10, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)

    it = StridedIterator(d_input, np.int32(2))
    d_output = DeviceArray.empty(5, np.int32)
    cuda.compute.unary_transform(
        d_in=it,
        d_out=d_output,
        op=OpKind.IDENTITY,
        num_items=5,
    )
    np.testing.assert_array_equal(d_output.copy_to_host(), h_input[::2])


def test_strided_iterator_non_contiguous_array():
    h_base = np.arange(8, dtype=np.int32)
    d_base = DeviceArray.from_numpy(h_base)
    base_cai = d_base.__cuda_array_interface__

    class _StridedView:
        def __init__(self, shape, strides):
            self.__cuda_array_interface__ = {
                "shape": shape,
                "typestr": base_cai["typestr"],
                "data": base_cai["data"],
                "strides": strides,
                "version": 3,
            }

    # 1D non-contiguous view with element stride 2 (byte stride 8 for int32)
    view_1d = _StridedView(shape=(4,), strides=(8,))
    d_output = DeviceArray.empty(4, np.int32)
    cuda.compute.unary_transform(
        d_in=StridedIterator(view_1d, 1),
        d_out=d_output,
        op=OpKind.IDENTITY,
        num_items=4,
    )
    np.testing.assert_array_equal(d_output.copy_to_host(), h_base[::2])

    # Composing view stride 2 with iterator stride 2 => effective stride 4
    d_output2 = DeviceArray.empty(2, np.int32)
    cuda.compute.unary_transform(
        d_in=StridedIterator(view_1d, 2),
        d_out=d_output2,
        op=OpKind.IDENTITY,
        num_items=2,
    )
    np.testing.assert_array_equal(d_output2.copy_to_host(), h_base[::4])

    # Non-contiguous 2D view must be rejected
    view_2d = _StridedView(shape=(2, 2), strides=(16, 8))
    with pytest.raises(ValueError, match="Non-contiguous multi-dimensional"):
        StridedIterator(view_2d, 1)

    # Unaligned byte stride must be rejected
    view_unaligned = _StridedView(shape=(2,), strides=(6,))
    with pytest.raises(ValueError, match="multiple of element size"):
        StridedIterator(view_unaligned, 1)


def test_strided_iterator_invalid_args():
    ary = DeviceArray.from_numpy(np.asarray([0, 1, 2], dtype=np.int32))
    with pytest.raises(TypeError, match="stride must be an integer"):
        StridedIterator(ary, 1.5)
    with pytest.raises(TypeError, match="stride must be an integer"):
        StridedIterator(ary, True)
    with pytest.raises(TypeError, match="stride must be an integer"):
        StridedIterator(ary, "2")
    with pytest.raises(TypeError, match="Expected an iterator or a device array"):
        StridedIterator([1, 2, 3], 2)
