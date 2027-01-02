# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import sys

import numpy as np
import pytest
from _utils.device_array import DeviceArray

import cuda.compute
from cuda.compute import OpKind
from cuda.compute._bindings import DeviceUnaryTransform, Op
from cuda.compute._cccl_interop import (
    call_build,
    to_cccl_input_iter,
    to_cccl_output_iter,
)
from cuda.compute._utils.protocols import (
    compute_c_contiguous_strides_in_bytes,
    get_data_pointer,
    validate_and_get_stream,
)
from cuda.compute.iterators import (
    CacheModifiedInputIterator,
    ConstantIterator,
    CountingIterator,
    ReverseIterator,
    TransformIterator,
    TransformOutputIterator,
    ZipIterator,
)


def test_constant_iterator_equality():
    it1 = ConstantIterator(np.int32(0))
    it2 = ConstantIterator(np.int32(0))
    it3 = ConstantIterator(np.int32(1))
    it4 = ConstantIterator(np.int64(0))

    assert it1.kind == it2.kind == it3.kind
    assert it1.kind != it4.kind


def test_counting_iterator_equality():
    it1 = CountingIterator(np.int32(0))
    it2 = CountingIterator(np.int32(0))
    it3 = CountingIterator(np.int32(1))
    it4 = CountingIterator(np.int64(0))

    assert it1.kind == it2.kind == it3.kind
    assert it1.kind != it4.kind


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_counting_iterator_min_signed_offset(dtype):
    offset = np.iinfo(dtype).min
    it = CountingIterator(dtype(0)) + offset
    assert np.frombuffer(bytes(it.state), dtype=dtype)[0] == offset


def test_counting_iterator_clone_uses_independent_state(cuda_stream):
    original_start = 10
    cloned_start = -3
    num_items = 8
    original = CountingIterator(np.int32(original_start)).to_cccl_iter()
    cloned = original._clone()
    np.frombuffer(cloned.state, dtype=np.int32)[0] = cloned_start

    d_out = DeviceArray.empty(num_items, np.int32, stream=cuda_stream)
    output = to_cccl_output_iter(d_out)
    op = Op(operator_type=OpKind.IDENTITY)
    # Build with the clone directly so its device code is used.
    transform = call_build(DeviceUnaryTransform, cloned, output, op)
    stream_handle = validate_and_get_stream(cuda_stream)

    for iterator, start in ((cloned, cloned_start), (original, original_start)):
        transform.compute(iterator, output, num_items, op, stream_handle)
        np.testing.assert_array_equal(
            d_out.copy_to_host(stream=cuda_stream),
            np.arange(start, start + num_items, dtype=np.int32),
        )


def test_cache_modified_input_iterator_equality():
    ary1 = DeviceArray.from_numpy(np.asarray([0, 1, 2], dtype="int32"))
    ary2 = DeviceArray.from_numpy(np.asarray([3, 4, 5], dtype="int32"))
    ary3 = DeviceArray.from_numpy(np.asarray([0, 1, 2], dtype="int64"))

    it1 = CacheModifiedInputIterator(ary1, "stream")
    it2 = CacheModifiedInputIterator(ary1, "stream")
    it3 = CacheModifiedInputIterator(ary2, "stream")
    it4 = CacheModifiedInputIterator(ary3, "stream")

    assert it1.kind == it2.kind == it3.kind
    assert it1.kind != it4.kind


def test_equality_transform_iterator():
    def op1(x):
        return x

    def op2(x):
        return 2 * x

    def op3(x):
        return x

    it = CountingIterator(np.int32(0))
    it = CountingIterator(np.int32(1))
    it1 = TransformIterator(it, op1)
    it2 = TransformIterator(it, op1)
    it3 = TransformIterator(it, op3)

    assert it1.kind == it2.kind
    # op3 has a different name than op1, so should have a different kind
    assert it1.kind != it3.kind

    ary1 = DeviceArray.from_numpy(np.asarray([0, 1, 2]))
    ary2 = DeviceArray.from_numpy(np.asarray([3, 4, 5]))
    it4 = TransformIterator(ary1, op1)
    it5 = TransformIterator(ary1, op1)
    it6 = TransformIterator(ary1, op2)
    it7 = TransformIterator(ary1, op3)
    it8 = TransformIterator(ary2, op1)

    assert it4.kind == it5.kind == it8.kind
    # op2 has different bytecode, so should have a different kind
    assert it4.kind != it6.kind
    # op3 has a different name than op1, so should have a different kind
    assert it4.kind != it7.kind


def test_transform_iterator_uid_distinguishes_same_named_ops():
    # Device symbol names are derived from str(kind). Two ops with the same
    # __name__ but different bodies must not share a symbol, or linking the
    # two iterators into one algorithm would collide; equal ops must share
    # one so identical iterators deduplicate.
    ary = DeviceArray.from_numpy(np.asarray([0, 1, 2], dtype="int32"))
    it1 = TransformIterator(ary, lambda x: x + 1)
    it2 = TransformIterator(ary, lambda x: x + 1)
    it3 = TransformIterator(ary, lambda x: x * 2)

    assert it1._get_uid() == it2._get_uid()
    assert it1._get_uid() != it3._get_uid()


def test_reverse_input_iterator_equality():
    ary1 = DeviceArray.from_numpy(np.asarray([0, 1, 2], dtype="int32"))
    ary2 = DeviceArray.from_numpy(np.asarray([3, 4, 5], dtype="int32"))
    ary3 = DeviceArray.from_numpy(np.asarray([0, 1, 2], dtype="int64"))

    it1 = ReverseIterator(ary1)
    it2 = ReverseIterator(ary1)
    it3 = ReverseIterator(ary2)
    it4 = ReverseIterator(ary3)

    assert it1.kind == it2.kind == it3.kind
    assert it1.kind != it4.kind


def test_reverse_output_iterator_equality():
    ary1 = DeviceArray.from_numpy(np.asarray([0, 1, 2], dtype="int32"))
    ary2 = DeviceArray.from_numpy(np.asarray([3, 4, 5], dtype="int32"))
    ary3 = DeviceArray.from_numpy(np.asarray([0, 1, 2], dtype="int64"))

    it1 = ReverseIterator(ary1)
    it2 = ReverseIterator(ary1)
    it3 = ReverseIterator(ary2)
    it4 = ReverseIterator(ary3)

    assert it1.kind == it2.kind == it3.kind
    assert it1.kind != it4.kind


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_reverse_counting_iterator_advance(dtype):
    # Advancing a reverse iterator steps backward through the underlying
    # sequence, the same way the device-side advance does.
    it = ReverseIterator(CountingIterator(dtype(10))) + 2
    assert np.frombuffer(bytes(it.state), dtype=dtype)[0] == 8


@pytest.mark.parametrize("offset", [1, np.uint64(1)])
def test_reverse_array_iterator_advance(offset):
    h_input = np.arange(5, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)

    it = ReverseIterator(d_input) + offset

    # ReverseIterator(d_input) starts at the last element, so one step
    # forward is the element before it, not one past the end.
    expected_ptr = get_data_pointer(d_input) + 3 * h_input.itemsize
    assert int.from_bytes(bytes(it.state), sys.byteorder) == expected_ptr


def test_reduce_advanced_reverse_counting_iterator():
    num_items = 8
    d_input = ReverseIterator(CountingIterator(np.int32(10))) + 2
    h_init = np.array([0], dtype=np.int32)
    d_output = DeviceArray.empty(1, np.int32)

    cuda.compute.reduce_into(
        d_in=d_input,
        d_out=d_output,
        num_items=num_items,
        op=OpKind.PLUS,
        h_init=h_init,
    )

    # The input is 8, 7, ..., 1
    assert d_output.copy_to_host()[0] == sum(range(1, num_items + 1))


def test_reverse_output_iterator_clone_can_rebind(cuda_stream):
    h_in = np.arange(8, dtype=np.int32)
    initial = np.full_like(h_in, -1)
    d_in = DeviceArray.from_numpy(h_in, stream=cuda_stream)
    d_original = DeviceArray.from_numpy(initial, stream=cuda_stream)
    d_cloned = DeviceArray.from_numpy(initial, stream=cuda_stream)

    original = ReverseIterator(d_original).to_cccl_iter(is_output=True)
    cloned = original._clone()
    cloned.state = ReverseIterator(d_cloned).state

    input_iter = to_cccl_input_iter(d_in)
    op = Op(operator_type=OpKind.IDENTITY)
    # Use the cloned advance and output assignment code for the native build.
    transform = call_build(DeviceUnaryTransform, input_iter, cloned, op)
    stream_handle = validate_and_get_stream(cuda_stream)

    transform.compute(input_iter, cloned, h_in.size, op, stream_handle)
    np.testing.assert_array_equal(d_cloned.copy_to_host(stream=cuda_stream), h_in[::-1])
    np.testing.assert_array_equal(d_original.copy_to_host(stream=cuda_stream), initial)

    transform.compute(input_iter, original, h_in.size, op, stream_handle)
    np.testing.assert_array_equal(
        d_original.copy_to_host(stream=cuda_stream), h_in[::-1]
    )


@pytest.mark.parametrize(
    "shape, itemsize, expected",
    [
        # Basic 1D
        ((5,), 4, (4,)),
        ((10,), 1, (1,)),
        # Basic 2D
        ((2, 3), 4, (12, 4)),
        ((3, 2), 8, (16, 8)),
        # Basic 3D
        ((2, 3, 4), 1, (12, 4, 1)),
        ((2, 3, 4), 2, (24, 8, 2)),
        # Scalars (0D array)
        ((), 4, ()),
        # Shape with a zero-length dimension
        ((0, 3), 4, (12, 4)),
        ((3, 0), 4, (0, 4)),
    ],
)
def test_compute_c_contiguous_strides_in_bytes(shape, itemsize, expected):
    result = compute_c_contiguous_strides_in_bytes(shape, itemsize)
    assert result == expected


@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((2, 3), np.int32),
        ((4, 5, 6), np.float64),
        ((10,), np.uint8),
        ((1,), np.float16),
    ],
)
def test_matches_numpy_strides_for_c_contiguous_arrays(shape, dtype):
    arr = np.zeros(shape, dtype=dtype, order="C")
    expected = arr.strides
    result = compute_c_contiguous_strides_in_bytes(shape, dtype().itemsize)
    assert result == expected


def test_transform_iterator_with_lambda():
    """Test TransformIterator with a lambda function."""
    first_item = 10
    num_items = 100

    # Use a lambda function directly with TransformIterator
    transform_it = TransformIterator(
        CountingIterator(np.int32(first_item)), lambda x: x * 2
    )
    h_init = np.array([0], dtype=np.int32)
    d_output = DeviceArray.empty(1, np.int32)

    # Perform reduction on the transformed iterator
    cuda.compute.reduce_into(
        d_in=transform_it,
        d_out=d_output,
        num_items=num_items,
        op=OpKind.PLUS,
        h_init=h_init,
    )

    # Expected: sum of (10*2, 11*2, ..., 109*2) = 2 * sum(10..109)
    expected = 2 * sum(range(first_item, first_item + num_items))
    assert d_output.copy_to_host()[0] == expected


def test_transform_iterator_with_zip_iterator():
    """Test TransformIterator wrapping ZipIterator (struct types)."""
    from cuda.compute.iterators import ZipIterator

    # Create a ZipIterator with two int32 arrays
    h_a = np.arange(10, dtype=np.int32)
    h_b = np.arange(100, 110, dtype=np.int32)
    d_a = DeviceArray.from_numpy(h_a)
    d_b = DeviceArray.from_numpy(h_b)

    zip_it = ZipIterator(d_a, d_b)

    # Create a transform that sums the two fields
    # Input is a struct with two int32 fields, output is a single int32
    def sum_fields(pair):
        return pair[0] + pair[1]

    # Create TransformIterator wrapping ZipIterator
    # This tests that cpp_type_from_descriptor handles struct types correctly
    transform_it = TransformIterator(zip_it, sum_fields)

    # Use it in a reduction
    h_init = np.array([0], dtype=np.int32)
    d_output = DeviceArray.empty(1, np.int32)

    cuda.compute.reduce_into(
        d_in=transform_it,
        d_out=d_output,
        num_items=len(h_a),
        op=OpKind.PLUS,
        h_init=h_init,
    )

    result = d_output.copy_to_host()[0]
    expected = (h_a + h_b).sum()

    assert result == expected, f"Expected {expected}, got {result}"


def test_transform_output_iterator_with_stateful_closure():
    """Numba-path counterpart of test_raw_op.py's
    test_cpp_stateful_op_with_transform_output_iterator: a stateful Python
    callable (closing over a device array) used as a TransformOutputIterator's
    transform op must receive its state."""
    scale_factor = DeviceArray.from_numpy(np.array([3], dtype=np.int32))

    def scale_by_state(x):
        return x * scale_factor[0]

    num_items = 10
    h_input = np.arange(num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    output_iterator = TransformOutputIterator(
        d_output, scale_by_state, output_value_type=cuda.compute.types.int32
    )

    h_init = np.array(0, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=d_input,
        d_out=output_iterator,
        num_items=num_items,
        op=OpKind.PLUS,
        h_init=h_init,
    )

    result = d_output.copy_to_host()[0]
    expected = int(np.sum(h_input)) * 3
    assert result == expected, f"Expected {expected}, got {result}"


def test_transform_iterator_with_stateful_closure():
    """Numba-path counterpart of test_raw_op.py's
    test_cpp_stateful_op_with_transform_input_iterator."""
    scale_factor = DeviceArray.from_numpy(np.array([3], dtype=np.int32))

    def scale_by_state(x):
        return x * scale_factor[0]

    num_items = 10
    h_input = np.arange(num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    transform_iter = TransformIterator(
        d_input, scale_by_state, value_type=cuda.compute.types.int32
    )

    h_init = np.array(0, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=transform_iter,
        d_out=d_output,
        num_items=num_items,
        op=OpKind.PLUS,
        h_init=h_init,
    )

    result = d_output.copy_to_host()[0]
    expected = int(np.sum(h_input)) * 3
    assert result == expected, f"Expected {expected}, got {result}"


def test_transform_iterator_stateful_closure_nested_in_zip():
    """Numba-path counterpart of test_raw_op.py's
    test_cpp_stateful_op_transform_nested_in_zip: a stateful TransformIterator
    nested inside ZipIterator, which treats its children's state opaquely."""
    scale_factor = DeviceArray.from_numpy(np.array([3], dtype=np.int32))

    def scale_by_state(x):
        return x * scale_factor[0]

    def add_pair(pair):
        return pair[0] + pair[1]

    num_items = 10
    h_x = np.arange(num_items, dtype=np.int32)
    h_y = np.arange(num_items, dtype=np.int32) * 100
    d_x = DeviceArray.from_numpy(h_x)
    d_y = DeviceArray.from_numpy(h_y)

    scaled_x = TransformIterator(
        d_x, scale_by_state, value_type=cuda.compute.types.int32
    )
    zipped = ZipIterator(scaled_x, d_y)
    combined = TransformIterator(zipped, add_pair)

    d_output = DeviceArray.empty(1, np.int32)
    h_init = np.array(0, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=combined,
        d_out=d_output,
        num_items=num_items,
        op=OpKind.PLUS,
        h_init=h_init,
    )

    result = d_output.copy_to_host()[0]
    expected = int((h_x * 3 + h_y).sum())
    assert result == expected, f"Expected {expected}, got {result}"
