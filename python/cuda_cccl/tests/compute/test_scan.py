# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception


import weakref

import numpy as np
import pytest
from _utils.device_array import DeviceArray

import cuda.compute
from cuda.compute import (
    CountingIterator,
    OpKind,
    ReverseIterator,
    TransformOutputIterator,
    clear_all_caches,
    deserialize,
    exclusive_scan,
    gpu_struct,
    make_exclusive_scan,
    make_inclusive_scan,
    serialize,
)
from cuda.compute._utils.temp_storage_buffer import TempStorageBuffer


def scan_host(h_input: np.ndarray, op, h_init, force_inclusive):
    result = h_input.copy()
    if force_inclusive:
        result[0] = op(h_init[0], result[0])
    else:
        result[0] = h_init[0]

    for i in range(1, len(result)):
        if force_inclusive:
            result[i] = op(result[i - 1], h_input[i])
        else:
            result[i] = op(result[i - 1], h_input[i - 1])
    return result


def scan_device(d_input, d_output, num_items, op, h_init, force_inclusive, stream=None):
    scan_algorithm = (
        cuda.compute.inclusive_scan if force_inclusive else cuda.compute.exclusive_scan
    )
    scan_algorithm(
        d_in=d_input,
        d_out=d_output,
        op=op,
        init_value=h_init,
        num_items=num_items,
        stream=stream,
    )


@pytest.mark.parametrize(
    "force_inclusive",
    [True, False],
)
@pytest.mark.no_verify_sass(
    reason="Known SASS local-memory spill; the check is opt-in via conftest.check_ldl_stl_in_sass."
)
def test_scan_array_input(force_inclusive, input_array):
    def op(a, b):
        return a + b

    dtype = input_array.dtype

    if dtype == np.float16:
        reduce_op = OpKind.PLUS
    else:
        reduce_op = op

    is_short_dtype = dtype.itemsize < 16
    # for small range data types make input small to assure that
    # accumulation does not overflow
    h_input = input_array[:31] if is_short_dtype else input_array
    d_input = DeviceArray.from_numpy(h_input)

    h_init = np.array([42], dtype=dtype)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)

    scan_device(d_input, d_output, h_input.size, reduce_op, h_init, force_inclusive)

    got = d_output.copy_to_host()
    expected = scan_host(h_input, op, h_init, force_inclusive)

    if np.isdtype(dtype, ("real floating", "complex floating")):
        real_dt = np.finfo(dtype).dtype
        eps = np.finfo(real_dt).eps
        rtol = 82 * eps
        np.testing.assert_allclose(expected, got, rtol=rtol)
    else:
        np.testing.assert_array_equal(expected, got)


@pytest.mark.parametrize(
    "force_inclusive",
    [True, False],
)
def test_scan_iterator_input(force_inclusive):
    def op(a, b):
        return a + b

    d_input = CountingIterator(np.int32(1))
    num_items = 1024
    dtype = np.dtype("int32")
    h_init = np.array([42], dtype=dtype)
    d_output = DeviceArray.empty(num_items, dtype)

    scan_device(d_input, d_output, num_items, op, h_init, force_inclusive)

    got = d_output.copy_to_host()
    expected = scan_host(
        np.arange(1, num_items + 1, dtype=dtype), op, h_init, force_inclusive
    )

    np.testing.assert_allclose(expected, got, rtol=1e-5)


@pytest.mark.parametrize(
    "force_inclusive",
    [True, False],
)
def test_scan_reverse_counting_iterator_input(force_inclusive):
    def op(a, b):
        return a + b

    num_items = 1024
    d_input = ReverseIterator(CountingIterator(np.int32(num_items)))
    dtype = np.dtype("int32")
    h_init = np.array([0], dtype=dtype)
    d_output = DeviceArray.empty(num_items, dtype)

    scan_device(d_input, d_output, num_items, op, h_init, force_inclusive)

    got = d_output.copy_to_host()
    expected = scan_host(
        np.arange(num_items, 0, -1, dtype=dtype), op, h_init, force_inclusive
    )

    np.testing.assert_allclose(expected, got, rtol=1e-5)


@pytest.mark.parametrize(
    "force_inclusive",
    [True, False],
)
@pytest.mark.no_verify_sass(reason="LDL/STL instructions emitted for this test.")
def test_scan_struct_type(force_inclusive):
    @gpu_struct
    class XY:
        x: np.int32
        y: np.int32

    def op(a, b):
        return XY(a.x + b.x, a.y + b.y)

    h_input = np.random.randint(0, 256, (10, 2), dtype=np.int32).view(XY.dtype)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)

    h_init = XY(0, 0)

    scan_device(d_input, d_output, len(h_input), op, h_init, force_inclusive)

    got = d_output.copy_to_host()
    expected_x = scan_host(
        h_input["x"], lambda a, b: a + b, np.asarray([h_init.x]), force_inclusive
    )
    expected_y = scan_host(
        h_input["y"], lambda a, b: a + b, np.asarray([h_init.y]), force_inclusive
    )

    np.testing.assert_allclose(expected_x, got["x"], rtol=1e-5)
    np.testing.assert_allclose(expected_y, got["y"], rtol=1e-5)


@pytest.mark.parametrize(
    "force_inclusive",
    [True, False],
)
def test_scan_with_stream(force_inclusive, cuda_stream):
    def op(a, b):
        return a + b

    h_input = np.random.randint(0, 256, 1024, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input, stream=cuda_stream)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype, stream=cuda_stream)

    h_init = np.array([42], dtype=np.int32)

    scan_device(
        d_input, d_output, h_input.size, op, h_init, force_inclusive, stream=cuda_stream
    )

    got = d_output.copy_to_host(stream=cuda_stream)
    expected = scan_host(h_input, op, h_init, force_inclusive)

    np.testing.assert_allclose(expected, got, rtol=1e-5)


def test_exclusive_scan_well_known_plus():
    dtype = np.int32
    h_init = np.array([0], dtype=dtype)
    h_input = np.array([1, 2, 3, 4, 5], dtype=dtype)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, dtype)

    cuda.compute.exclusive_scan(
        d_in=d_input,
        d_out=d_output,
        op=OpKind.PLUS,
        init_value=h_init,
        num_items=h_input.size,
    )

    expected = np.array([0, 1, 3, 6, 10])
    np.testing.assert_equal(d_output.copy_to_host(), expected)


@pytest.mark.no_verify_sass(
    reason="Known SASS local-memory spill; the check is opt-in via conftest.check_ldl_stl_in_sass."
)
def test_inclusive_scan_well_known_plus():

    dtype = np.int32
    h_init = np.array([0], dtype=dtype)
    h_input = np.array([1, 2, 3, 4, 5], dtype=dtype)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, dtype)

    cuda.compute.inclusive_scan(
        d_in=d_input,
        d_out=d_output,
        op=OpKind.PLUS,
        init_value=h_init,
        num_items=h_input.size,
    )

    expected = np.array([1, 3, 6, 10, 15])
    np.testing.assert_equal(d_output.copy_to_host(), expected)


@pytest.mark.xfail(
    reason="CCCL_MAXIMUM well-known operation fails with NVRTC compilation error in C++ library"
)
def test_exclusive_scan_well_known_maximum():
    dtype = np.int32
    h_init = np.array([1], dtype=dtype)
    h_input = np.array([-5, 0, 2, -3, 2, 4, 0, -1, 2, 8], dtype=dtype)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, dtype)

    cuda.compute.exclusive_scan(
        d_in=d_input,
        d_out=d_output,
        op=OpKind.MAXIMUM,
        init_value=h_init,
        num_items=h_input.size,
    )

    expected = np.array([1, 1, 1, 2, 2, 2, 4, 4, 4, 4])
    np.testing.assert_equal(d_output.copy_to_host(), expected)


def test_scan_transform_output_iterator(floating_array):
    """Test scan with TransformOutputIterator."""
    dtype = floating_array.dtype
    h_init = np.array([0], dtype=dtype)

    # Use the floating_array fixture which provides random floating-point data of size 1000
    h_input = floating_array
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, dtype)

    def square(x: dtype) -> dtype:
        return x * x

    d_out_it = TransformOutputIterator(d_output, square)

    cuda.compute.inclusive_scan(
        d_in=d_input,
        d_out=d_out_it,
        op=OpKind.PLUS,
        init_value=h_init,
        num_items=h_input.size,
    )

    expected = np.cumsum(h_input) ** 2
    # Use more lenient tolerance for float32 due to precision differences
    if dtype == np.float32:
        np.testing.assert_allclose(
            d_output.copy_to_host(), expected, atol=1e-4, rtol=1e-4
        )
    else:
        np.testing.assert_allclose(d_output.copy_to_host(), expected, atol=1e-6)


def test_exclusive_scan_max():
    def max_op(a, b):
        return max(a, b)

    h_init = np.array([1], dtype="int32")
    h_input = np.array([-5, 0, 2, -3, 2, 4, 0, -1, 2, 8], dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)

    cuda.compute.exclusive_scan(
        d_in=d_input,
        d_out=d_output,
        op=max_op,
        init_value=h_init,
        num_items=h_input.size,
    )

    expected = np.asarray([1, 1, 1, 2, 2, 2, 4, 4, 4, 4])
    np.testing.assert_equal(d_output.copy_to_host(), expected)


def test_inclusive_scan_add():
    def add_op(a, b):
        return a + b

    h_init = np.array([0], dtype="int32")
    h_input = np.array([-5, 0, 2, -3, 2, 4, 0, -1, 2, 8], dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)

    cuda.compute.inclusive_scan(
        d_in=d_input,
        d_out=d_output,
        op=add_op,
        init_value=h_init,
        num_items=h_input.size,
    )

    expected = np.asarray([-5, -5, -3, -6, -4, 0, 0, -1, 1, 9])
    np.testing.assert_equal(d_output.copy_to_host(), expected)


@pytest.mark.no_verify_sass(
    reason="Known SASS local-memory spill; the check is opt-in via conftest.check_ldl_stl_in_sass."
)
def test_reverse_input_iterator():

    def add_op(a, b):
        return a + b

    h_init = np.array([0], dtype="int32")
    h_input = np.array([-5, 0, 2, -3, 2, 4, 0, -1, 2, 8], dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)
    reverse_it = ReverseIterator(d_input)

    cuda.compute.inclusive_scan(
        d_in=reverse_it,
        d_out=d_output,
        op=add_op,
        init_value=h_init,
        num_items=h_input.size,
    )

    # Check the result is correct
    expected = np.asarray([8, 10, 9, 9, 13, 15, 12, 14, 14, 9])
    np.testing.assert_equal(d_output.copy_to_host(), expected)


@pytest.mark.no_verify_sass(reason="LDL/STL instructions emitted for this test.")
def test_reverse_output_iterator():
    def add_op(a, b):
        return a + b

    h_init = np.array([0], dtype="int32")
    h_input = np.array([-5, 0, 2, -3, 2, 4, 0, -1, 2, 8], dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)
    reverse_it = ReverseIterator(d_output)

    cuda.compute.inclusive_scan(
        d_in=d_input,
        d_out=reverse_it,
        op=add_op,
        init_value=h_init,
        num_items=h_input.size,
    )

    expected = np.asarray([9, 1, -1, 0, 0, -4, -6, -3, -5, -5])
    np.testing.assert_equal(d_output.copy_to_host(), expected)


@pytest.mark.parametrize(
    "force_inclusive",
    [True, False],
)
def test_future_init_value(force_inclusive):
    num_items = 1024
    dtype = np.dtype("int32")

    h_input = np.random.randint(0, 256, num_items, dtype=dtype)
    h_init = np.array([42], dtype=dtype)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)
    init_value = DeviceArray.from_numpy(h_init)

    scan_device(d_input, d_output, num_items, OpKind.PLUS, init_value, force_inclusive)

    got = d_output.copy_to_host()
    expected = scan_host(h_input, lambda a, b: a + b, h_init, force_inclusive)
    np.testing.assert_array_equal(expected, got)


@pytest.mark.parametrize(
    "force_inclusive", [False, True], ids=["exclusive", "inclusive"]
)
@pytest.mark.parametrize("device_init", [False, True], ids=["host-init", "device-init"])
def test_scan_factory_keeps_independent_initializers(force_inclusive, device_init):
    h_input = np.array([1, 2, 3], dtype=np.int32)
    h_init_0 = np.array([0], dtype=np.int32)
    h_init_10 = np.array([10], dtype=np.int32)
    d_in = DeviceArray.from_numpy(h_input)
    d_out = DeviceArray.empty(h_input.shape, h_input.dtype)
    init_0 = DeviceArray.from_numpy(h_init_0) if device_init else h_init_0
    init_10 = DeviceArray.from_numpy(h_init_10) if device_init else h_init_10
    make_scan = make_inclusive_scan if force_inclusive else make_exclusive_scan
    factory_args = dict(d_in=d_in, d_out=d_out, op=OpKind.PLUS)
    args = dict(d_in=d_in, d_out=d_out, num_items=h_input.size)
    first = make_scan(**factory_args, init_value=init_0)
    temp_storage = TempStorageBuffer(first(temp_storage=None, **args))

    def run(scan, h_init):
        scan(temp_storage=temp_storage, **args)
        expected = scan_host(h_input, np.add, h_init, force_inclusive)
        np.testing.assert_array_equal(d_out.copy_to_host(), expected)

    run(first, h_init_0)
    second = make_scan(**factory_args, init_value=init_10)
    run(second, h_init_10)
    run(first, h_init_0)
    run(second, h_init_10)


@pytest.mark.parametrize(
    "make_scan, expected",
    [
        pytest.param(make_exclusive_scan, [7, 8, 10], id="exclusive"),
        pytest.param(make_inclusive_scan, [8, 10, 13], id="inclusive"),
    ],
)
def test_scan_keeps_current_device_initializer_alive(make_scan, expected, cuda_stream):
    h_in = np.asarray([1, 2, 3], dtype=np.int32)
    d_in = DeviceArray.from_numpy(h_in, stream=cuda_stream)
    d_out = DeviceArray.empty(h_in.shape, h_in.dtype, stream=cuda_stream)
    initial = DeviceArray.from_numpy(
        np.array([7], dtype=h_in.dtype), stream=cuda_stream
    )
    initial_ref = weakref.ref(initial)
    scanner = make_scan(d_in=d_in, d_out=d_out, op=OpKind.PLUS, init_value=initial)
    del initial
    assert initial_ref() is not None

    args = dict(d_in=d_in, d_out=d_out, num_items=h_in.size, stream=cuda_stream)
    scratch_size = scanner(temp_storage=None, **args)
    scratch = DeviceArray.empty(scratch_size, np.uint8, stream=cuda_stream)
    scanner(temp_storage=scratch, **args)
    cuda_stream.sync()
    np.testing.assert_array_equal(d_out.copy_to_host(stream=cuda_stream), expected)

    replacement = DeviceArray.from_numpy(
        np.array([17], dtype=h_in.dtype), stream=cuda_stream
    )
    replacement_ref = weakref.ref(replacement)
    scanner(temp_storage=None, init_value=replacement, **args)
    del replacement
    assert initial_ref() is None
    assert replacement_ref() is not None

    scanner(temp_storage=scratch, **args)
    cuda_stream.sync()
    np.testing.assert_array_equal(
        d_out.copy_to_host(stream=cuda_stream), np.asarray(expected) + 10
    )
    del scanner
    assert replacement_ref() is None


@pytest.mark.parametrize("device_init", [False, True], ids=["host-init", "device-init"])
def test_scan_rejected_initializer_keeps_previous_state(device_init):
    def add_with_offset(offset):
        def op(a, b):
            return a + b + offset[0]

        return op

    d_in = DeviceArray.from_numpy(np.array([1, 2, 3], dtype=np.int32))
    d_out = DeviceArray.empty(3, np.int32)
    first = add_with_offset(DeviceArray.from_numpy(np.array([0], dtype=np.int32)))
    second = add_with_offset(DeviceArray.from_numpy(np.array([10], dtype=np.int32)))
    h_init_7 = np.array([7], dtype=np.int32)
    h_init_10 = np.array([10], dtype=np.int32)
    init_7 = DeviceArray.from_numpy(h_init_7) if device_init else h_init_7
    init_10 = DeviceArray.from_numpy(h_init_10) if device_init else h_init_10
    invalid_init = object() if device_init else np.array([10, 11], dtype=np.int32)

    scanner = make_exclusive_scan(d_in=d_in, d_out=d_out, op=first, init_value=init_7)
    args = dict(d_in=d_in, d_out=d_out, num_items=3)
    scratch = TempStorageBuffer(scanner(temp_storage=None, **args))

    def run(**kwargs):
        scanner(temp_storage=scratch, **args, **kwargs)
        return d_out.copy_to_host()

    np.testing.assert_array_equal(run(), [7, 8, 10])
    with pytest.raises((AttributeError, TypeError, ValueError)):
        run(op=second, init_value=invalid_init)
    np.testing.assert_array_equal(run(), [7, 8, 10])
    np.testing.assert_array_equal(run(op=second, init_value=init_10), [10, 21, 33])
    np.testing.assert_array_equal(run(), [10, 21, 33])


@pytest.mark.no_verify_sass(
    reason="Known SASS local-memory spill; the check is opt-in via conftest.check_ldl_stl_in_sass."
)
def test_no_init_value():
    force_inclusive = True
    num_items = 1024
    dtype = np.dtype("int32")

    h_input = np.random.randint(0, 256, num_items, dtype=dtype)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)

    scan_device(d_input, d_output, num_items, OpKind.PLUS, None, force_inclusive)

    got = d_output.copy_to_host()
    expected = scan_host(h_input, lambda a, b: a + b, [0], force_inclusive)
    np.testing.assert_array_equal(expected, got)


def test_no_init_value_iterator():
    force_inclusive = True
    num_items = 1024
    dtype = np.dtype("float64")

    d_input = CountingIterator(np.float64(0))
    d_output = DeviceArray.empty(num_items, dtype)

    scan_device(d_input, d_output, num_items, OpKind.PLUS, None, force_inclusive)

    got = d_output.copy_to_host()
    expected = scan_host(
        np.arange(0, num_items, dtype=dtype), lambda a, b: a + b, [0], force_inclusive
    )

    np.testing.assert_array_equal(expected, got)


def test_inclusive_scan_with_lambda():
    """Test inclusive_scan with a lambda function as the scan operator."""
    h_init = np.array([0], dtype=np.int32)
    h_input = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)

    # Use a lambda function directly as the scan operator
    cuda.compute.inclusive_scan(
        d_in=d_input,
        d_out=d_output,
        op=lambda a, b: a + b,
        init_value=h_init,
        num_items=h_input.size,
    )

    expected = np.array([1, 3, 6, 10, 15], dtype=np.int32)
    np.testing.assert_array_equal(d_output.copy_to_host(), expected)


@pytest.mark.parametrize("force_inclusive", [True, False])
def test_scan_bool_maximum(force_inclusive):
    h_init = np.array([False], dtype=np.bool_)
    h_input = np.array([False, True, False, True], dtype=np.bool_)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(h_input.shape, h_input.dtype)

    scan_device(
        d_input, d_output, h_input.size, OpKind.MAXIMUM, h_init, force_inclusive
    )

    if force_inclusive:
        expected = np.array([False, True, True, True], dtype=np.bool_)
    else:
        expected = np.array([False, False, True, True], dtype=np.bool_)

    np.testing.assert_array_equal(d_output.copy_to_host(), expected)


def _run(scanner, *, d_in, d_out, op, init_value, num_items):
    bytes_needed = scanner(
        temp_storage=None,
        d_in=d_in,
        d_out=d_out,
        op=op,
        init_value=init_value,
        num_items=num_items,
    )
    tmp = TempStorageBuffer(bytes_needed, None)
    scanner(
        temp_storage=tmp,
        d_in=d_in,
        d_out=d_out,
        op=op,
        init_value=init_value,
        num_items=num_items,
    )


@pytest.mark.serialization
def test_serialize_deserialize_exclusive_scan_round_trip():
    h_in = np.arange(1, 33, dtype=np.int32)
    d_in = DeviceArray.from_numpy(h_in)
    d_out = DeviceArray.empty(h_in.shape, h_in.dtype)
    init_value = np.array([0], dtype=np.int32)

    builder = make_exclusive_scan(
        d_in=d_in, d_out=d_out, op=OpKind.PLUS, init_value=init_value
    )
    blob = serialize(builder)
    assert len(blob) > 0

    loaded = deserialize(blob)
    _run(
        loaded,
        d_in=d_in,
        d_out=d_out,
        op=OpKind.PLUS,
        init_value=init_value,
        num_items=h_in.size,
    )

    expected = np.zeros_like(h_in)
    np.cumsum(h_in[:-1], out=expected[1:])
    np.testing.assert_array_equal(d_out.copy_to_host(), expected)


@pytest.mark.serialization
def test_serialize_deserialize_inclusive_scan_round_trip():
    h_in = np.arange(1, 33, dtype=np.int32)
    d_in = DeviceArray.from_numpy(h_in)
    d_out = DeviceArray.empty(h_in.shape, h_in.dtype)
    init_value = np.array([0], dtype=np.int32)

    builder = make_inclusive_scan(
        d_in=d_in, d_out=d_out, op=OpKind.PLUS, init_value=init_value
    )
    blob = serialize(builder)

    loaded = deserialize(blob)
    _run(
        loaded,
        d_in=d_in,
        d_out=d_out,
        op=OpKind.PLUS,
        init_value=init_value,
        num_items=h_in.size,
    )

    np.testing.assert_array_equal(d_out.copy_to_host(), np.cumsum(h_in))


@pytest.mark.serialization
@pytest.mark.parametrize("reconstruct", ["clone", "deserialize"])
@pytest.mark.parametrize(
    "state", ["host-init", "device-init", "no-init", "stateful-op"]
)
def test_reconstructed_scan_requires_runtime_state(reconstruct, state):
    h_input = np.array([1, 2, 3], dtype=np.int32)
    d_in = DeviceArray.from_numpy(h_input)
    d_out = DeviceArray.empty(h_input.shape, h_input.dtype)
    h_init = np.array([7], dtype=np.int32)
    op = OpKind.PLUS
    make_scan = make_exclusive_scan
    init_value = h_init
    expected = [7, 8, 10]
    if state == "no-init":
        make_scan = make_inclusive_scan
        init_value = None
        expected = [1, 3, 6]
    elif state == "device-init":
        init_value = DeviceArray.from_numpy(h_init)
    elif state == "stateful-op":
        offset = DeviceArray.from_numpy(np.array([10], dtype=np.int32))

        def add_with_offset(a, b):
            return a + b + offset[0]

        op = add_with_offset
        expected = [7, 18, 30]

    scanner = make_scan(d_in=d_in, d_out=d_out, op=op, init_value=init_value)
    args = dict(d_in=d_in, d_out=d_out, num_items=h_input.size)
    scratch = TempStorageBuffer(scanner(temp_storage=None, **args))
    restored = (
        scanner.clone(device_id=None)
        if reconstruct == "clone"
        else deserialize(serialize(scanner))
    )

    state_args = {}
    if init_value is not None:
        with pytest.raises(ValueError, match="init_value"):
            restored(temp_storage=scratch, **args)
        state_args["init_value"] = init_value
    if state == "stateful-op":
        with pytest.raises(ValueError, match="Pass op explicitly"):
            restored(temp_storage=scratch, **args, **state_args)
        state_args["op"] = op

    restored(temp_storage=scratch, **args, **state_args)
    np.testing.assert_array_equal(d_out.copy_to_host(), expected)
    restored(temp_storage=scratch, **args)
    np.testing.assert_array_equal(d_out.copy_to_host(), expected)


@pytest.mark.thread_unsafe(
    reason="Calls clear_all_caches() mid-test, which is unsupported concurrently with other factory calls."
)
@pytest.mark.serialization
def test_deserialize_after_jit_matches_jit_result():
    """Serialize a JITed scan, deserialize, and confirm output matches a fresh JIT."""
    h_in = np.array([-5, 0, 2, -3, 2, 4, 0, -1, 2, 8], dtype=np.int32)
    d_in = DeviceArray.from_numpy(h_in)
    d_out_jit = DeviceArray.empty(h_in.shape, h_in.dtype)
    d_out_serialization = DeviceArray.empty(h_in.shape, h_in.dtype)
    init_value = np.array([1], dtype=np.int32)

    def max_op(a, b):
        return a if a > b else b

    # Build + serialize (this JITs), then clear every in-process cache so the serialization
    # leg below runs cold: the deserialized scan must stand on its own and cannot
    # free-ride on a callable warmed by the build or by the JIT reference.
    blob = serialize(
        make_exclusive_scan(
            d_in=d_in, d_out=d_out_serialization, op=max_op, init_value=init_value
        )
    )
    clear_all_caches()

    loaded = deserialize(blob)
    _run(
        loaded,
        d_in=d_in,
        d_out=d_out_serialization,
        op=max_op,
        init_value=init_value,
        num_items=h_in.size,
    )

    # Compute the JIT reference only after the serialization path has already run.
    exclusive_scan(
        d_in=d_in,
        d_out=d_out_jit,
        op=max_op,
        init_value=init_value,
        num_items=h_in.size,
    )

    np.testing.assert_array_equal(
        d_out_serialization.copy_to_host(), d_out_jit.copy_to_host()
    )
