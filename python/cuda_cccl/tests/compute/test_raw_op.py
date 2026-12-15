# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import re
import struct

import numpy as np
import pytest
from _utils.device_array import DeviceArray, get_compute_capability
from cuda.core import Program, ProgramOptions

import cuda.compute
from cuda.compute import types
from cuda.compute._bindings import DeviceUnaryTransform
from cuda.compute._cccl_interop import (
    call_build,
    get_value_type,
    to_cccl_input_iter,
    to_cccl_output_iter,
)
from cuda.compute._cpp_compile import _get_include_paths
from cuda.compute._utils.protocols import validate_and_get_stream
from cuda.compute._utils.temp_storage_buffer import TempStorageBuffer
from cuda.compute.op import RawOp

# Mark all tests in this module as no_numba
pytestmark = pytest.mark.no_numba


def get_arch():
    """Get the SM architecture string for the current device."""
    cc_major, cc_minor = get_compute_capability()
    return f"sm_{cc_major}{cc_minor}"


def compile_to_ltoir(
    source: str, arch: str, include_paths: list | None = None
) -> bytes:
    """Compile C++ source to LTOIR using cuda.core."""
    opts = ProgramOptions(
        arch=arch,
        relocatable_device_code=True,
        link_time_optimization=True,
        include_path=include_paths,
    )
    prog = Program(source, "c++", options=opts)
    return prog.compile("ltoir").code


def extract_function_name(source: str) -> str:
    """Extract function name from C++ source."""
    match = re.search(r'extern\s+"C"\s+__device__\s+\w+\s+(\w+)\s*\(', source)
    if match:
        return match.group(1)
    raise ValueError("Could not extract function name from C++ source.")


def make_cpp_op(source: str, name: str = None, include_paths=None) -> RawOp:
    """
    Compile C++ source to LTO-IR and create a stateless RawOp. For v2 users
    the LLVM-bitcode path is preferred (see ``examples/raw_op/llvm_stateless.py``);
    this helper exercises the LTO-IR escape hatch.

    Args:
        source: C++ source code containing the operator function
        name: Optional function name. If not provided, will be extracted from source

    Returns:
        RawOp instance ready to use with CCCL algorithms
    """
    if name is None:
        name = extract_function_name(source)

    arch = get_arch()
    ltoir = compile_to_ltoir(source, arch, include_paths=include_paths)

    return RawOp(ltoir=ltoir, name=name)


def make_cpp_stateful_op(
    source: str, state: bytes, name: str = None, state_alignment: int = 8
) -> RawOp:
    """
    Compile C++ source to LTO-IR and create a stateful RawOp. See the note on
    :func:`make_cpp_op` regarding the v2-preferred LLVM-bitcode path.

    Args:
        source: C++ source code containing the operator function
        state: State data as bytes
        name: Optional function name. If not provided, will be extracted from source
        state_alignment: Memory alignment for state (default: 8)

    Returns:
        RawOp instance ready to use with CCCL algorithms
    """
    if name is None:
        name = extract_function_name(source)

    arch = get_arch()
    ltoir = compile_to_ltoir(source, arch)

    return RawOp(
        ltoir=ltoir,
        name=name,
        state=state,
        state_alignment=state_alignment,
    )


def _make_ops_with_int_state(source, name, *states):
    ltoir = compile_to_ltoir(source, get_arch())
    return tuple(
        RawOp(
            ltoir=ltoir,
            name=name,
            state=struct.pack("=i", state),
            state_alignment=4,
        )
        for state in states
    )


def _restore_executors_with_state(executor, args, **state):
    for restored in (
        executor.clone(device_id=None),
        cuda.compute.deserialize(cuda.compute.serialize(executor)),
    ):
        for arg_name in state:
            other_state = {
                name: value for name, value in state.items() if name != arg_name
            }
            with pytest.raises(ValueError, match=f"Pass {arg_name} explicitly"):
                restored(**args, **other_state)
        if "comp" in state:
            with pytest.raises(ValueError, match="Pass comp explicitly"):
                restored(**args, comp=None)
        restored(**args, **state)
        yield restored


def test_cpp_op_basic_add():
    """Test a basic C++ addition operator with reduce_into."""
    cpp_source = """
    extern "C" __device__ void add_op(void* a, void* b, void* result) {
        *static_cast<int*>(result) = *static_cast<int*>(a) + *static_cast<int*>(b);
    }
    """

    op = make_cpp_op(cpp_source, "add_op")

    # Create test data
    num_items = 100
    h_input = np.arange(num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    # Use the custom op with reduce_into
    h_init = np.array(0, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=d_input, d_out=d_output, num_items=num_items, op=op, h_init=h_init
    )

    # Verify result
    result = d_output.copy_to_host()[0]
    expected = np.sum(h_input)
    assert result == expected, f"Expected {expected}, got {result}"


def test_cpp_op_max():
    """Test a C++ max operator with reduce_into."""
    cpp_source = """
    #include <cuda/std/algorithm>

    extern "C" __device__ void max_op(void* a, void* b, void* result) {
        float va = *static_cast<float*>(a);
        float vb = *static_cast<float*>(b);
        *static_cast<float*>(result) = cuda::std::max(va, vb);
    }
    """
    # _get_include_paths() returns list of CCCL include paths;
    # needed for libcudacxx headers like cuda/std/algorithm
    op = make_cpp_op(cpp_source, include_paths=_get_include_paths())

    # Create test data
    num_items = 100
    h_input = np.random.randn(num_items).astype(np.float32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.float32)

    # Use the custom op with reduce_into
    h_init = np.array(-np.inf, dtype=np.float32)
    cuda.compute.reduce_into(
        d_in=d_input, d_out=d_output, num_items=num_items, op=op, h_init=h_init
    )

    # Verify result
    result = d_output.copy_to_host()[0]
    expected = np.max(h_input)
    assert np.isclose(result, expected), f"Expected {expected}, got {result}"


def test_cpp_op_multiply():
    """Test a C++ multiply operator."""
    cpp_source = """
    extern "C" __device__ void multiply(void* a, void* b, void* result) {
        *static_cast<int*>(result) = *static_cast<int*>(a) * *static_cast<int*>(b);
    }
    """

    op = make_cpp_op(cpp_source, "multiply")

    # Create test data - use small numbers to avoid overflow
    num_items = 5
    h_input = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    # Use the custom op with reduce_into
    h_init = np.array(1, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=d_input, d_out=d_output, num_items=num_items, op=op, h_init=h_init
    )

    # Verify result
    result = d_output.copy_to_host()[0]
    expected = np.prod(h_input)
    assert result == expected, f"Expected {expected}, got {result}"


def test_cpp_op_complex_logic():
    """Test a C++ operator with more complex logic - bitwise OR (associative)."""
    cpp_source = """
    extern "C" __device__ void bitwise_or(void* a, void* b, void* result) {
        // Bitwise OR is associative: (a | b) | c = a | (b | c)
        int va = *static_cast<int*>(a);
        int vb = *static_cast<int*>(b);
        *static_cast<int*>(result) = va | vb;
    }
    """

    op = make_cpp_op(cpp_source, "bitwise_or")

    # Create test data with specific bit patterns
    num_items = 5
    h_input = np.array([1, 2, 4, 8, 16], dtype=np.int32)  # Powers of 2
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    # Use the custom op with reduce_into
    h_init = np.array(0, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=d_input, d_out=d_output, num_items=num_items, op=op, h_init=h_init
    )

    # Expected: 1 | 2 | 4 | 8 | 16 = 31 (all bits set)
    result = d_output.copy_to_host()[0]
    expected = 31
    assert result == expected, f"Expected {expected}, got {result}"


def test_cpp_op_different_types():
    """Test C++ operator with different numeric types."""
    cpp_source = """
    extern "C" __device__ void add_doubles(void* a, void* b, void* result) {
        *static_cast<double*>(result) = *static_cast<double*>(a) + *static_cast<double*>(b);
    }
    """

    op = make_cpp_op(cpp_source, "add_doubles")

    # Create test data
    num_items = 50
    h_input = np.random.randn(num_items).astype(np.float64)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.float64)

    # Use the custom op with reduce_into
    h_init = np.array(0.0, dtype=np.float64)
    cuda.compute.reduce_into(
        d_in=d_input, d_out=d_output, num_items=num_items, op=op, h_init=h_init
    )

    # Verify result
    result = d_output.copy_to_host()[0]
    expected = np.sum(h_input)
    assert np.isclose(result, expected), f"Expected {expected}, got {result}"


def test_cpp_op_name_extraction():
    """Test that function name is correctly extracted from C++ source."""
    cpp_source = """
    extern "C" __device__ void my_function_name(void* a, void* b, void* result) {
        *static_cast<int*>(result) = *static_cast<int*>(a) + *static_cast<int*>(b);
    }
    """

    # Don't provide name - it should be extracted
    op = make_cpp_op(cpp_source)

    # Create test data
    num_items = 10
    h_input = np.arange(num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    # Use the custom op with reduce_into
    h_init = np.array(0, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=d_input, d_out=d_output, num_items=num_items, op=op, h_init=h_init
    )

    # Verify result
    result = d_output.copy_to_host()[0]
    expected = np.sum(h_input)
    assert result == expected, f"Expected {expected}, got {result}"


def test_cpp_op_min():
    """Test a C++ min operator."""
    cpp_source = """
    extern "C" __device__ void min_op(void* a, void* b, void* result) {
        int va = *static_cast<int*>(a);
        int vb = *static_cast<int*>(b);
        *static_cast<int*>(result) = va < vb ? va : vb;
    }
    """

    op = make_cpp_op(cpp_source, "min_op")

    # Create test data
    num_items = 100
    h_input = np.random.randint(-1000, 1000, num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    # Use the custom op with reduce_into
    h_init = np.array(np.iinfo(np.int32).max, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=d_input, d_out=d_output, num_items=num_items, op=op, h_init=h_init
    )

    # Verify result
    result = d_output.copy_to_host()[0]
    expected = np.min(h_input)
    assert result == expected, f"Expected {expected}, got {result}"


def test_cpp_op_with_struct():
    """Test a C++ operator that works with struct types."""
    from cuda.compute import gpu_struct

    # Define a simple 2D point struct
    Point = gpu_struct({"x": np.int32, "y": np.int32})

    # C++ operator to add two points (field by field)
    cpp_source = """
    struct Point {
        int x;
        int y;
    };

    extern "C" __device__ void add_points(void* a, void* b, void* result) {
        Point* pa = static_cast<Point*>(a);
        Point* pb = static_cast<Point*>(b);
        Point* pr = static_cast<Point*>(result);
        pr->x = pa->x + pb->x;
        pr->y = pa->y + pb->y;
    }
    """

    op = make_cpp_op(cpp_source, "add_points")

    # Create test data
    num_items = 10
    h_data = np.zeros(num_items, dtype=Point.dtype)
    for i in range(num_items):
        h_data[i]["x"] = i
        h_data[i]["y"] = i * 2

    d_input = DeviceArray.from_numpy(h_data)
    d_output = DeviceArray.empty(1, Point.dtype)

    # Initial point (0, 0)
    h_init = Point(0, 0)

    # Use the custom op with reduce_into
    cuda.compute.reduce_into(
        d_in=d_input, d_out=d_output, num_items=num_items, op=op, h_init=h_init
    )

    # Verify result
    result = d_output.copy_to_host()[0]
    expected_x = sum(range(num_items))  # 0+1+2+...+9 = 45
    expected_y = sum(i * 2 for i in range(num_items))  # 0+2+4+...+18 = 90

    assert result["x"] == expected_x, f"Expected x={expected_x}, got {result['x']}"
    assert result["y"] == expected_y, f"Expected y={expected_y}, got {result['y']}"


def test_cpp_op_with_transform_iterator():
    """Test that RawOp works with TransformIterator."""
    from cuda.compute import OpKind, TransformIterator

    # C++ unary operator that doubles a value
    cpp_source = """
    extern "C" __device__ void double_op(void* input, void* result) {
        *static_cast<int*>(result) = *static_cast<int*>(input) * 2;
    }
    """

    op = make_cpp_op(cpp_source, "double_op")

    # Create input data
    num_items = 10
    h_input = np.arange(num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)

    # Create transform iterator with RawOp
    transform_iter = TransformIterator(d_input, op, value_type=types.int32)

    # Use the transform iterator with reduce
    d_output = DeviceArray.empty(1, np.int32)
    h_init = np.array(0, dtype=np.int32)

    # Sum the doubled values using built-in PLUS operator
    cuda.compute.reduce_into(
        d_in=transform_iter,
        d_out=d_output,
        num_items=num_items,
        op=OpKind.PLUS,
        h_init=h_init,
    )

    # Verify result: sum of (0*2, 1*2, 2*2, ..., 9*2) = 2 * sum(0..9) = 2 * 45 = 90
    result = d_output.copy_to_host()[0]
    expected = 2 * np.sum(h_input)
    assert result == expected, f"Expected {expected}, got {result}"


def test_cpp_stateful_op_reduce_with_constant():
    """Test stateful RawOp with a simple stateful reduce."""
    # State: a single int32 constant value (10) on device
    d_constant = DeviceArray.from_numpy(np.array([10], dtype=np.int32))
    constant_ptr = d_constant.__cuda_array_interface__["data"][0]
    state_data = struct.pack("P", constant_ptr)
    state_alignment = np.dtype(np.intp).alignment

    # C++ operator that adds inputs plus reads constant from state
    cpp_source = """
    extern "C" __device__ void add_with_state_constant(void* state, void* a, void* b, void* result) {
        // Extract constant pointer from state
        int* constant_ptr = *reinterpret_cast<int**>(state);
        int constant = *constant_ptr;

        int va = *static_cast<int*>(a);
        int vb = *static_cast<int*>(b);
        *static_cast<int*>(result) = va + vb + constant;
    }
    """

    op = make_cpp_stateful_op(
        cpp_source, state_data, "add_with_state_constant", state_alignment
    )

    # Create test data
    num_items = 5
    h_input = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    # Use the stateful op with reduce_into
    h_init = np.array(0, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=d_input, d_out=d_output, num_items=num_items, op=op, h_init=h_init
    )

    # Get result
    result = d_output.copy_to_host()[0]
    # Each reduction adds 10, so we expect input sum + some multiple of 10
    # The exact value depends on tree structure, but should be > sum(inputs)
    sum_inputs = np.sum(h_input)
    assert result > sum_inputs, f"Expected result > {sum_inputs}, got {result}"


@pytest.mark.serialization
@pytest.mark.parametrize("with_values", [False, True], ids=["keys_only", "pairs"])
def test_merge_sort_factory_keeps_independent_comparators(with_values):
    source = """
    extern "C" __device__ void compare(void* state, void* a, void* b, void* result) {
        const int direction = *static_cast<const int*>(state);
        const int x = *static_cast<const int*>(a);
        const int y = *static_cast<const int*>(b);
        *static_cast<signed char*>(result) = direction > 0 ? x < y : x > y;
    }
    """
    ltoir = compile_to_ltoir(source, get_arch())
    ascending = RawOp(
        ltoir=ltoir, name="compare", state=struct.pack("=i", 1), state_alignment=4
    )
    descending = RawOp(
        ltoir=ltoir, name="compare", state=struct.pack("=i", -1), state_alignment=4
    )

    keys = np.array([4, 2, 3, 1], dtype=np.int32)
    values = np.array([40, 20, 30, 10], dtype=np.int32)
    d_out_keys = DeviceArray.empty(keys.shape, keys.dtype)
    d_out_values = (
        DeviceArray.empty(values.shape, values.dtype) if with_values else None
    )
    arrays = dict(
        d_in_keys=DeviceArray.from_numpy(keys),
        d_out_keys=d_out_keys,
        d_in_values=DeviceArray.from_numpy(values) if with_values else None,
        d_out_values=d_out_values,
    )
    first = cuda.compute.make_merge_sort(**arrays, op=ascending)
    second = cuda.compute.make_merge_sort(**arrays, op=descending)
    args = dict(**arrays, num_items=keys.size)
    temp_storage = TempStorageBuffer(second(temp_storage=None, **args))
    call_args = dict(args, temp_storage=temp_storage)
    ascending_order = np.argsort(keys)
    descending_order = ascending_order[::-1]

    def assert_order(sorter, order):
        sorter(**call_args)
        np.testing.assert_array_equal(d_out_keys.copy_to_host(), keys[order])
        if d_out_values is not None:
            np.testing.assert_array_equal(d_out_values.copy_to_host(), values[order])

    for sorter, order in (
        (second, descending_order),
        (first, ascending_order),
        (second, descending_order),
    ):
        assert_order(sorter, order)
    for restored in _restore_executors_with_state(second, call_args, op=descending):
        assert_order(restored, descending_order)


@pytest.mark.parametrize(
    "separate_module", [False, True], ids=["inline", "extra-ltoir"]
)
def test_cpp_stateful_op_clone(cuda_stream, separate_module):
    helper_source = """
    extern "C" __device__ int apply_offset(int value, int offset) {
        return value + offset;
    }
    """
    op_source = """
    extern "C" __device__ int apply_offset(int value, int offset);

    extern "C" __device__ void add_offset(void* state, void* input, void* out) {
        *static_cast<int*>(out) = apply_offset(
            *static_cast<const int*>(input), *static_cast<const int*>(state)
        );
    }
    """
    arch = get_arch()
    extra_ltoirs = []
    if separate_module:
        extra_ltoirs.append(compile_to_ltoir(helper_source, arch))
    else:
        op_source = helper_source + op_source

    h_in = np.array([-2, 0, 5], dtype=np.int32)
    d_in = DeviceArray.from_numpy(h_in, stream=cuda_stream)
    d_out = DeviceArray.empty(h_in.shape, h_in.dtype, stream=cuda_stream)
    value_type = get_value_type(d_in)
    op = RawOp(
        ltoir=compile_to_ltoir(op_source, arch),
        name="add_offset",
        state=struct.pack("=i", 7),
        state_alignment=4,
        extra_ltoirs=extra_ltoirs,
    ).compile((value_type,), value_type)

    cloned = op._clone()
    op.state = struct.pack("=i", 99)
    del op, extra_ltoirs

    # Pass the clone directly to the native build and launch so neither call
    # can compile a fresh Op from the RawOp and bypass the clone.
    input_iter = to_cccl_input_iter(d_in)
    output_iter = to_cccl_output_iter(d_out)
    transform = call_build(
        DeviceUnaryTransform,
        input_iter,
        output_iter,
        cloned,
        cc=get_compute_capability(),
    )
    stream_handle = validate_and_get_stream(cuda_stream)
    transform.compute(input_iter, output_iter, h_in.size, cloned, stream_handle)
    np.testing.assert_array_equal(d_out.copy_to_host(stream=cuda_stream), h_in + 7)

    cloned.state = struct.pack("=i", -4)
    transform.compute(input_iter, output_iter, h_in.size, cloned, stream_handle)
    np.testing.assert_array_equal(d_out.copy_to_host(stream=cuda_stream), h_in - 4)


@pytest.mark.serialization
@pytest.mark.parametrize("binary", [False, True], ids=["unary", "binary"])
def test_transform_factory_keeps_independent_operator_state(binary):
    d_in = DeviceArray.from_numpy(np.array([1, 2], dtype=np.int32))
    d_out = DeviceArray.empty(2, np.int32)
    if binary:
        make_transform = cuda.compute.make_binary_transform
        arrays = dict(d_in1=d_in, d_in2=d_in, d_out=d_out)
        second_parameter = ", void* y"
        second_operand = " + *static_cast<const int*>(y)"
        base = np.array([2, 4])
    else:
        make_transform = cuda.compute.make_unary_transform
        arrays = dict(d_in=d_in, d_out=d_out)
        second_parameter = second_operand = ""
        base = np.array([1, 2])
    source = f"""
    extern "C" __device__ void add_offset(
        void* state, void* x{second_parameter}, void* out
    ) {{
        *static_cast<int*>(out) =
            *static_cast<const int*>(x){second_operand}
            + *static_cast<const int*>(state);
    }}
    """
    op_0, op_10 = _make_ops_with_int_state(source, "add_offset", 0, 10)
    first = make_transform(**arrays, op=op_0)
    second = make_transform(**arrays, op=op_10)
    args = dict(**arrays, num_items=2)

    for transform, offset in ((second, 10), (first, 0), (second, 10)):
        transform(**args)
        np.testing.assert_array_equal(d_out.copy_to_host(), base + offset)
    for restored in _restore_executors_with_state(second, args, op=op_10):
        restored(**args)
        np.testing.assert_array_equal(d_out.copy_to_host(), base + 10)


@pytest.mark.serialization
def test_segmented_reduce_factory_keeps_independent_operator_and_initializer():
    source = """
    extern "C" __device__ void add_offset(void* state, void* a, void* b, void* out) {
        *static_cast<int*>(out) = *static_cast<const int*>(a)
            + *static_cast<const int*>(b) + *static_cast<const int*>(state);
    }
    """
    op_0, op_10 = _make_ops_with_int_state(source, "add_offset", 0, 10)
    d_out = DeviceArray.empty(2, np.int32)
    arrays = dict(
        d_in=DeviceArray.from_numpy(np.array([1, 2, 3, 4], dtype=np.int32)),
        d_out=d_out,
        start_offsets_in=DeviceArray.from_numpy(np.array([0, 2], dtype=np.int32)),
        end_offsets_in=DeviceArray.from_numpy(np.array([2, 4], dtype=np.int32)),
    )
    first = cuda.compute.make_segmented_reduce(
        **arrays, op=op_0, h_init=np.array([7], dtype=np.int32)
    )
    init_10 = np.array([10], dtype=np.int32)
    second = cuda.compute.make_segmented_reduce(**arrays, op=op_10, h_init=init_10)
    args = dict(**arrays, num_segments=2)
    temp_storage = TempStorageBuffer(second(temp_storage=None, **args))
    call_args = dict(args, temp_storage=temp_storage)

    expected_results = ((second, [33, 37]), (first, [10, 14]), (second, [33, 37]))
    for reducer, expected in expected_results:
        reducer(**call_args)
        np.testing.assert_array_equal(d_out.copy_to_host(), expected)
    for restored in _restore_executors_with_state(
        second, call_args, op=op_10, h_init=init_10
    ):
        restored(**call_args)
        np.testing.assert_array_equal(d_out.copy_to_host(), [33, 37])


@pytest.mark.serialization
@pytest.mark.parametrize(
    "upper_bound", [False, True], ids=["lower-bound", "upper-bound"]
)
def test_binary_search_factory_keeps_independent_comparator_state(upper_bound):
    source = """
    extern "C" __device__ void compare(void* state, void* a, void* b, void* out) {
        const int width = *static_cast<const int*>(state);
        *static_cast<unsigned char*>(out) =
            *static_cast<const int*>(a) / width < *static_cast<const int*>(b) / width;
    }
    """
    by_key, by_pair = _make_ops_with_int_state(source, "compare", 1, 2)
    d_out = DeviceArray.empty(2, np.uintp)
    arrays = dict(
        d_data=DeviceArray.from_numpy(np.arange(1, 7, dtype=np.int32)),
        d_values=DeviceArray.from_numpy(np.array([2, 3], dtype=np.int32)),
        d_out=d_out,
    )
    make_search = (
        cuda.compute.make_upper_bound if upper_bound else cuda.compute.make_lower_bound
    )
    first = make_search(**arrays, comp=by_key)
    second = make_search(**arrays, comp=by_pair)
    key_expected = [2, 3] if upper_bound else [1, 2]
    pair_expected = [3, 3] if upper_bound else [1, 1]
    args = dict(**arrays, num_items=6, num_values=2)

    for searcher, expected in (
        (second, pair_expected),
        (first, key_expected),
        (second, pair_expected),
    ):
        searcher(**args)
        np.testing.assert_array_equal(d_out.copy_to_host(), expected)
    for restored in _restore_executors_with_state(second, args, comp=by_pair):
        restored(**args)
        np.testing.assert_array_equal(d_out.copy_to_host(), pair_expected)


@pytest.mark.serialization
def test_unique_by_key_factory_keeps_independent_comparator_state():
    source = """
    extern "C" __device__ void equivalent(void* state, void* a, void* b, void* out) {
        const int width = *static_cast<const int*>(state);
        *static_cast<unsigned char*>(out) =
            *static_cast<const int*>(a) / width == *static_cast<const int*>(b) / width;
    }
    """
    by_key, by_pair = _make_ops_with_int_state(source, "equivalent", 1, 2)
    keys = np.arange(5, dtype=np.int32)
    d_out_keys = DeviceArray.empty(5, np.int32)
    d_out_items = DeviceArray.empty(5, np.int32)
    d_count = DeviceArray.empty(1, np.int64)
    arrays = dict(
        d_in_keys=DeviceArray.from_numpy(keys),
        d_in_items=DeviceArray.from_numpy(keys + 10),
        d_out_keys=d_out_keys,
        d_out_items=d_out_items,
        d_out_num_selected=d_count,
    )
    first = cuda.compute.make_unique_by_key(**arrays, op=by_key)
    second = cuda.compute.make_unique_by_key(**arrays, op=by_pair)
    args = dict(**arrays, num_items=keys.size)
    temp_storage = TempStorageBuffer(second(temp_storage=None, **args))
    call_args = dict(args, temp_storage=temp_storage)

    def assert_keys(executor, expected):
        executor(**call_args)
        count = d_count.copy_to_host()[0]
        np.testing.assert_array_equal(d_out_keys.copy_to_host()[:count], expected)
        np.testing.assert_array_equal(d_out_items.copy_to_host()[:count], expected + 10)

    for executor, expected in ((second, keys[::2]), (first, keys), (second, keys[::2])):
        assert_keys(executor, expected)
    for restored in _restore_executors_with_state(second, call_args, op=by_pair):
        assert_keys(restored, keys[::2])


def test_cpp_stateful_op_select_with_counter():
    """Test stateful RawOp with select_if that atomically updates a counter."""
    # Create a device counter initialized to 0
    d_counter = DeviceArray.from_numpy(np.zeros(1, dtype=np.int32))

    # State: pointer to the counter
    counter_ptr = d_counter.__cuda_array_interface__["data"][0]
    state_data = struct.pack("P", counter_ptr)  # Pack pointer as bytes

    # Use proper pointer alignment for the platform
    state_alignment = np.dtype(np.intp).alignment

    # C++ select operator that counts selected items
    # Selects even numbers and atomically increments counter for each selection
    cpp_source = """
    extern "C" __device__ void select_even_with_count(void* state, void* input, void* result) {
        // Extract counter pointer from state
        int* counter = *reinterpret_cast<int**>(state);

        // Get input value
        int value = *static_cast<int*>(input);

        // Check if even
        bool is_even = (value % 2 == 0);

        // If selected, atomically increment the counter
        if (is_even) {
            atomicAdd(counter, 1);
        }

        // Store result as bool (uint8)
        *static_cast<unsigned char*>(result) = is_even ? 1 : 0;
    }
    """

    op = make_cpp_stateful_op(
        cpp_source,
        state_data,
        "select_even_with_count",
        state_alignment,
    )

    # Create test data: 0 to 19
    num_items = 20
    h_input = np.arange(num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)

    # Allocate output arrays
    d_output = DeviceArray.empty(num_items, np.int32)
    d_num_selected = DeviceArray.empty(1, np.int32)

    # Run select
    cuda.compute.select(
        d_in=d_input,
        d_out=d_output,
        d_num_selected_out=d_num_selected,
        cond=op,
        num_items=num_items,
    )

    # Get results
    num_selected = d_num_selected.copy_to_host()[0]
    counter_value = d_counter.copy_to_host()[0]

    # Verify: should have selected 10 even numbers (0, 2, 4, ..., 18)
    expected_count = 10
    assert num_selected == expected_count, (
        f"Expected {expected_count} selected, got {num_selected}"
    )
    assert counter_value == expected_count, (
        f"Expected counter={expected_count}, got {counter_value}"
    )

    # Verify the selected values are correct
    selected_values = d_output.copy_to_host()[:num_selected]
    expected_selected = np.arange(0, 20, 2, dtype=np.int32)
    assert np.array_equal(selected_values, expected_selected), (
        "Selected values don't match"
    )


def test_cpp_stateful_op_with_transform_output_iterator():
    """Regression test: a stateful RawOp used as a TransformOutputIterator's
    transform op must receive its state.

    This mirrors computing a mean as sum(x) * (1/n): the scale factor lives
    in the RawOp's state and is applied to the reduction result by a
    TransformOutputIterator.
    """
    from cuda.compute import OpKind, TransformOutputIterator

    scale_factor = np.array([3], dtype=np.int32)
    state_data = scale_factor.tobytes()
    state_alignment = np.dtype(np.int32).alignment

    cpp_source = """
    extern "C" __device__ void scale_by_state(void* state, void* input, void* output) {
        int factor = *static_cast<int*>(state);
        *static_cast<int*>(output) = *static_cast<int*>(input) * factor;
    }
    """

    op = make_cpp_stateful_op(cpp_source, state_data, "scale_by_state", state_alignment)

    num_items = 10
    h_input = np.arange(num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    output_iterator = TransformOutputIterator(
        d_output, op, output_value_type=types.int32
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


def test_cpp_stateful_op_with_transform_input_iterator():
    """Regression test: a stateful RawOp used as a TransformIterator's
    (input-side) transform op must receive its state."""
    from cuda.compute import OpKind, TransformIterator

    scale_factor = np.array([3], dtype=np.int32)
    state_data = scale_factor.tobytes()
    state_alignment = np.dtype(np.int32).alignment

    cpp_source = """
    extern "C" __device__ void scale_by_state(void* state, void* input, void* output) {
        int factor = *static_cast<int*>(state);
        *static_cast<int*>(output) = *static_cast<int*>(input) * factor;
    }
    """

    op = make_cpp_stateful_op(cpp_source, state_data, "scale_by_state", state_alignment)

    num_items = 10
    h_input = np.arange(num_items, dtype=np.int32)
    d_input = DeviceArray.from_numpy(h_input)
    d_output = DeviceArray.empty(1, np.int32)

    transform_iter = TransformIterator(d_input, op, value_type=types.int32)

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


def test_cpp_stateful_op_transform_nested_in_zip():
    """Regression test: a stateful RawOp's state must still be correctly
    composed when its TransformIterator is nested inside another compound
    iterator (here, ZipIterator), which treats its children's `.state` /
    `.state_alignment` opaquely."""
    from cuda.compute import OpKind, TransformIterator, ZipIterator

    # Stateful op: scales its input by a state-provided factor.
    scale_factor = np.array([3], dtype=np.int32)
    state_data = scale_factor.tobytes()
    state_alignment = np.dtype(np.int32).alignment

    scale_source = """
    extern "C" __device__ void scale_by_state(void* state, void* input, void* output) {
        int factor = *static_cast<int*>(state);
        *static_cast<int*>(output) = *static_cast<int*>(input) * factor;
    }
    """
    scale_op = make_cpp_stateful_op(
        scale_source, state_data, "scale_by_state", state_alignment
    )

    # Stateless op: sums the two fields of the zipped pair.
    add_source = """
    struct Pair { int field_0; int field_1; };
    extern "C" __device__ void add_pair(void* input, void* output) {
        Pair* p = static_cast<Pair*>(input);
        *static_cast<int*>(output) = p->field_0 + p->field_1;
    }
    """
    add_op = make_cpp_op(add_source, "add_pair")

    num_items = 10
    h_x = np.arange(num_items, dtype=np.int32)
    h_y = np.arange(num_items, dtype=np.int32) * 100
    d_x = DeviceArray.from_numpy(h_x)
    d_y = DeviceArray.from_numpy(h_y)

    scaled_x = TransformIterator(d_x, scale_op, value_type=types.int32)
    zipped = ZipIterator(scaled_x, d_y)
    combined = TransformIterator(zipped, add_op, value_type=types.int32)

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
