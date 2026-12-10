# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check numeric casts before register export and dtype selector adaptation."""

from copy import copy, deepcopy

import cutlass
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime_support import device_array

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize(
    "source_type,destination_type,source_value,numpy_type",
    [
        (cutlass.Uint8, cutlass.Int32, 200, np.int32),
        (cutlass.Int32, cutlass.Uint8, -1, np.uint8),
        (cutlass.Uint16, cutlass.Uint32, 60000, np.uint32),
        (cutlass.Uint32, cutlass.Uint64, 0xFFFFFFFF, np.uint64),
        (cutlass.Uint32, cutlass.Float64, 3000000000, np.float64),
        (cutlass.Float32, cutlass.Uint32, 3000000000, np.uint32),
    ],
)
def test_export_signedness(
    source_type, destination_type, source_value, numpy_type
):
    @cute.kernel
    def kernel(destination: cute.Pointer, value: source_type):
        payload = coop.ThreadData.from_values(value, dtype=source_type)
        immutable = payload.to_tensor_ssa(dtype=destination_type)
        mutable = payload.to_register_tensor(dtype=destination_type)
        output = cute.make_tensor(destination, cute.make_layout(2))
        output[0] = immutable[0]
        output[1] = mutable[0]

    @cute.jit
    def launch(destination: cute.Pointer, value: source_type):
        kernel(destination, value).launch(grid=1, block=1)

    output = np.zeros(2, dtype=numpy_type)
    with device_array(output) as destination:
        launch(destination, source_type(source_value))
    expected = np.full(2, source_value).astype(numpy_type)
    np.testing.assert_array_equal(output, expected)


def test_export_narrows_typed_cute_constant():
    @cute.kernel
    def kernel(destination: cute.Pointer):
        payload = coop.ThreadData.from_values(cutlass.Int32(300))
        output = cute.make_tensor(destination, cute.make_layout(1))
        output[0] = payload.to_tensor_ssa(dtype=cutlass.Uint8)[0]

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=1)

    output = np.zeros(1, dtype=np.uint8)
    with device_array(output) as destination:
        launch(destination)
    assert output[0] == 44


@pytest.mark.parametrize(
    "selector", [cutlass.Int64, np.int64, np.dtype("int64"), int]
)
def test_casting_constructors_accept_runtime_values(selector):
    source_value = 7 if selector is int else 0xFFFFFFFF

    @cute.kernel
    def kernel(destination: cute.Pointer, value: cutlass.Uint32):
        payload = coop.ThreadData.from_fn(1, lambda _: value, dtype=selector)
        registers = cute.make_rmem_tensor(1, cutlass.Uint32)
        registers[0] = value
        from_registers = coop.ThreadData.from_register_tensor(
            registers, dtype=selector
        )
        from_vector = coop.ThreadData.from_vector(
            registers.load(), dtype=selector
        )
        from_payload = coop.ThreadData.from_payload(
            coop.ThreadData.from_values(value), dtype=selector
        )
        output = cute.make_tensor(destination, cute.make_layout(4))
        output[0] = payload.to_tensor_ssa(dtype=cutlass.Int64)[0]
        output[1] = from_registers.to_tensor_ssa(dtype=cutlass.Int64)[0]
        output[2] = from_vector.to_tensor_ssa(dtype=cutlass.Int64)[0]
        output[3] = from_payload.to_tensor_ssa(dtype=cutlass.Int64)[0]

    @cute.jit
    def launch(destination: cute.Pointer, value: cutlass.Uint32):
        kernel(destination, value).launch(grid=1, block=1)

    output = np.zeros(4, dtype=np.int64)
    with device_array(output) as destination:
        launch(destination, cutlass.Uint32(source_value))
    np.testing.assert_array_equal(output, [source_value] * 4)


@pytest.mark.parametrize("operation", ["from_payload", "copy", "deepcopy"])
def test_subclass_conversion_reads_stored_items(operation):
    # Copies and conversions read the stored items, as primitives do.
    class ShiftedItems(coop.ThreadData):
        def __getitem__(self, index):
            return super().__getitem__(index) + cutlass.Int32(10)

    @cute.kernel
    def kernel(direct: cute.Pointer, converted: cute.Pointer):
        block = coop.this_block()
        first = cutlass.Int32(cute.arch.thread_idx()[0]) * 2
        source = ShiftedItems.from_values(first, first + 1)
        coop.store(block, direct, source)
        if cutlass.const_expr(operation == "from_payload"):
            result = coop.ThreadData.from_payload(source, dtype=cutlass.Float32)
        elif cutlass.const_expr(operation == "copy"):
            result = copy(source)
        else:
            result = deepcopy(source)
        coop.store(block, converted, result)

    @cute.jit
    def launch(direct: cute.Pointer, converted: cute.Pointer):
        kernel(direct, converted).launch(grid=1, block=32)

    direct = np.zeros(64, dtype=np.int32)
    converted = np.zeros(
        64, dtype=np.float32 if operation == "from_payload" else np.int32
    )
    with (
        device_array(direct) as reference,
        device_array(converted) as destination,
    ):
        launch(reference, destination)
    np.testing.assert_array_equal(direct, np.arange(64))
    np.testing.assert_array_equal(converted, direct)


@pytest.mark.parametrize("numpy_values", [False, True])
def test_numpy_scalar_values_and_nested_shape_export(numpy_values):
    shape = (1, 2) if numpy_values else (np.int64(1), np.int32(2))
    first = np.int32(1) if numpy_values else 1
    second = np.int32(2) if numpy_values else 2

    @cute.kernel
    def kernel(destination: cute.Pointer):
        payload = coop.ThreadData.from_values(first, second, dtype=np.int32)
        vector = payload.to_tensor_ssa(shape=shape)
        registers = coop.ThreadData.from_fn(
            2, lambda i: i + 3, dtype=np.dtype("int32")
        ).to_register_tensor(shape=shape)
        output = cute.make_tensor(destination, cute.make_layout(4))
        output[0] = vector[0]
        output[1] = vector[1]
        output[2] = registers[0]
        output[3] = registers[1]

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=1)

    output = np.zeros(4, dtype=np.int32)
    with device_array(output) as destination:
        launch(destination)
    np.testing.assert_array_equal(output, [1, 2, 3, 4])


@pytest.mark.parametrize(
    "operation",
    ("store_ssa", "store_rmem", "exchange", "shuffle", "scan", "sum"),
)
def test_cute_register_forms_as_collective_input(operation):
    """Pass CuTe register forms straight to the collectives that read them."""

    @cute.kernel
    def kernel(destination: cute.Pointer):
        block = coop.this_block()
        ones = coop.ThreadData.from_values(
            cutlass.Int32(1), cutlass.Int32(1), dtype=cutlass.Int32
        )
        values = ones.to_tensor_ssa()
        if cutlass.const_expr(operation == "store_ssa"):
            coop.store(block, destination, values)
        elif cutlass.const_expr(operation == "store_rmem"):
            coop.store(block, destination, ones.to_register_tensor())
        elif cutlass.const_expr(operation == "exchange"):
            coop.store(block, destination, coop.exchange(block, values))
        elif cutlass.const_expr(operation == "shuffle"):
            result = coop.shuffle(block, values, mode="down")
            if cute.arch.thread_idx()[0] == 31:
                result[1] = cutlass.Int32(0)
            coop.store(block, destination, result)
        elif cutlass.const_expr(operation == "scan"):
            coop.store(block, destination, coop.inclusive_sum(block, values))
        else:
            total = coop.sum(block, values)
            if cute.arch.thread_idx()[0] == 0:
                cute.make_tensor(destination, cute.make_layout(1))[0] = total

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    observed = np.zeros(64, dtype=np.int32)
    with device_array(observed) as destination:
        launch(destination)
    expected = np.ones_like(observed)
    if operation == "sum":
        expected[:] = 0
        expected[0] = 64
    elif operation == "scan":
        expected = np.arange(1, 65)
    elif operation == "shuffle":
        expected[-1] = 0
    np.testing.assert_array_equal(observed, expected)
