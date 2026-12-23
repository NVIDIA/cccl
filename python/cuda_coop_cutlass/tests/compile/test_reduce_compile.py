# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile Reduce payloads and controls without executing a kernel.

Typed null pointers and an explicit SM80 target exercise specialization,
provider compilation, and result typing. Runtime tests check result ownership
and numerical behavior.
"""

import cutlass
import numpy as np
import pytest
from cutlass import cute
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


def _pointer(dtype=cutlass.Int32):
    return make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=16)


@pytest.mark.parametrize(
    "algorithm", (None, "raking_commutative_only", "raking", "warp_reductions")
)
@pytest.mark.parametrize("array", (False, True))
def test_scalar_and_payload(algorithm, array):
    @cute.kernel
    def kernel(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        value = cutlass.Int32(cute.arch.thread_idx()[0])
        if cutlass.const_expr(array):
            payload = coop.ThreadData(items_per_thread, dtype=cutlass.Int32)
            payload[0] = value
            payload[1] = value
            value = payload
        result = coop.reduce(
            coop.this_block(),
            value,
            binary_op="max",
            algorithm=algorithm,
        )
        if coop.this_block().rank() == 0:
            cute.make_tensor(memory, cute.make_layout(1))[0] = result

    @cute.jit
    def launch(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        kernel(memory, items_per_thread).launch(grid=1, block=(8, 4, 2))

    assert cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), 2) is not None


@pytest.mark.parametrize(
    "dtype",
    (
        cutlass.Int8,
        cutlass.Uint8,
        cutlass.Int16,
        cutlass.Uint16,
        cutlass.Int32,
        cutlass.Uint32,
        cutlass.Int64,
        cutlass.Uint64,
        cutlass.Float32,
        cutlass.Float64,
    ),
)
def test_typed_result_consumption(dtype):
    """Use a reduction result as typed input to another reduction.

    The first scalar enters a ThreadData payload and then a second collective.
    This checks that the result retains a usable scalar type throughout the
    compiler path, including narrow integers and floating-point values.
    """

    @cute.kernel
    def kernel(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        first = coop.sum(coop.this_block(), dtype(1))
        value = dtype(0)
        if coop.this_block().rank() == 0:
            value = first
        payload = coop.ThreadData(items_per_thread, dtype=dtype, values=[value])
        result = coop.reduce(coop.this_block(), payload, binary_op="max")
        if coop.this_block().rank() == 0:
            cute.make_tensor(memory, cute.make_layout(1))[0] = result

    @cute.jit
    def launch(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        kernel(memory, items_per_thread).launch(grid=1, block=32)

    assert (
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer(dtype), 1)
        is not None
    )


@pytest.mark.parametrize(
    "dtype", (cutlass.Int32, cutlass.Int64, cutlass.Uint32, cutlass.Uint64)
)
@pytest.mark.parametrize("warp", (False, True))
def test_dynamic_prefix_compile(dtype, warp):
    """Compile prefix counts with signed and unsigned 32- and 64-bit types.

    The count remains a runtime operand for both block and logical-warp
    reductions. This checks the accepted operand types; separate runtime cases
    check values outside the valid range.
    """

    @cute.kernel
    def kernel(memory: cute.Pointer, count: dtype):
        if cutlass.const_expr(warp):
            group = coop.this_warp().group_by(8)
        else:
            group = coop.this_block()
        result = coop.sum(group, cutlass.Int32(1), valid_items=count)
        if group.rank() == 0:
            cute.make_tensor(memory, cute.make_layout(64))[
                coop.this_block().rank()
            ] = result

    @cute.jit
    def launch(memory: cute.Pointer, count: dtype):
        kernel(memory, count).launch(grid=1, block=(8, 4, 2))

    assert (
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), dtype(5))
        is not None
    )


@pytest.mark.parametrize(
    "case, expected",
    (
        ("zero", "valid_items.*positive integer"),
        ("too_many", "valid_items.*exceeds group size"),
        ("array_prefix", "valid_items is not supported for array inputs"),
        ("broadcast", "unexpected keyword.*broadcast"),
        ("thread_op", "this_thread.*supports only sum"),
        ("thread_dtype", "Float32/Int32"),
        ("thread_float16", "Float32/Int32"),
        ("thread_bfloat16", "Float32/Int32"),
        ("thread_seed_dtype", "initial_value.*dtype"),
        ("thread_unsigned_seed", "initial_value.*dtype"),
        (
            "thread_payload_seed",
            "reduce this_thread.*initial_value must be a scalar",
        ),
        (
            "thread_ssa_seed",
            "reduce this_thread.*initial_value must be a scalar",
        ),
        ("thread_storage", "TempStorage is supported only for block groups"),
        ("thread_valid_items", "this_thread.*valid_items"),
        ("thread_algorithm", "this_thread.*algorithm"),
        ("block_seed", "initial_value requires this_thread"),
        (
            "mapped_warp",
            "requires explicit barrier_ids",
        ),
        (
            "cluster",
            "requires a thread, block, physical warp, or logical warp group",
        ),
        ("warp_array_prefix", "valid_items is not supported for array inputs"),
        (
            "warp_array_runtime_prefix",
            "valid_items is not supported for array inputs",
        ),
        ("warp_storage", "TempStorage is supported only for block groups"),
        ("non_power_partition", "only one non-power-of-two group"),
        ("undersized_storage", "(?i)(capacity|size|smaller)"),
        ("warp_algorithm", "BlockReduce|block group"),
        ("bitwise_float", "integer dtype"),
        ("callback", "custom callbacks"),
        ("nondeterministic", "algorithm must be one of"),
        ("literal_overflow", "not representable"),
    ),
)
def test_invalid_controls(case, expected):
    @cute.kernel
    def kernel():
        group = coop.this_block()
        value = cutlass.Int32(1)
        if cutlass.const_expr(case == "zero"):
            coop.sum(group, value, valid_items=0)
        elif cutlass.const_expr(case == "too_many"):
            coop.sum(group, value, valid_items=65)
        elif cutlass.const_expr(case == "array_prefix"):
            coop.sum(
                group,
                coop.ThreadData(
                    items_per_thread=1, dtype=cutlass.Int32, values=[value]
                ),
                valid_items=1,
            )
        elif cutlass.const_expr(case == "broadcast"):
            coop.sum(group, value, broadcast=True)
        elif cutlass.const_expr(case == "thread_op"):
            coop.reduce(coop.this_thread(), value, binary_op="max")
        elif cutlass.const_expr(case == "thread_dtype"):
            coop.sum(coop.this_thread(), cutlass.Uint32(1))
        elif cutlass.const_expr(case == "thread_float16"):
            coop.sum(coop.this_thread(), cutlass.Float16(1))
        elif cutlass.const_expr(case == "thread_bfloat16"):
            coop.sum(coop.this_thread(), cutlass.BFloat16(1))
        elif cutlass.const_expr(case == "thread_seed_dtype"):
            coop.sum(
                coop.this_thread(), value, initial_value=cutlass.Float32(4)
            )
        elif cutlass.const_expr(case == "thread_unsigned_seed"):
            coop.sum(coop.this_thread(), value, initial_value=cutlass.Uint32(4))
        elif cutlass.const_expr(case == "thread_payload_seed"):
            payload = coop.ThreadData.from_values([value], dtype=cutlass.Int32)
            coop.sum(coop.this_thread(), value, initial_value=payload)
        elif cutlass.const_expr(case == "thread_ssa_seed"):
            fragment = cute.make_rmem_tensor((1,), cutlass.Int32)
            fragment.fill(value)
            coop.sum(coop.this_thread(), value, initial_value=fragment.load())
        elif cutlass.const_expr(case == "thread_storage"):
            coop.sum(coop.this_thread(), value, temp_storage=coop.TempStorage())
        elif cutlass.const_expr(case == "thread_valid_items"):
            coop.sum(coop.this_thread(), value, valid_items=1.5)
        elif cutlass.const_expr(case == "thread_algorithm"):
            coop.sum(coop.this_thread(), value, algorithm="bad")
        elif cutlass.const_expr(case == "block_seed"):
            coop.sum(group, value, initial_value=value)
        elif cutlass.const_expr(case == "mapped_warp"):
            coop.sum(group.group_by(2), value)
        elif cutlass.const_expr(case == "cluster"):
            coop.sum(coop.this_cluster(), value)
        elif cutlass.const_expr(
            case in ("warp_array_prefix", "warp_array_runtime_prefix")
        ):
            count = 1
            if cutlass.const_expr(case == "warp_array_runtime_prefix"):
                count = cutlass.Int32(1)
            coop.sum(
                coop.this_warp(),
                coop.ThreadData(
                    items_per_thread=1, dtype=cutlass.Int32, values=[value]
                ),
                valid_items=count,
            )
        elif cutlass.const_expr(case == "non_power_partition"):
            lanes = coop.this_warp().group_by(12, exhaustive=False)
            if lanes.is_member():
                coop.sum(lanes, value)
        elif cutlass.const_expr(case == "warp_storage"):
            coop.sum(
                coop.this_warp(),
                value,
                temp_storage=coop.TempStorage(),
            )
        elif cutlass.const_expr(case == "undersized_storage"):
            coop.sum(
                group,
                value,
                temp_storage=coop.TempStorage(1),
            )
        elif cutlass.const_expr(case == "warp_algorithm"):
            coop.sum(
                coop.this_warp(),
                value,
                algorithm="raking",
            )
        elif cutlass.const_expr(case == "bitwise_float"):
            coop.reduce(group, cutlass.Float32(1), binary_op="bit_and")
        elif cutlass.const_expr(case == "callback"):
            coop.reduce(group, value, binary_op=lambda a, b: a + b)
        elif cutlass.const_expr(case == "literal_overflow"):
            coop.sum(group, 1 << 40)
        else:
            coop.sum(
                group,
                value,
                algorithm="warp_reductions_nondeterministic",
            )

    @cute.jit
    def launch():
        kernel().launch(grid=1, block=64)

    with pytest.raises(Exception, match=expected):
        cute.compile[(GPUArch("sm_80"),)](launch)


def test_missing_exact_block():
    @cute.kernel
    def kernel():
        coop.sum(coop.this_block(), cutlass.Int32(1))

    @cute.jit
    def launch(block_size: cutlass.Int32):
        kernel().launch(grid=1, block=(block_size, 1, 1))

    with pytest.raises(Exception, match="exact block dimensions"):
        cute.compile[(GPUArch("sm_80"),)](launch, 64)


@pytest.mark.parametrize("dtype", (cutlass.Int32, np.int32, np.dtype("int32")))
@pytest.mark.parametrize("arg", ("value", "initial_value"))
def test_thread_sum_rejects_dtype_tokens(dtype, arg):
    @cute.kernel
    def kernel():
        if cutlass.const_expr(arg == "value"):
            coop.sum(coop.this_thread(), dtype)
        else:
            coop.sum(coop.this_thread(), cutlass.Int32(1), initial_value=dtype)

    @cute.jit
    def launch():
        kernel().launch(grid=1, block=1)

    with pytest.raises(
        TypeError, match=rf"reduce this_thread\(\) {arg} must be a scalar"
    ):
        cute.compile[(GPUArch("sm_80"),)](launch)


@pytest.mark.parametrize("context", ("host_launcher", "device_operator"))
def test_thread_sum_requires_enclosing_kernel(context):
    @cute.jit
    def subtotal(lhs: cutlass.Int32, rhs: cutlass.Int32) -> cutlass.Int32:
        return coop.sum(coop.this_thread(), lhs, initial_value=rhs)

    with pytest.raises(Exception, match="while tracing a CuTe kernel"):
        if context == "host_launcher":
            cute.compile[(GPUArch("sm_80"),)](subtotal, 1, 2)
        else:
            coop.compile_operator(subtotal, cutlass.Int32, arch="sm_80")


def test_thread_sum_with_runtime_block_size():
    @cute.jit
    def subtotal(value: cutlass.Int32):
        return coop.sum(coop.this_thread(), value, initial_value=value)

    @cute.kernel
    def kernel(memory: cute.Pointer):
        idx = cute.arch.thread_idx()[0]
        memory[idx] = subtotal(idx)

    @cute.jit
    def launch(memory: cute.Pointer, threads: cutlass.Int32):
        kernel(memory).launch(grid=1, block=(threads, 1, 1))

    assert cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), 37) is not None


@pytest.mark.parametrize("ssa", (False, True))
def test_register_payload_boundary(ssa):
    """Compile native register tensors and loaded SSA payloads."""

    @cute.kernel
    def kernel(memory: cute.Pointer):
        fragment = cute.make_rmem_tensor((2,), cutlass.Int32)
        fragment.fill(cutlass.Int32(1))
        if cutlass.const_expr(ssa):
            value = fragment.load()
        else:
            value = fragment
        result = coop.sum(coop.this_block(), value)
        if coop.this_block().rank() == 0:
            cute.make_tensor(memory, cute.make_layout(1))[0] = result

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=32)

    assert cute.compile[(GPUArch("sm_80"),)](launch, _pointer()) is not None


@pytest.mark.parametrize("items_per_thread", [1, 4])
@pytest.mark.parametrize("width", [8, 32])
@pytest.mark.parametrize(
    "form", ["thread_data", "register_tensor", "tensor_ssa"]
)
def test_warp_payload_forms(items_per_thread, width, form):
    """Compile CUB warp-array overloads and CuTe register conversions."""

    @cute.kernel
    def kernel(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        group = coop.this_warp()
        if cutlass.const_expr(width != 32):
            group = group.group_by(width)
        payload = coop.load(group, memory, items_per_thread=items_per_thread)
        if cutlass.const_expr(form == "register_tensor"):
            values = payload.to_register_tensor()
        elif cutlass.const_expr(form == "tensor_ssa"):
            values = payload.to_tensor_ssa()
        else:
            values = payload
        total = coop.sum(group, values)
        largest = coop.reduce(group, values, binary_op="max")
        if group.rank() == 0:
            cute.make_tensor(memory, cute.make_layout(64))[
                coop.this_block().rank()
            ] = total + largest

    @cute.jit
    def launch(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        kernel(memory, items_per_thread).launch(grid=1, block=64)

    assert (
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), items_per_thread)
        is not None
    )


@pytest.mark.parametrize(
    "case, expected",
    (
        ("duplicate", "distinct and in"),
        ("zero", "distinct and in"),
        ("too_large", "distinct and in"),
        ("boolean", "static integers"),
        ("dynamic", "static integers"),
        ("missing", "one ID per complete warp pair"),
        ("extra", "one ID per complete warp pair"),
        ("conflict", "already belongs to another warp pair"),
        ("wrong_width", "requires block.group_by"),
        ("wrong_group", "requires block.group_by"),
        ("unaligned_exhaustive", "first_warp requires"),
        ("no_complete_pair", "exceeds the resolved parent"),
        ("algorithm", "does not accept"),
        ("valid_items", "does not accept"),
        ("payload", "one scalar"),
        ("dtype", "Int32 and Float32"),
        ("operator", "sum and max only"),
    ),
)
def test_warp_pair_rejections(case, expected):
    @cute.kernel
    def kernel():
        block = coop.this_block()
        pair = block.group_by(2)
        x = cutlass.Int32(1)
        if cutlass.const_expr(case == "duplicate"):
            coop.sum(pair, x, barrier_ids=(1, 1))
        elif cutlass.const_expr(case == "zero"):
            coop.sum(pair, x, barrier_ids=(0, 1))
        elif cutlass.const_expr(case == "too_large"):
            coop.sum(pair, x, barrier_ids=(1, 16))
        elif cutlass.const_expr(case == "boolean"):
            coop.sum(pair, x, barrier_ids=(True, 2))
        elif cutlass.const_expr(case == "dynamic"):
            coop.sum(pair, x, barrier_ids=(x, 2))
        elif cutlass.const_expr(case == "missing"):
            coop.sum(pair, x, barrier_ids=(1,))
        elif cutlass.const_expr(case == "extra"):
            coop.sum(pair, x, barrier_ids=(1, 2, 3))
        elif cutlass.const_expr(case == "conflict"):
            coop.sum(pair, x, barrier_ids=(1, 2))
            coop.sum(pair, x, barrier_ids=(2, 1))
        elif cutlass.const_expr(case == "wrong_width"):
            coop.sum(block.group_by(4), x, barrier_ids=(1,))
        elif cutlass.const_expr(case == "wrong_group"):
            coop.sum(block, x, barrier_ids=(1,))
        elif cutlass.const_expr(case == "unaligned_exhaustive"):
            block.group_by(2, first_warp=1)
        elif cutlass.const_expr(case == "no_complete_pair"):
            tail = block.group_by(2, first_warp=3, exhaustive=False)
            coop.sum(tail, x, barrier_ids=(1,))
        elif cutlass.const_expr(case == "algorithm"):
            coop.sum(pair, x, algorithm="raking", barrier_ids=(1, 2))
        elif cutlass.const_expr(case == "valid_items"):
            coop.sum(pair, x, valid_items=63, barrier_ids=(1, 2))
        elif cutlass.const_expr(case == "payload"):
            values = coop.ThreadData.from_values([x], dtype=cutlass.Int32)
            coop.sum(pair, values, barrier_ids=(1, 2))
        elif cutlass.const_expr(case == "dtype"):
            coop.sum(pair, cutlass.Int64(1), barrier_ids=(1, 2))
        elif cutlass.const_expr(case == "operator"):
            coop.reduce(pair, x, binary_op="bit_or", barrier_ids=(1, 2))

    @cute.jit
    def launch():
        kernel().launch(grid=1, block=128)

    with pytest.raises(Exception, match=expected):
        cute.compile[(GPUArch("sm_80"),)](launch)


def test_pair_barriers_scoped_to_kernel():
    """Two kernels in a trace can assign the same IDs in different orders."""

    @cute.kernel
    def kernel(out: cute.Pointer, ids: cutlass.Constexpr):
        pair = coop.this_block().group_by(2)
        result = coop.sum(pair, cutlass.Int32(1), barrier_ids=ids)
        if pair.rank() == 0:
            out[pair.rank("block")] = result

    @cute.jit
    def launch(out: cute.Pointer):
        kernel(out, (1, 15)).launch(grid=1, block=128)
        kernel(out, (15, 1)).launch(grid=1, block=128)

    assert cute.compile[(GPUArch("sm_80"),)](launch, _pointer()) is not None
