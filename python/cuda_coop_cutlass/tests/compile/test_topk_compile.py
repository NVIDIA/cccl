# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile TopK payload and count profiles without launching kernels.

Each kernel targets SM80 and uses typed null pointers, so compilation does
not need a GPU. Runtime counts come from one Int64 kernel parameter. This
compiles the 64-bit path whose device checks precede narrowing to int;
static bounds are checked while building the plan. A store gives the first
result item a use. Undefined result positions are harmless here because
the kernel never runs.
"""

import cutlass
import pytest
from cutlass import cute
from cutlass.base_dsl.common import DSLRuntimeError
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop
from cuda.coop.cutlass._compiler._types import (
    ALL_PROVIDER_TYPES,
    INTEGER_VALUE_TYPES,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


def _compile(
    *,
    mode="min",
    pairs=False,
    dtype=cutlass.Int32,
    value_dtype=cutlass.Float64,
    partial=False,
    sorted_flag=False,
    tie_break="any",
    block=64,
    bad=None,
    static_k=None,
):
    """Compile one selection form while varying one input constraint.

    The helper covers keys or pairs through either frontend. Invalid profiles
    change group, count, or payload properties. Register tensors are accepted
    by the CUTLASS implementation. The null pointer is never used at runtime.
    """

    operation = getattr(coop, f"topk_{mode}_{'pairs' if pairs else 'keys'}")

    @cute.kernel
    def kernel(
        memory: cute.Pointer,
        count: cutlass.Int64,
        items_per_thread: cutlass.Constexpr,
    ):
        keys = coop.ThreadData(items_per_thread, dtype=dtype)
        values = coop.ThreadData(
            items_per_thread=1 if bad == "extent" else 2, dtype=value_dtype
        )
        keys[0], keys[1] = dtype(7), dtype(3)
        for item in cutlass.range_constexpr(values.items_per_thread):
            values[item] = value_dtype(item)
        group = coop.this_warp() if bad == "group" else coop.this_block()
        k = count if static_k is None else static_k
        valid = count if partial else None
        if cutlass.const_expr(bad == "uint64"):
            k = cutlass.Uint64(count)
        if cutlass.const_expr(bad == "float"):
            k = cutlass.Float32(1)
        if cutlass.const_expr(bad == "bool"):
            k = True
        if cutlass.const_expr(bad == "count-uint64"):
            valid = cutlass.Uint64(count)
        if cutlass.const_expr(bad == "scalar"):
            keys = cutlass.Int32(3)
        if cutlass.const_expr(bad == "register"):
            keys = cute.make_rmem_tensor(2, dtype)
            keys.fill(dtype(3))
        if cutlass.const_expr(pairs):
            result, _ = operation(
                group,
                keys,
                values,
                k=k,
                valid_items=valid,
                sorted=sorted_flag,
                tie_break=tie_break,
            )
        else:
            result = operation(
                group,
                keys,
                k=k,
                valid_items=valid,
                sorted=sorted_flag,
            )
        output = cute.make_tensor(memory, cute.make_layout(128))
        output[0] = cutlass.Int32(result[0])

    @cute.jit
    def launch(
        memory: cute.Pointer,
        count: cutlass.Int64,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(memory, count, items_per_thread).launch(grid=1, block=block)

    pointer = make_ptr(
        cutlass.Int32, 0, cutlass.AddressSpace.gmem, assumed_align=16
    )
    return cute.compile[(GPUArch("sm_80"),)](
        launch, pointer, cutlass.Int64(17), 2
    )


@pytest.mark.parametrize("mode", ("min", "max"))
@pytest.mark.parametrize("pairs", (False, True))
@pytest.mark.parametrize("partial", (False, True))
def test_entrypoints(mode, pairs, partial):
    assert _compile(mode=mode, pairs=pairs, partial=partial) is not None


@pytest.mark.parametrize("dtype", tuple(ALL_PROVIDER_TYPES))
def test_key_types(dtype):
    assert _compile(dtype=dtype, pairs=True, partial=True) is not None


@pytest.mark.parametrize("k", (0, 1, 128))
def test_static_counts(k):
    assert _compile(static_k=k) is not None


@pytest.mark.parametrize(
    "bad,pairs,message",
    (
        ("group", False, "this_block"),
        ("uint64", False, "integer"),
        ("float", False, "integer"),
        ("bool", False, "integer"),
        ("count-uint64", False, "integer"),
        ("scalar", False, "ThreadData"),
        ("extent", True, "matching"),
    ),
)
def test_invalid_profiles(bad, pairs, message):
    with pytest.raises(
        (TypeError, ValueError, NotImplementedError, DSLRuntimeError),
        match=message,
    ):
        _compile(bad=bad, pairs=pairs)


@pytest.mark.parametrize("k", (-1, 129, 1 << 32))
def test_static_out_of_range(k):
    with pytest.raises((ValueError, DSLRuntimeError), match=r"in \[0, 128\]"):
        _compile(static_k=k)


def test_multidimensional_block_rejected():
    with pytest.raises((ValueError, DSLRuntimeError), match="one-dimensional"):
        _compile(block=(8, 4, 2))


def test_register_conversion():
    assert _compile(bad="register") is not None


@pytest.mark.parametrize("mode", ("min", "max"))
@pytest.mark.parametrize("pairs", (False, True))
@pytest.mark.parametrize("partial", (False, True))
def test_sorted_entrypoints(mode, pairs, partial):
    assert (
        _compile(mode=mode, pairs=pairs, partial=partial, sorted_flag=True)
        is not None
    )


@pytest.mark.parametrize("dtype", tuple(ALL_PROVIDER_TYPES))
@pytest.mark.parametrize("sorted_flag", (False, True))
def test_lowest_index_key_types(dtype, sorted_flag):
    assert (
        _compile(
            dtype=dtype,
            value_dtype=cutlass.Int32,
            pairs=True,
            partial=True,
            sorted_flag=sorted_flag,
            tie_break="lowest_index",
        )
        is not None
    )


@pytest.mark.parametrize("value_dtype", tuple(INTEGER_VALUE_TYPES))
def test_lowest_index_value_types(value_dtype):
    assert (
        _compile(
            dtype=cutlass.Float32,
            value_dtype=value_dtype,
            pairs=True,
            sorted_flag=True,
            tie_break="lowest_index",
        )
        is not None
    )


@pytest.mark.parametrize("block", (48, 192))
@pytest.mark.parametrize("sorted_flag", (True, False))
def test_non_power_of_two_ordered_blocks(block, sorted_flag):
    assert (
        _compile(
            dtype=cutlass.BFloat16,
            value_dtype=cutlass.Int32,
            pairs=True,
            block=block,
            sorted_flag=sorted_flag,
            tie_break="lowest_index",
        )
        is not None
    )


def test_invalid_ordering_profiles():
    with pytest.raises((TypeError, DSLRuntimeError), match="integer values"):
        _compile(
            pairs=True,
            value_dtype=cutlass.Float32,
            tie_break="lowest_index",
        )
    with pytest.raises((TypeError, DSLRuntimeError), match="bool"):
        _compile(sorted_flag=1)
    with pytest.raises((ValueError, DSLRuntimeError), match="tie_break"):
        _compile(pairs=True, tie_break="first")
