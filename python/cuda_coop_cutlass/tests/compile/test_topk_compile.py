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
from cuda.coop.cutlass._compiler._types import ALL_PROVIDER_TYPES

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


def _compile(
    *,
    mode="min",
    pairs=False,
    dtype=cutlass.Int32,
    partial=False,
    block=64,
    bad=None,
    static_k=None,
    warp_width=None,
    register=False,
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
            items_per_thread=1 if bad == "extent" else 2, dtype=cutlass.Float64
        )
        keys[0], keys[1] = dtype(7), dtype(3)
        for item in cutlass.range_constexpr(values.items_per_thread):
            values[item] = cutlass.Float64(item)
        if cutlass.const_expr(warp_width is not None):
            group = coop.this_warp()
            if cutlass.const_expr(warp_width < 32):
                group = group.group_by(warp_width)
        else:
            group = coop.this_thread() if bad == "group" else coop.this_block()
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
        if cutlass.const_expr(register):
            keys = cute.make_rmem_tensor(2, dtype)
            keys.fill(dtype(3))
        if cutlass.const_expr(pairs):
            result, _ = operation(group, keys, values, k=k, valid_items=valid)
        else:
            result = operation(group, keys, k=k, valid_items=valid)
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
        cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=16
    )
    return cute.compile[(GPUArch("sm_80"),)](
        launch, pointer, cutlass.Int64(17), 2
    )


@pytest.mark.parametrize("mode", ("min", "max"))
@pytest.mark.parametrize("pairs", (False, True))
@pytest.mark.parametrize("partial", (False, True))
def test_entrypoints(mode, pairs, partial):
    assert _compile(mode=mode, pairs=pairs, partial=partial) is not None


@pytest.mark.parametrize(
    "width,mode,pairs,dtype,partial,register",
    (
        (32, "min", False, cutlass.Int8, False, False),
        (16, "max", True, cutlass.Float32, False, True),
        (32, "min", True, cutlass.Int64, True, False),
        (16, "max", False, cutlass.Uint16, True, False),
    ),
)
def test_warp_entrypoints(width, mode, pairs, dtype, partial, register):
    assert (
        _compile(
            warp_width=width,
            mode=mode,
            pairs=pairs,
            dtype=dtype,
            partial=partial,
            register=register,
        )
        is not None
    )


@pytest.mark.parametrize("dtype", tuple(ALL_PROVIDER_TYPES))
def test_key_types(dtype):
    assert _compile(dtype=dtype, pairs=True, partial=True) is not None


@pytest.mark.parametrize("k", (0, 1, 128))
def test_static_counts(k):
    assert _compile(static_k=k) is not None


@pytest.mark.parametrize(
    "bad,pairs,message",
    (
        ("group", False, "group"),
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
    assert _compile(register=True) is not None
