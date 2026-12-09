# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile both striped sorts and reject unsupported contracts on SM80."""

import cutlass
import pytest
from cutlass import cute
from cutlass._mlir.dialects import arith
from cutlass.base_dsl.common import DSLRuntimeError
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


def _compile(launch, *args):
    output = make_ptr(
        cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=16
    )
    return cute.compile[(GPUArch("sm_80"),)](launch, output, *args)


@pytest.mark.parametrize("width", (1, 2, 4, 8, 16, 32))
def test_register_payloads(width):
    @cute.kernel
    def kernel(output: cute.Pointer, count: cutlass.Int64):
        group = coop.this_warp().group_by(width)
        keys = cute.make_rmem_tensor(3, cutlass.Uint16)
        ids = coop.ThreadData(3, dtype=cutlass.Int32)
        for item in cutlass.range_constexpr(3):
            keys[item] = cutlass.Uint16(item)
            ids[item] = cutlass.Int32(item)
        lowest = coop.bitonic_sort_keys(group, keys, valid_items=count)
        highest, tags = coop.bitonic_sort_pairs(
            group, keys.load(), ids, descending=True
        )
        dst = cute.make_tensor(output, cute.make_layout(1))
        dst[0] = cutlass.Int32(lowest[0]) + cutlass.Int32(highest[0]) + tags[0]

    @cute.jit
    def launch(output: cute.Pointer, count: cutlass.Int64):
        kernel(output, count).launch(grid=1, block=(8, 4, 2))

    assert _compile(launch, cutlass.Int64(1)) is not None


@pytest.mark.parametrize(
    "sort_pairs", (coop.bitonic_sort_pairs, coop.merge_sort_pairs)
)
def test_raw_signless_items(sort_pairs):
    @cute.kernel
    def kernel(output: cute.Pointer, key: cutlass.Uint32, tag: cutlass.Int32):
        keys = coop.ThreadData.from_values(
            arith.addi(key.ir_value(), key.ir_value()), dtype=cutlass.Uint32
        )
        tags = coop.ThreadData.from_values(
            arith.addi(tag.ir_value(), tag.ir_value()), dtype=cutlass.Int32
        )
        sorted_keys, sorted_tags = sort_pairs(coop.this_warp(), keys, tags)
        dst = cute.make_tensor(output, cute.make_layout(1))
        dst[0] = cutlass.Int32(sorted_keys[0]) + sorted_tags[0]

    @cute.jit
    def launch(output: cute.Pointer, key: cutlass.Uint32, tag: cutlass.Int32):
        kernel(output, key, tag).launch(grid=1, block=32)

    assert _compile(launch, cutlass.Uint32(3), cutlass.Int32(-1)) is not None


@pytest.mark.parametrize(
    "case,match",
    [
        ("block", "warp"),
        ("negative", "valid_items"),
        ("too_many", "valid_items"),
        ("bool", "valid_items"),
        ("extent", "extent"),
    ],
)
def test_invalid_inputs(case, match):
    count = {"negative": -1, "too_many": 17, "bool": True}.get(case)

    @cute.kernel
    def kernel(output: cute.Pointer):
        group = coop.this_warp().group_by(8)
        keys = coop.ThreadData(2, dtype=cutlass.Int32)
        keys[0], keys[1] = cutlass.Int32(1), cutlass.Int32(2)
        if cutlass.const_expr(case == "block"):
            result = coop.bitonic_sort_keys(coop.this_block(), keys)
        elif cutlass.const_expr(case == "extent"):
            ids = coop.ThreadData(1, dtype=cutlass.Int32)
            ids[0] = cutlass.Int32(1)
            result, _ = coop.bitonic_sort_pairs(group, keys, ids)
        else:
            result = coop.bitonic_sort_keys(group, keys, valid_items=count)
        cute.make_tensor(output, cute.make_layout(1))[0] = result[0]

    @cute.jit
    def launch(output: cute.Pointer):
        kernel(output).launch(grid=1, block=32)

    with pytest.raises(
        (TypeError, ValueError, NotImplementedError, DSLRuntimeError),
        match=match,
    ):
        _compile(launch)
