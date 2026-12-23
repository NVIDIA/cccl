# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile group queries and synchronization with explicit launch facts.

An SM80 target and typed null pointers permit compilation without a kernel
launch. The cases check query result types, supported hierarchy relations,
and which methods need exact dimensions. They do not execute the query
writes or synchronization calls.
"""

import cutlass
import pytest
from cutlass import cute
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


def _pointer():
    return make_ptr(cutlass.Uint64, 0, cute.AddressSpace.gmem, assumed_align=16)


def test_hierarchy_compile():
    """Compile mixed hierarchy queries, including nonexhaustive mappings.

    Non-power-of-two lane groups and mapped warp groups exercise query support
    beyond the groups accepted by Load and Store. Type assertions check a
    32-bit block rank, 64-bit grid-related counts, and an 8-bit membership
    flag as the default result types.
    """

    @cute.kernel
    def kernel(memory: cute.Pointer):
        output = cute.make_tensor(memory, cute.make_layout(32))
        thread = coop.this_thread()
        warp = coop.this_warp()
        block = coop.this_block()
        grid = coop.this_grid()
        lanes = warp.group_by(3, exhaustive=False)
        warps = block.group_by(2, exhaustive=False)
        assert isinstance(block.rank(), cutlass.Uint32)
        assert isinstance(block.count("grid"), cutlass.Uint64)
        assert isinstance(grid.count(), cutlass.Uint64)
        assert isinstance(lanes.is_member(), cutlass.Uint8)
        output[0] = thread.rank("block")
        output[1] = warp.count("block")
        output[2] = grid.count()
        output[3] = lanes.count()
        output[4] = warps.is_member()
        output[5] = warps.count("block")
        thread.sync()
        warp.sync()
        block.sync_aligned()

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=(2, 3, 1), block=(8, 4, 3))

    assert cute.compile[(GPUArch("sm_80"),)](launch, _pointer()) is not None


@pytest.mark.parametrize("method", ("rank", "count", "is_member", "sync"))
def test_missing_exact_block(method):
    @cute.kernel
    def kernel(memory: cute.Pointer):
        value = getattr(coop.this_block(), method)()
        if cutlass.const_expr(method != "sync"):
            cute.make_tensor(memory, cute.make_layout(1))[0] = value

    @cute.jit
    def launch(memory: cute.Pointer, size: cutlass.Int32):
        kernel(memory).launch(grid=1, block=(size, 1, 1))

    with pytest.raises(Exception, match="exact block dimensions"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), 64)


@pytest.mark.parametrize("group_kind", ("grid", "mapped"))
@pytest.mark.parametrize("method", ("sync", "sync_aligned"))
def test_unsupported_synchronization(group_kind, method):
    @cute.kernel
    def kernel():
        if cutlass.const_expr(group_kind == "grid"):
            group = coop.this_grid()
        else:
            group = coop.this_block().group_by(2)
        getattr(group, method)()

    @cute.jit
    def launch():
        kernel().launch(grid=1, block=64)

    with pytest.raises(Exception, match="synchronization"):
        cute.compile[(GPUArch("sm_80"),)](launch)


@pytest.mark.parametrize(
    "dtype", (float, bool, cutlass.Float32, cutlass.Float64)
)
def test_query_rejects_noninteger(dtype):
    @cute.kernel
    def kernel():
        coop.this_block().rank_as(dtype)

    @cute.jit
    def launch():
        kernel().launch(grid=1, block=64)

    with pytest.raises(Exception, match="query dtype"):
        cute.compile[(GPUArch("sm_80"),)](launch)


def test_higher_mapped_query_rejected():
    @cute.kernel
    def kernel():
        coop.this_warp().group_by(8).rank("block")

    @cute.jit
    def launch():
        kernel().launch(grid=1, block=64)

    with pytest.raises(Exception, match="immediate parent"):
        cute.compile[(GPUArch("sm_80"),)](launch)


def test_nested_group_compile():
    @cute.kernel
    def kernel(memory: cute.Pointer):
        output = cute.make_tensor(memory, cute.make_layout(32))
        half = coop.this_warp().group_by(16)
        eight = half.group_by(8)
        four = eight.group_by(4)
        assert isinstance(four.rank(eight), cutlass.Uint32)
        assert isinstance(four.count_as(cutlass.Int16, eight), cutlass.Int16)
        four.sync()
        total = coop.sum(four, four.rank_as(int))
        if four.rank() == 0:
            output[cute.arch.thread_idx()[0]] = total

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=32)

    assert cute.compile[(GPUArch("sm_80"),)](launch, _pointer()) is not None


@pytest.mark.parametrize("op", ("rank", "count"))
@pytest.mark.parametrize("target", ("warp", "grandparent", "other"))
def test_nested_query_rejects_nonparent(op, target):
    @cute.kernel
    def kernel():
        half = coop.this_warp().group_by(16)
        child = half.group_by(8).group_by(4)
        if cutlass.const_expr(target == "warp"):
            getattr(child, op)("warp")
        elif cutlass.const_expr(target == "grandparent"):
            getattr(child, op)(half)
        else:
            getattr(child, op)(half.group_by(8))

    @cute.jit
    def launch():
        kernel().launch(grid=1, block=32)

    with pytest.raises(Exception, match="immediate parent"):
        cute.compile[(GPUArch("sm_80"),)](launch)


def test_nested_reduce_rejects_misaligned_ancestor():
    @cute.kernel
    def kernel():
        parent = coop.this_warp().group_by(15, exhaustive=False)
        child = parent.group_by(8, exhaustive=False).group_by(4)
        coop.sum(child, cutlass.Int32(1))

    @cute.jit
    def launch():
        kernel().launch(grid=1, block=32)

    with pytest.raises(Exception, match="aligned to their width"):
        cute.compile[(GPUArch("sm_80"),)](launch)
