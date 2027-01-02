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


@pytest.mark.parametrize(
    "case, message",
    [
        ("dynamic_size", "static integer"),
        ("partial_warp", "exactly 160"),
        ("return_value", "callback must return None"),
        ("nested", "nested dispatch"),
        ("nested_partition", "nested dispatch"),
        ("escaped_view", "only inside its callback"),
        ("sibling_view", "only inside its callback"),
        ("escaped_dispatch", "original partition"),
        ("collective", "must be a ThreadGroup"),
    ],
)
def test_unsupported_partition(case, message):
    saved = []

    def callback(view):
        if case == "nested":
            view.dispatch("unit_count", callback)
        elif case == "nested_partition":
            groups = coop.this_block().group_as(1, 1, 3)
            groups.dispatch("unit_count", lambda other: None)
        elif case in ("escaped_view", "escaped_dispatch", "sibling_view"):
            if case == "sibling_view" and saved:
                saved[0].rank()
            saved.append(view)
        elif case == "collective":
            coop.sum(view, cutlass.Int32(1))
        elif case == "return_value":
            return view.rank()

    @cute.kernel
    def kernel():
        block = coop.this_block()
        if cutlass.const_expr(case == "dynamic_size"):
            block.group_as(block.rank("warp"))
        else:
            block.group_as(1, 1, 3).dispatch("group_rank", callback)
            if cutlass.const_expr(case == "escaped_view"):
                saved[-1].rank()
            elif cutlass.const_expr(case == "escaped_dispatch"):
                saved[-1].dispatch("unit_count", callback)

    @cute.jit
    def launch():
        kernel().launch(grid=1, block=threads)

    threads = 159 if case == "partial_warp" else 160
    with pytest.raises(Exception, match=message):
        cute.compile[(GPUArch("sm_80"),)](launch)
