# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compare device group queries with explicit host hierarchy calculations.

Three-dimensional blocks and multiple grid blocks expose flattening and
scope mistakes. Threads outside a nonexhaustive mapped group skip its
rank queries, so their output slots keep the host sentinel. Separate cases
check requested integer types, partial physical warps, and final code for
metadata-only queries.
"""

import re
import subprocess

import cutlass
import numpy as np
import pytest
from cuda.pathfinder import find_nvidia_binary_utility
from cutlass import cute
from cutlass.base_dsl.compiler import DumpDir, KeepCUBIN

import cuda.coop.cutlass as coop
from cuda.bindings import driver
from tests.runtime_support import (
    NUMPY_DTYPES,
    check_cuda,
    cutlass_dtype,
    device_array,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]

_BLOCK = (8, 4, 3)
_GRID = (2, 2, 1)
_BLOCK_THREADS = 96
_THREADS = 4 * _BLOCK_THREADS
_FIELDS = 23


def test_queries():
    """Record per-thread hierarchy fields across a multidimensional grid.

    The mapped group uses two of each block's three warps. Only members query
    its ranks and block-level count. The remaining warp keeps sentinels in
    those fields. The host computes each rank and count independently from
    linear thread indices.
    """

    @cute.kernel
    def kernel(observed: cute.Pointer):
        x, y, z = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        thread_index = x + _BLOCK[0] * (y + _BLOCK[1] * z)
        block_index = bx + _GRID[0] * (by + _GRID[1] * bz)
        index = block_index * _BLOCK_THREADS + thread_index
        outputs = cute.make_tensor(
            observed, cute.make_layout(_FIELDS * _THREADS)
        )
        thread = coop.this_thread()
        warp = coop.this_warp()
        block = coop.this_block()
        cluster = coop.this_cluster()
        grid = coop.this_grid()
        lanes = warp.group_by(8)
        warps = block.group_by(2, exhaustive=False)
        thread.sync()
        warp.sync_aligned()
        lanes.sync()
        lanes.sync_aligned()
        block.sync()
        block.sync_aligned()
        member = warps.is_member()
        assert isinstance(member, cutlass.Uint8)
        block_rank = block.rank()
        grid_rank = grid.rank()
        grid_count = block.count("grid")
        assert isinstance(block_rank, cutlass.Uint32)
        assert isinstance(grid_rank, cutlass.Uint64)
        assert isinstance(grid_count, cutlass.Uint64)
        outputs[0 * _THREADS + index] = thread.rank("block")
        outputs[1 * _THREADS + index] = thread.count()
        outputs[2 * _THREADS + index] = warp.rank()
        outputs[3 * _THREADS + index] = warp.count("block")
        outputs[4 * _THREADS + index] = block_rank
        outputs[5 * _THREADS + index] = grid_count
        outputs[6 * _THREADS + index] = lanes.rank()
        outputs[7 * _THREADS + index] = lanes.count("warp")
        outputs[8 * _THREADS + index] = warps.count("thread")
        outputs[9 * _THREADS + index] = member
        if member:
            outputs[10 * _THREADS + index] = warps.rank("warp")
            outputs[11 * _THREADS + index] = warps.rank("block")
            outputs[12 * _THREADS + index] = warps.count("block")
        outputs[13 * _THREADS + index] = thread.is_member()
        outputs[14 * _THREADS + index] = warp.is_member()
        outputs[15 * _THREADS + index] = block.is_member()
        outputs[16 * _THREADS + index] = lanes.is_member()
        outputs[17 * _THREADS + index] = grid_rank
        outputs[18 * _THREADS + index] = grid.count()
        outputs[19 * _THREADS + index] = cluster.count("block")
        outputs[20 * _THREADS + index] = cluster.rank("thread")
        outputs[21 * _THREADS + index] = block.rank("gpu_thread")
        outputs[22 * _THREADS + index] = grid.count("cluster")

    @cute.jit
    def launch(observed: cute.Pointer):
        kernel(observed).launch(grid=_GRID, block=_BLOCK)

    observed = np.full(_FIELDS * _THREADS, -1, dtype=np.int64)
    with device_array(observed) as out:
        launch(out)
    local = np.tile(np.arange(_BLOCK_THREADS), 4)
    lane = local % 32
    member = local < 64

    def full(value):
        return np.full(_THREADS, value, dtype=np.int64)

    expected = np.stack(
        (
            local,
            full(1),
            lane,
            full(3),
            local,
            full(4),
            lane % 8,
            full(4),
            full(64),
            member,
            np.where(member, local // 32, -1),
            np.where(member, 0, -1),
            np.where(member, 1, -1),
            full(1),
            full(1),
            full(1),
            full(1),
            np.arange(_THREADS),
            full(_THREADS),
            full(1),
            local,
            local,
            full(4),
        )
    )
    np.testing.assert_array_equal(observed.reshape(_FIELDS, _THREADS), expected)


def test_nested_lane_groups():
    """Check each split in group_stacking.cu and a flat split side by side."""

    @cute.kernel
    def kernel(observed: cute.Pointer):
        output = cute.make_tensor(observed, cute.make_layout(16 * 64))
        # cutlass-nested-groups-begin
        thread = cute.arch.thread_idx()[0]
        warp = coop.this_warp()
        half = warp.group_by(16)
        eight = half.group_by(8)
        four = eight.group_by(4)

        slot = four.rank()
        position = four.rank(eight)
        groups = four.count(eight)
        total = coop.sum(four, thread)
        if slot == 0:
            output[thread] = total
        # cutlass-nested-groups-end

        half.sync()
        eight.sync_aligned()
        four.sync()
        assert isinstance(position, cutlass.Uint32)
        assert isinstance(groups, cutlass.Uint32)
        output[1 * 64 + thread] = half.rank()
        output[2 * 64 + thread] = half.count()
        output[3 * 64 + thread] = half.rank(warp)
        output[4 * 64 + thread] = half.count("warp")
        output[5 * 64 + thread] = eight.rank()
        output[6 * 64 + thread] = eight.count()
        output[7 * 64 + thread] = eight.rank_as(cutlass.Int16, half)
        output[8 * 64 + thread] = eight.count_as(int, half)
        output[9 * 64 + thread] = slot
        output[10 * 64 + thread] = four.count()
        output[11 * 64 + thread] = position
        output[12 * 64 + thread] = groups
        output[13 * 64 + thread] = four.is_member()
        flat = warp.group_by(4)
        output[14 * 64 + thread] = flat.rank("warp")
        output[15 * 64 + thread] = flat.count("warp")

    @cute.jit
    def launch(observed: cute.Pointer):
        kernel(observed).launch(grid=1, block=64)

    observed = np.full(16 * 64, -1, dtype=np.int32)
    with device_array(observed) as out:
        launch(out)
    thread = np.arange(64)
    lane = thread % 32
    expected = np.full((16, 64), -1, dtype=np.int32)
    expected[0, ::4] = thread.reshape(-1, 4).sum(axis=1)
    for offset, width in ((1, 16), (5, 8), (9, 4)):
        expected[offset] = lane % width
        expected[offset + 1] = width
        expected[offset + 2] = (lane % (2 * width)) // width
        expected[offset + 3] = 2
    expected[13] = 1
    expected[14] = lane // 4
    expected[15] = 8
    np.testing.assert_array_equal(observed.reshape(16, 64), expected)


def test_nested_scratch():
    """Give each four-lane group a separate tile and scratch slice."""

    @cute.kernel
    def kernel(source: cute.Pointer, destination: cute.Pointer):
        thread = coop.this_block().rank()
        four = coop.this_warp().group_by(16).group_by(8).group_by(4)
        items = coop.load(
            four, source, items_per_thread=2, algorithm="transpose"
        )
        striped = coop.exchange(four, items, mode="blocked_to_striped")
        output = cute.make_tensor(destination, cute.make_layout(128))
        output[2 * thread] = striped[0]
        output[2 * thread + 1] = striped[1]

    @cute.jit
    def launch(source: cute.Pointer, destination: cute.Pointer):
        kernel(source, destination).launch(grid=1, block=(8, 4, 2))

    values = np.arange(128, dtype=np.int32)
    observed = np.full_like(values, -1)
    with device_array(values) as src, device_array(observed) as dst:
        launch(src, dst)
    expected = values.reshape(-1, 2, 4).transpose(0, 2, 1)
    np.testing.assert_array_equal(observed, expected.ravel())


def test_nested_exclusion():
    """Leave gaps between parents and keep them through an exact split."""

    @cute.kernel
    def kernel(observed: cute.Pointer):
        thread = cute.arch.thread_idx()[0]
        output = cute.make_tensor(observed, cute.make_layout(9 * 64))
        parent = coop.this_warp().group_by(14, exhaustive=False)
        six = parent.group_by(6, exhaustive=False)
        pair = six.group_by(2)
        output[thread] = parent.is_member()
        output[1 * 64 + thread] = six.is_member()
        output[2 * 64 + thread] = pair.is_member()
        if pair.is_member():
            six.sync()
            output[3 * 64 + thread] = six.rank()
            output[4 * 64 + thread] = six.rank(parent)
            output[5 * 64 + thread] = pair.rank()
            output[6 * 64 + thread] = pair.rank(six)
            output[7 * 64 + thread] = pair.count(six)
            total = coop.sum(pair, thread)
            if pair.rank() == 0:
                output[8 * 64 + thread] = total

    @cute.jit
    def launch(observed: cute.Pointer):
        kernel(observed).launch(grid=1, block=64)

    observed = np.full(9 * 64, -1, dtype=np.int32)
    with device_array(observed) as out:
        launch(out)
    thread = np.arange(64)
    lane = thread % 32
    local = lane % 14
    member = (lane < 28) & (local < 12)
    expected = np.stack(
        (
            lane < 28,
            member,
            member,
            np.where(member, local % 6, -1),
            np.where(member, local // 6, -1),
            np.where(member, local % 2, -1),
            np.where(member, (local % 6) // 2, -1),
            np.where(member, 3, -1),
            np.where(member & (local % 2 == 0), 2 * thread + 1, -1),
        )
    )
    np.testing.assert_array_equal(observed.reshape(9, 64), expected)


@pytest.mark.parametrize("dtype", NUMPY_DTYPES[:8])
def test_query_dtype(dtype):
    value_type = cutlass_dtype(dtype)

    @cute.kernel
    def kernel(observed: cute.Pointer):
        thread = cute.arch.thread_idx()[0]
        outputs = cute.recast_tensor(
            cute.make_tensor(observed, cute.make_layout(64)), value_type
        )
        group = coop.this_block()
        rank = group.rank_as(value_type)
        count = group.count_as(value_type)
        assert isinstance(rank, value_type)
        assert isinstance(count, value_type)
        outputs[thread] = rank
        outputs[32 + thread] = count

    @cute.jit
    def launch(observed: cute.Pointer):
        kernel(observed).launch(grid=1, block=32)

    observed = np.zeros(64, dtype=dtype)
    with device_array(observed) as out:
        launch(out)
    np.testing.assert_array_equal(
        observed, np.concatenate((np.arange(32), np.full(32, 32))).astype(dtype)
    )


def test_partial_warp():
    """Count a partial final warp when querying the enclosing block.

    A 48-thread block contains two physical warp slots. This block-level query
    is valid even though a collective requiring complete physical warps would
    reject the same launch shape.
    """

    @cute.kernel
    def kernel(observed: cute.Pointer):
        thread = cute.arch.thread_idx()[0]
        outputs = cute.make_tensor(observed, cute.make_layout(96))
        group = coop.this_block()
        outputs[thread] = group.rank("warp")
        outputs[48 + thread] = group.count("warp")

    @cute.jit
    def launch(observed: cute.Pointer):
        kernel(observed).launch(grid=1, block=48)

    observed = np.zeros(96, dtype=np.int32)
    with device_array(observed) as out:
        launch(out)
    np.testing.assert_array_equal(
        observed, np.concatenate((np.arange(48) // 32, np.full(48, 2)))
    )


def test_nonpower_mapping():
    """Query and synchronize complete groups of three lanes within each warp.

    Thirty lanes belong to ten groups; the last two lanes are nonmembers.
    Only members synchronize or query ranks, so the unused lanes retain the
    rank sentinels while still reporting membership and group size.
    """

    @cute.kernel
    def kernel(observed: cute.Pointer):
        thread = cute.arch.thread_idx()[0]
        outputs = cute.make_tensor(observed, cute.make_layout(4 * 64))
        group = coop.this_warp().group_by(3, exhaustive=False)
        member = group.is_member()
        outputs[thread] = member
        outputs[64 + thread] = group.count()
        if member:
            group.sync()
            outputs[128 + thread] = group.rank()
            outputs[192 + thread] = group.rank("warp")

    @cute.jit
    def launch(observed: cute.Pointer):
        kernel(observed).launch(grid=1, block=64)

    observed = np.full(4 * 64, -1, dtype=np.int32)
    with device_array(observed) as out:
        launch(out)
    lane = np.arange(64) % 32
    member = lane < 30
    expected = np.stack(
        (
            member,
            np.full(64, 3),
            np.where(member, lane % 3, -1),
            np.where(member, lane // 3, -1),
        )
    )
    np.testing.assert_array_equal(observed.reshape(4, 64), expected)


def test_cluster_queries_and_sync():
    """Synchronize real clusters and compare their hierarchy coordinates.

    Two two-block clusters distinguish thread ranks within a cluster, blocks
    within a cluster, and clusters within the grid. Both barrier forms run
    before every participating thread records its coordinates.
    """

    cutlass.cuda.initialize_cuda_context()
    device = check_cuda(driver.cuCtxGetDevice())
    supported = check_cuda(
        driver.cuDeviceGetAttribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH, device
        )
    )
    if not supported:
        pytest.skip("device does not support thread-block cluster launch")
    threads = 128
    fields = 6

    @cute.kernel
    def kernel(observed: cute.Pointer):
        x, y, _ = cute.arch.thread_idx()
        index = cute.arch.block_idx()[0] * 32 + x + 8 * y
        outputs = cute.make_tensor(observed, cute.make_layout(fields * threads))
        cluster = coop.this_cluster()
        cluster.sync()
        cluster.sync_aligned()
        outputs[index] = cluster.rank()
        outputs[threads + index] = cluster.count()
        outputs[2 * threads + index] = coop.this_block().rank("cluster")
        outputs[3 * threads + index] = cluster.rank("grid")
        outputs[4 * threads + index] = coop.this_grid().count("cluster")
        outputs[5 * threads + index] = coop.this_grid().count("block")

    @cute.jit
    def launch(observed: cute.Pointer):
        kernel(observed).launch(
            grid=(4, 1, 1), block=(8, 4, 1), cluster=(2, 1, 1)
        )

    observed = np.zeros(fields * threads, dtype=np.int64)
    with device_array(observed) as out:
        launch(out)
    indices = np.arange(threads)
    expected = np.stack(
        (
            indices % 64,
            np.full(threads, 64),
            (indices // 32) % 2,
            indices // 64,
            np.full(threads, 2),
            np.full(threads, 4),
        )
    )
    np.testing.assert_array_equal(observed.reshape(fields, threads), expected)


def test_mapped_query_cubin(tmp_path):
    """Query a mapped group without requiring its other members to execute.

    Only the first warp queries a two-warp group. The values must be correct
    without collective participation. Final SASS and resource checks reject
    calls, barriers, warp synchronization, and shared allocation.
    """

    cuobjdump = find_nvidia_binary_utility("cuobjdump")
    if cuobjdump is None:
        pytest.skip(
            "cuobjdump is required to inspect final linked instructions"
        )

    @cute.kernel
    def kernel(observed: cute.Pointer):
        thread = cute.arch.thread_idx()[0]
        outputs = cute.make_tensor(observed, cute.make_layout(96))
        if thread < 32:
            group = coop.this_block().group_by(2, exhaustive=False)
            outputs[thread] = group.rank() + group.count()

    @cute.jit
    def launch(observed: cute.Pointer):
        kernel(observed).launch(grid=1, block=96)

    observed = np.full(96, -1, dtype=np.int32)
    with device_array(observed) as out:
        compiled = cute.compile[(KeepCUBIN, DumpDir(str(tmp_path)))](
            launch, out
        )
        compiled(out)
    expected = np.full_like(observed, -1)
    expected[:32] = np.arange(32) + 64
    np.testing.assert_array_equal(observed, expected)
    cubins = list(tmp_path.rglob("*.cubin"))
    assert cubins
    for cubin in cubins:
        sass = subprocess.check_output(
            [cuobjdump, "--dump-sass", str(cubin)], text=True
        )
        resources = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", str(cubin)], text=True
        )
        cubin.with_suffix(".sass").write_text(sass)
        cubin.with_suffix(".resources").write_text(resources)
        assert re.search(r"\b(?:BAR|CALL)(?:\.[A-Z0-9_]+)*\b", sass) is None
        assert "cuda_coop_cutlass_" not in sass
        assert "WARPSYNC" not in sass
        assert "SHARED:0" in resources
