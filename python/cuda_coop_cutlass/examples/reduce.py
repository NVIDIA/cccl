# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Reduce a block, groups of lanes and independent pairs of warps."""

import cutlass
import numpy as np
from cutlass import cute
from cutlass.cute.runtime import make_ptr

from cuda.bindings import driver

_BLOCK = (8, 4, 2)
_THREADS = 64


def _check(result):
    """Raise on Driver errors and unwrap a single returned handle or value."""

    if int(result[0]):
        raise RuntimeError(f"CUDA Driver call failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def run_example(items_per_thread=2):
    """Check a block sum, lane-group maxima and a sum over 23 threads.

    The output has one block sum, one maximum for each group of eight lanes,
    and one sum over the first 23 threads. The thread with rank 0 in its
    group stores each result. The last sum adds each thread's first item,
    and ``valid_items`` counts threads.
    """

    tile_size = _THREADS * items_per_thread
    import cuda.coop.cutlass as coop

    # docs: start cutlass-reduce
    @cute.kernel
    def reduce_tiles(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        tile_size = _THREADS * items_per_thread
        block = coop.this_block()
        thread = block.rank()
        lanes = coop.this_warp().group_by(8)
        inputs = cute.make_tensor(source, cute.make_layout(tile_size))
        outputs = cute.make_tensor(
            destination, cute.make_layout(_THREADS // 8 + 2)
        )
        payload = coop.ThreadData(items_per_thread)
        for item in cutlass.range_constexpr(items_per_thread):
            payload[item] = inputs[thread * items_per_thread + item]
        total = coop.sum(block, payload)
        maximum = coop.reduce(lanes, payload[0], binary_op="max")
        prefix = coop.sum(block, payload[0], valid_items=23)
        if thread == 0:
            outputs[0] = total
            outputs[_THREADS // 8 + 1] = prefix
        if lanes.rank() == 0:
            outputs[1 + thread // 8] = maximum

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        reduce_tiles(source, destination, items_per_thread).launch(
            grid=1, block=_BLOCK
        )

    # docs: end cutlass-reduce

    source = np.arange(tile_size, dtype=np.int32)
    destination = np.full(_THREADS // 8 + 2, -101, dtype=np.int32)
    cutlass.cuda.initialize_cuda_context()
    src = _check(driver.cuMemAlloc(source.nbytes))
    try:
        dst = _check(driver.cuMemAlloc(destination.nbytes))
        try:
            _check(driver.cuMemcpyHtoD(src, source.ctypes.data, source.nbytes))
            _check(
                driver.cuMemcpyHtoD(
                    dst, destination.ctypes.data, destination.nbytes
                )
            )
            src_pointer = make_ptr(
                cutlass.Int32,
                int(src),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            dst_pointer = make_ptr(
                cutlass.Int32,
                int(dst),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            launch(src_pointer, dst_pointer, items_per_thread)
            _check(driver.cuCtxSynchronize())
            _check(
                driver.cuMemcpyDtoH(
                    destination.ctypes.data, dst, destination.nbytes
                )
            )
        finally:
            _check(driver.cuMemFree(dst))
    finally:
        _check(driver.cuMemFree(src))
    expected = np.concatenate(
        (
            np.array([source.sum(dtype=np.int32)], dtype=np.int32),
            source[::items_per_thread].reshape(-1, 8).max(axis=1),
            np.array(
                [
                    source[0 : 23 * items_per_thread : items_per_thread].sum(
                        dtype=np.int32
                    )
                ],
                dtype=np.int32,
            ),
        )
    )
    np.testing.assert_array_equal(destination, expected)
    return destination


def run_pair_example():
    """Sum thread ranks over warps 0 and 1, and over warps 2 and 3."""

    import cuda.coop.cutlass as coop

    # docs: start cutlass-warp-pair-sums
    @cute.kernel
    def pair_sums(out: cute.Pointer):
        block = coop.this_block()
        pair = block.group_by(2)
        total = coop.sum(pair, block.rank_as(int), barrier_ids=(1, 2))
        if pair.rank() == 0:
            out[pair.rank("block")] = total

    @cute.jit
    def launch(out: cute.Pointer):
        pair_sums(out).launch(grid=1, block=128)

    # docs: end cutlass-warp-pair-sums

    totals = np.full(2, -1, dtype=np.int32)
    cutlass.cuda.initialize_cuda_context()
    dst = _check(driver.cuMemAlloc(totals.nbytes))
    try:
        launch(make_ptr(cutlass.Int32, int(dst), cutlass.AddressSpace.gmem))
        _check(driver.cuCtxSynchronize())
        _check(driver.cuMemcpyDtoH(totals.ctypes.data, dst, totals.nbytes))
    finally:
        _check(driver.cuMemFree(dst))
    np.testing.assert_array_equal(totals, [2016, 6112])
    return totals


if __name__ == "__main__":
    run_example()
    run_pair_example()
