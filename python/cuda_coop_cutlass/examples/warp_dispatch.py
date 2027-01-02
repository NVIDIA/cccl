# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compute row sums, squared norms and a transpose of 32 triples."""

import cutlass
import numpy as np
from cutlass import cute
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop
from cuda.bindings import driver


# docs: start warp-dispatch
@cute.jit
def process(view: cutlass.Constexpr, src: cute.Tensor, dst: cute.Tensor):
    i = view.rank()
    if cutlass.const_expr(view.static_group_rank == 0):
        dst[i] = src[3 * i] + src[3 * i + 1] + src[3 * i + 2]
    elif cutlass.const_expr(view.static_group_rank == 1):
        x, y, z = src[3 * i], src[3 * i + 1], src[3 * i + 2]
        dst[32 + i] = x * x + y * y + z * z
    else:
        # One warp per column. Local thread zero is block thread 64.
        columns = view.static_unit_count
        dst[64 + i] = src[columns * (i % 32) + i // 32]


@cute.kernel
def kernel(source: cute.Pointer, destination: cute.Pointer):
    src = cute.make_tensor(source, cute.make_layout(96))
    dst = cute.make_tensor(destination, cute.make_layout(160))
    groups = coop.this_block().group_as(1, 1, 3)
    groups.dispatch("group_rank", process, src, dst)


@cute.jit
def launch(source: cute.Pointer, destination: cute.Pointer):
    kernel(source, destination).launch(grid=1, block=160)
    # docs: end warp-dispatch


def _check(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA Driver call failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def run_example():
    source = np.arange(-48, 48, dtype=np.int32).reshape(32, 3)
    result = np.empty(160, dtype=np.int32)
    cutlass.cuda.initialize_cuda_context()
    src = _check(driver.cuMemAlloc(source.nbytes))
    try:
        dst = _check(driver.cuMemAlloc(result.nbytes))
        try:
            _check(driver.cuMemcpyHtoD(src, source.ctypes.data, source.nbytes))
            launch(
                make_ptr(cutlass.Int32, int(src), cutlass.AddressSpace.gmem),
                make_ptr(cutlass.Int32, int(dst), cutlass.AddressSpace.gmem),
            )
            _check(driver.cuCtxSynchronize())
            _check(driver.cuMemcpyDtoH(result.ctypes.data, dst, result.nbytes))
        finally:
            _check(driver.cuMemFree(dst))
    finally:
        _check(driver.cuMemFree(src))
    np.testing.assert_array_equal(result[:32], source.sum(axis=1))
    np.testing.assert_array_equal(result[32:64], (source**2).sum(axis=1))
    np.testing.assert_array_equal(result[64:], source.T.ravel())
    return result


if __name__ == "__main__":
    run_example()
