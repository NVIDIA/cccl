# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Supply typed CUDA Driver buffers and value patterns for CUTLASS tests.

Tests pass CuTe pointers directly, so buffer ownership and host/device copies
are explicit here. NumPy storage holds both inputs and observed outputs.
Unsigned patterns set the high bit to expose lost signedness in conversions.
"""

from contextlib import contextmanager

import cutlass
import numpy as np
import pytest
from cutlass import cute
from cutlass.cute.runtime import make_ptr

from cuda.bindings import driver

NUMPY_DTYPES = (
    np.int8,
    np.uint8,
    np.int16,
    np.uint16,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    np.float32,
    np.float64,
)
_CUTLASS_DTYPES = dict(
    zip(
        map(np.dtype, NUMPY_DTYPES),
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
)


def parametrize_sweep(names, cases, *, pr_cases):
    """Mark the extra parameter combinations for weekly CI."""
    cases = list(cases)
    if missing := pr_cases.difference(cases):
        raise ValueError(f"Unknown pull-request test parameters: {missing}")
    return pytest.mark.parametrize(
        names,
        [
            pytest.param(
                *case, marks=() if case in pr_cases else pytest.mark.weekly
            )
            for case in cases
        ],
    )


def check_cuda(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA Driver call failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def cutlass_dtype(dtype):
    return _CUTLASS_DTYPES[np.dtype(dtype)]


@contextmanager
def device_array(values):
    """Yield a typed device pointer and copy results back on normal exit.

    Require contiguous NumPy storage, then allocate and initialize device
    memory for the context body. On normal exit, synchronize before copying
    into the same host array. Always free the allocation, including when the
    body raises; failed bodies do not copy results back.
    """

    values = np.asarray(values)
    if not values.flags.c_contiguous:
        raise ValueError("device_array requires contiguous input")
    cutlass.cuda.initialize_cuda_context()
    allocation = check_cuda(driver.cuMemAlloc(values.nbytes))
    try:
        check_cuda(
            driver.cuMemcpyHtoD(allocation, values.ctypes.data, values.nbytes)
        )
        pointer = make_ptr(
            cutlass_dtype(values.dtype),
            int(allocation),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        yield pointer
        check_cuda(driver.cuCtxSynchronize())
        check_cuda(
            driver.cuMemcpyDtoH(values.ctypes.data, allocation, values.nbytes)
        )
    finally:
        check_cuda(driver.cuMemFree(allocation))


def rebuilt(source):
    """Copy payload items into a new payload with ``ThreadData.from_fn``.

    This is how a caller passes items held in its own container. The copy
    keeps the extent, the dtype, which may be None, and the alignment. The
    original payload stays available for preservation checks.
    """

    import cuda.coop.cutlass as coop

    result = coop.ThreadData.from_fn(
        source.items_per_thread, lambda index: source[index], dtype=source.dtype
    )
    result.alignment = source.alignment
    return result


def values_for(dtype, size, *, shift=0):
    """Make a repeating value pattern with the unsigned type's high bit.

    Values repeat every 97 items. Signed and floating cases include negative
    values. Unsigned cases add the high bit after conversion, so tests cover
    values outside the signed range without overflowing the unsigned type.
    """

    dtype = np.dtype(dtype)
    values = (np.arange(size, dtype=np.int64) * 3 + shift) % 97
    if dtype.kind in {"i", "f"}:
        values -= 48
    values = values.astype(dtype)
    if dtype.kind == "u":
        values += dtype.type(1 << (dtype.itemsize * 8 - 1))
    return values
