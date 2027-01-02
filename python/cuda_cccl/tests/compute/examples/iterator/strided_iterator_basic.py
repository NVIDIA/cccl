# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# example-begin
"""
Example showing how to use StridedIterator to reduce every second element
of a device array without copying into a contiguous buffer.
"""

import cupy as cp
import numpy as np

import cuda.compute
from cuda.compute import OpKind, StridedIterator

# Prepare input array: [1, 2, 3, 4, 5, 6, 7, 8]
h_input = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
d_input = cp.asarray(h_input)

# Create a StridedIterator with stride 2 (selects [1, 3, 5, 7]).
stride = 2
strided_it = StridedIterator(d_input, stride)
d_output = cp.empty(1, dtype=np.int32)
h_init = np.array([0], dtype=np.int32)

# Reduce the strided elements directly on the device.
cuda.compute.reduce_into(
    d_in=strided_it,
    d_out=d_output,
    op=OpKind.PLUS,
    num_items=len(h_input) // stride,
    h_init=h_init,
)

expected = h_input[::stride].sum()
result = int(d_output.get()[0])
assert result == expected
print(f"Strided sum: {result} (expected {expected})")
