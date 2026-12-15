# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Convert integer literals to a floating-point payload dtype while tracing.

A partial Load fills its 13-item tail with the literal 0. ``exclusive_scan``
then starts from the literal 2. Quarter-step inputs show that floating-point
results keep their fractions through Load, Scan, and Store.
"""

import cutlass
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime_support import FLOAT_DTYPES, device_array

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("items_per_thread", (1, 4))
def test_integer_default_and_seed(dtype, items_per_thread):
    @cute.kernel
    def kernel(
        source: cute.Pointer,
        output: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        group = coop.this_block()
        values = coop.load(
            group,
            source,
            items_per_thread=items_per_thread,
            valid_items=64 * items_per_thread - 13,
            oob_default=0,
        )
        scanned = coop.exclusive_scan(group, values, initial_value=2)
        coop.store(group, output, scanned)

    @cute.jit
    def launch(
        source: cute.Pointer,
        output: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, output, items_per_thread).launch(grid=1, block=64)

    steps = np.arange(64 * items_per_thread)
    if np.dtype(dtype).itemsize == 2:
        # Keep every prefix a quarter multiple within 8 significant bits.
        steps %= 2
    source = steps.astype(dtype) / dtype(4)
    observed = np.zeros_like(source)
    values = source.copy()
    values[-13:] = 0
    expected = (
        np.concatenate((np.zeros(1, dtype=dtype), np.cumsum(values)[:-1])) + 2
    )
    with device_array(source) as src, device_array(observed) as out:
        launch(src, out, items_per_thread)
    np.testing.assert_array_equal(observed, expected)
