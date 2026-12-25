# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compare every thread's partition and specialized view with host slices."""

import importlib.util

import cutlass
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime_support import device_array
from tests.support.paths import PACKAGE_ROOT

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize(
    "counts",
    [
        (1, 1, 3),
        (1, 3, 1, 3, 1),
        (1, 2, 1),
        (3, 1, 2, 1),
        (2, 2),
        (1,),
        (1,) * 32,
    ],
)
@pytest.mark.parametrize("policy", ["group_rank", "unit_count"])
def test_dispatch(counts, policy):
    threads = 32 * sum(counts)
    fields = 15
    traced = []

    def record(view, outputs, index):
        rank, size = view.static_group_rank, view.static_unit_count
        traced.append((rank, size))
        assert type(size) is int
        assert rank is None or type(rank) is int
        assert view.warp_counts == counts
        outputs[index] = outputs[index] + 1
        outputs[index + 1] = -1 if rank is None else rank
        outputs[index + 2] = size
        queries(view, outputs, index + 3)

    def queries(view, outputs, index):
        for j, level in enumerate(("block", "warp", "thread")):
            rank = view.rank(level)
            count = view.count(level)
            assert isinstance(rank, cutlass.Uint32)
            assert isinstance(count, cutlass.Uint32)
            outputs[index + 2 * j] = rank
            outputs[index + 2 * j + 1] = count

    @cute.kernel
    def kernel(out: cute.Pointer):
        x, y, z = cute.arch.thread_idx()
        thread = x + 8 * (y + 4 * z)
        index = fields * (cute.arch.block_idx()[0] * threads + thread)
        outputs = cute.make_tensor(out, cute.make_layout(2 * threads * fields))
        groups = coop.this_block().group_as(*counts)
        queries(groups, outputs, index + 9)
        groups.dispatch(policy, record, outputs, index)

    @cute.jit
    def launch(out: cute.Pointer):
        kernel(out).launch(grid=2, block=(8, 4, sum(counts)))

    observed = np.full((2, threads, fields), -2, dtype=np.int32)
    observed[:, :, 0] = 0
    with device_array(observed) as out:
        cute.compile(launch, out)(out)
    by_rank = policy == "group_rank"
    expected_traces = (
        list(enumerate(counts))
        if by_rank
        else [(None, size) for size in dict.fromkeys(counts)]
    )
    assert traced == expected_traces
    expected = []
    for role, size in enumerate(counts):
        for thread in range(32 * size):
            values = [role, len(counts), thread // 32, size, thread, 32 * size]
            expected.append([1, role if by_rank else -1, size] + values * 2)
    np.testing.assert_array_equal(observed, [expected, expected])


def test_warp_dispatch_example():
    path = PACKAGE_ROOT / "examples/warp_dispatch.py"
    spec = importlib.util.spec_from_file_location("warp_dispatch", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    example.run_example()
