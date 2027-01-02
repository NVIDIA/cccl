# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exercise independent pairs, scratch reuse, and the linked barriers."""

import re
import subprocess

import cutlass
import numpy as np
import pytest
from cuda.pathfinder import find_nvidia_binary_utility
from cutlass import cute
from cutlass.base_dsl.compiler import DumpDir, KeepCUBIN

import cuda.coop.cutlass as coop
from tests.runtime_support import device_array

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
def test_repeated_offset_pairs(dtype):
    """Warps 1-2 and 3-4 reduce. Warps 0 and 5 leave sentinels untouched."""

    @cute.kernel
    def kernel(src: cute.Pointer, dst: cute.Pointer, ranks: cute.Pointer):
        block = coop.this_block()
        pair = block.group_by(2, exhaustive=False, first_warp=1)
        tid = block.rank_as(int)
        if pair.is_member():
            ranks[tid] = pair.rank_as(int)
            ranks[192 + tid] = pair.rank_as(int, "warp")
            ranks[384 + tid] = pair.rank_as(int, "block")
            ranks[576 + tid] = pair.count_as(int, "block")
            for i in range(16):
                value = src[i * 192 + tid]
                total = coop.sum(pair, value, barrier_ids=(3, 7))
                maximum = coop.reduce(
                    pair, value, binary_op="max", barrier_ids=(3, 7)
                )
                if pair.rank() == 0:
                    index = 4 * i + 2 * pair.rank_as(int, "block")
                    dst[index] = total
                    dst[index + 1] = maximum

    @cute.jit
    def launch(src: cute.Pointer, dst: cute.Pointer, ranks: cute.Pointer):
        kernel(src, dst, ranks).launch(grid=1, block=192)

    values = np.arange(16 * 192, dtype=dtype).reshape(16, 192) - 2000
    # Alternate which warp supplies each maximum.
    values[::2] *= -1
    results = np.full((16, 2, 2), -1, dtype=dtype)
    ranks = np.full((4, 192), -1, dtype=np.int32)
    with (
        device_array(values) as src,
        device_array(results) as dst,
        device_array(ranks) as rank_output,
    ):
        launch(src, dst, rank_output)
    pairs = values[:, 32:160].reshape(16, 2, 64)
    np.testing.assert_array_equal(results[:, :, 0], pairs.sum(axis=2))
    np.testing.assert_array_equal(results[:, :, 1], pairs.max(axis=2))
    expected = np.full_like(ranks, -1)
    local = np.arange(128)
    expected[:, 32:160] = [
        local % 64,
        local // 32 % 2,
        local // 64,
        np.full(128, 2),
    ]
    np.testing.assert_array_equal(ranks, expected)


@pytest.mark.parametrize(
    "first_warp, barrier_ids",
    [pytest.param(2, (5,), id="shifted"), pytest.param(0, (3, 5), id="full")],
)
def test_independent_progress(tmp_path, first_warp, barrier_ids):
    """The first two warps wait for the other two to finish the reduction."""

    @cute.kernel
    def kernel(signal: cute.Pointer, observed: cute.Pointer):
        block = coop.this_block()
        tid = block.rank_as(int)
        # In the full partition, the first pair belongs but skips the call.
        pair = block.group_by(
            2, exhaustive=first_warp == 0, first_warp=first_warp
        )
        if tid >= 64:
            total = coop.sum(pair, tid, barrier_ids=barrier_ids)
            if pair.rank() == 0:
                cute.arch.atomic_exch(signal, total, sem="release", scope="cta")
        else:
            # Bound the wait so a block-wide barrier regression fails the test.
            value = cutlass.Int32(0)
            remaining = cutlass.Int32(100000)
            while (value == 0) & (remaining > 0):
                value = cute.arch.atomic_add(
                    signal, cutlass.Int32(0), sem="acquire", scope="cta"
                )
                remaining -= 1
            observed[tid] = value

    @cute.jit
    def launch(signal: cute.Pointer, observed: cute.Pointer):
        kernel(signal, observed).launch(grid=1, block=128)

    signal = np.zeros(1, dtype=np.int32)
    observed = np.full(64, -1, dtype=np.int32)
    with device_array(signal) as flag, device_array(observed) as out:
        compiled = cute.compile[(KeepCUBIN, DumpDir(str(tmp_path)))](
            launch, flag, out
        )
        compiled(flag, out)
    assert signal[0] == 6112
    np.testing.assert_array_equal(observed, 6112)
    if first_warp == 0:
        # A full partition can retain both barrier cases after inlining.
        return
    tool = find_nvidia_binary_utility("cuobjdump")
    if tool is None:
        pytest.skip("cuobjdump is required for the final barrier check")
    cubins = list(tmp_path.rglob("*.cubin"))
    assert cubins
    for cubin in cubins:
        sass = subprocess.check_output(
            [tool, "--dump-sass", str(cubin)], text=True
        )
        cubin.with_suffix(".sass").write_text(sass)
        barriers = re.findall(r"\bBAR\.[^;]*;", sass)
        # SM8x can also emit a shared helper with the count in a register.
        # Require both immediate waits and reject any uncounted barrier.
        counts = re.findall(r"\bBAR\.SYNC\S*\s+0x5,\s*(0x40|R\d+)\s*;", sass)
        assert len(counts) == len(barriers)
        assert counts.count("0x40") >= 2
