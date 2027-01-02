# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check striped ranks, pair association, and logical-warp bounds."""

import subprocess
import sys

import cutlass
import ml_dtypes
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime_support import cutlass_dtype, device_array, is_float_dtype
from tests.support.paths import TESTS_ROOT

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


def _check_sort(width, pairs, descending, counts, runtime, dtype):
    """Sort three striped items per lane, check each group's valid prefix."""
    groups = 64 // width
    tile = 3 * width
    key_type = cutlass_dtype(dtype)
    # Both half formats represent all 192 IDs exactly. Cross the formats to
    # exercise the independent key and value conversions on the same call.
    value_dtype = {
        np.float16: ml_dtypes.bfloat16,
        ml_dtypes.bfloat16: np.float16,
    }.get(dtype, np.int32)
    value_type = cutlass_dtype(value_dtype)
    static_count = None if runtime else counts
    if runtime:
        valid_counts = np.array(counts, dtype=np.int64)
    else:
        valid_counts = np.full(groups, tile if counts is None else counts)
    assert len(valid_counts) == groups

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        count_ptr: cute.Pointer,
        output: cute.Pointer,
        positions: cute.Pointer,
        saved_keys: cute.Pointer,
        saved_ids: cute.Pointer,
    ):
        thread, _, _ = cute.arch.thread_idx()
        lane = thread % width
        base = (thread // width) * tile
        group = coop.this_warp()
        if cutlass.const_expr(width < 32):
            group = group.group_by(width)
        keys = coop.load(
            group,
            source,
            items_per_thread=3,
            algorithm="striped",
            dtype=key_type,
        )
        ids = coop.ThreadData(3, dtype=value_type)
        for item in cutlass.range_constexpr(3):
            ids[item] = value_type(base + item * width + lane)
        if cutlass.const_expr(runtime):
            limits = cute.make_tensor(count_ptr, cute.make_layout(groups))
            count = limits[thread // width]
        else:
            count = static_count
        if cutlass.const_expr(pairs):
            ordered, tags = coop.bitonic_sort_pairs(
                group, keys, ids, descending=descending, valid_items=count
            )
        else:
            ordered = coop.bitonic_sort_keys(
                group, keys, descending=descending, valid_items=count
            )
        if cutlass.const_expr(not runtime and static_count is None):
            valid = tile
        else:
            valid = count
        layout = cute.make_layout(64 * 3)
        dst = cute.recast_tensor(cute.make_tensor(output, layout), key_type)
        tags_dst = cute.make_tensor(positions, layout)
        for item in cutlass.range_constexpr(3):
            rank = item * width + lane
            if rank < valid:
                dst[base + rank] = ordered[item]
                if cutlass.const_expr(pairs):
                    tags_dst[base + rank] = tags[item]
        coop.store(group, saved_keys, keys, algorithm="striped", dtype=key_type)
        coop.store(group, saved_ids, ids, algorithm="striped")

    @cute.jit
    def launch(
        source: cute.Pointer,
        count_ptr: cute.Pointer,
        output: cute.Pointer,
        positions: cute.Pointer,
        saved_keys: cute.Pointer,
        saved_ids: cute.Pointer,
    ):
        kernel(
            source, count_ptr, output, positions, saved_keys, saved_ids
        ).launch(grid=1, block=64)

    ids = np.arange(groups * tile, dtype=np.int32)
    if is_float_dtype(dtype):
        # The signed-zero pair and repeated keys exercise unstable ties.
        pattern = [np.inf, -0.0, 1.25, 0.0, -np.inf, -1.25, 0.0]
    else:
        bounds = np.iinfo(dtype)
        midpoint = (int(bounds.min) + int(bounds.max) + 1) // 2
        pattern = [bounds.min, bounds.max, 7, midpoint - 1, 0, midpoint, 5]
    keys = np.array(pattern, dtype=dtype)[ids % len(pattern)]
    ordered = np.zeros_like(keys)
    saved_keys = np.zeros_like(keys)
    positions = np.full_like(ids, -1, dtype=value_dtype)
    saved_ids = np.full_like(positions, -1)
    with (
        device_array(keys) as src,
        device_array(valid_counts) as limits,
        device_array(ordered) as dst,
        device_array(positions) as assoc,
        device_array(saved_keys) as orig_keys,
        device_array(saved_ids) as orig_ids,
    ):
        launch(src, limits, dst, assoc, orig_keys, orig_ids)
    np.testing.assert_array_equal(
        saved_keys.view(np.uint8), keys.view(np.uint8)
    )
    np.testing.assert_array_equal(saved_ids, ids)
    for row, count in enumerate(valid_counts):
        prefix = slice(row * tile, row * tile + count)
        expected = np.sort(keys[prefix])
        if descending:
            expected = expected[::-1]
        np.testing.assert_array_equal(ordered[prefix], expected)
        if pairs:
            np.testing.assert_array_equal(
                np.sort(positions[prefix]), ids[prefix]
            )
            np.testing.assert_array_equal(
                keys[positions[prefix].astype(np.int32)].view(np.uint8),
                ordered[prefix].view(np.uint8),
            )


@pytest.mark.parametrize(
    "width,pairs,descending,counts,runtime,dtype",
    [
        (32, True, False, None, False, np.float32),
        (32, True, False, None, False, np.float16),
        (16, True, True, [0, 17, 47, 48], True, ml_dtypes.bfloat16),
        (32, False, True, [96, 65], True, np.uint64),
        (8, True, True, [0, 1, 8, 9, 23, 24, 17, 2], True, np.float32),
        (16, False, False, 19, False, np.uint64),
        (1, True, True, 2, False, np.uint64),
    ],
)
def test_striped_sort(width, pairs, descending, counts, runtime, dtype):
    _check_sort(width, pairs, descending, counts, runtime, dtype)


@pytest.mark.parametrize(
    "dtype",
    [
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.float16,
        ml_dtypes.bfloat16,
        np.float64,
    ],
)
def test_keys_only_subgroup_prefixes(dtype):
    _check_sort(16, False, False, [0, 17, 47, 48], True, dtype)


@pytest.mark.parametrize("count", [-1, 97, 1 << 32])
def test_invalid_runtime_count_traps(count):
    # Each device trap invalidates the CUDA context in the child process.
    script = (
        "import sys, types\n"
        f"sys.path[:] = {sys.path!r}\n"
        "tests = types.ModuleType('tests')\n"
        f"tests.__path__ = {[str(TESTS_ROOT)]!r}\n"
        "sys.modules['tests'] = tests\n"
        "import numpy as np\n"
        "import cuda.coop.cutlass as coop\n"
        f"assert coop.__file__ == {coop.__file__!r}\n"
        "from tests.runtime.test_bitonic_sort import _check_sort\n"
        f"_check_sort(32, False, False, [{count}, {count}], True, np.float32)\n"
    )
    child = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    output = child.stdout + child.stderr
    assert child.returncode != 0, output
    assert any(
        error in output.lower()
        for error in (
            "illegal_instruction",
            "launch_failed",
            "illegal instruction",
            "launch failed",
            "cuda driver call failed: 715",
            "cuda driver call failed: 719",
        )
    ), output
