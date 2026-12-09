# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check striped ranks, pair association, and logical-warp bounds."""

import subprocess
import sys

import cutlass
import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from tests.runtime_support import cutlass_dtype, device_array
from tests.support.paths import TESTS_ROOT

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


def test_striped_pair_sort_example():
    # cutlass-bitonic-sort-example-begin
    from cutlass import cute

    import cuda.coop.cutlass as coop

    @cute.kernel
    def sort_rows(
        scores: cute.Pointer,
        ids: cute.Pointer,
        sorted_scores: cute.Pointer,
        sorted_ids: cute.Pointer,
    ):
        lanes = coop.this_warp().group_by(16)
        keys = coop.load(lanes, scores, items_per_thread=2, algorithm="striped")
        values = coop.load(lanes, ids, items_per_thread=2, algorithm="striped")
        ordered, winners = coop.bitonic_sort_pairs(
            lanes, keys, values, descending=True
        )
        coop.store(lanes, sorted_scores, ordered, algorithm="striped")
        coop.store(lanes, sorted_ids, winners, algorithm="striped")

    @cute.jit
    def launch(
        scores: cute.Pointer,
        ids: cute.Pointer,
        sorted_scores: cute.Pointer,
        sorted_ids: cute.Pointer,
    ):
        sort_rows(scores, ids, sorted_scores, sorted_ids).launch(
            grid=1, block=32
        )

    # cutlass-bitonic-sort-example-end
    ids = np.arange(64, dtype=np.int32)
    scores = (ids * 13) % 37
    ordered = np.full_like(scores, -1)
    sorted_ids = np.full_like(ids, -1)
    with (
        device_array(scores) as src,
        device_array(ids) as payload,
        device_array(ordered) as dst,
        device_array(sorted_ids) as assoc,
    ):
        launch(src, payload, dst, assoc)
    expected = np.argsort(-scores.reshape(2, 32), axis=1)
    expected += np.arange(2)[:, None] * 32
    np.testing.assert_array_equal(sorted_ids, expected.ravel())
    np.testing.assert_array_equal(ordered, scores[sorted_ids])


def _check_sort(width, pairs, descending, counts, runtime, dtype):
    """Sort three striped items per lane, check each group's valid prefix."""
    groups = 64 // width
    tile = 3 * width
    key_type = cutlass_dtype(dtype)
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
        ids = coop.ThreadData(3, dtype=cutlass.Int32)
        for item in cutlass.range_constexpr(3):
            ids[item] = base + item * width + lane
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
    if dtype == np.float32:
        # The signed-zero pair and repeated keys exercise unstable ties.
        pattern = [np.inf, -0.0, 1.25, 0.0, -np.inf, -1.25, 0.0]
    else:
        pattern = [0, 2**64 - 1, 7, 2**63 - 1, 0, 2**63, 5]
    keys = np.array(pattern, dtype=dtype)[ids % len(pattern)]
    ordered = np.zeros_like(keys)
    saved_keys = np.zeros_like(keys)
    positions = np.full_like(ids, -1)
    saved_ids = np.full_like(ids, -1)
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
                keys[positions[prefix]].view(np.uint8),
                ordered[prefix].view(np.uint8),
            )


@pytest.mark.parametrize(
    "width,pairs,descending,counts,runtime,dtype",
    [
        (32, True, False, None, False, np.float32),
        (32, False, True, [96, 65], True, np.uint64),
        (8, True, True, [0, 1, 8, 9, 23, 24, 17, 2], True, np.float32),
        (16, False, False, 19, False, np.uint64),
        (1, True, True, 2, False, np.uint64),
    ],
)
def test_striped_sort(width, pairs, descending, counts, runtime, dtype):
    _check_sort(width, pairs, descending, counts, runtime, dtype)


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
