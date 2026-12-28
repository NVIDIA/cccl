# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check Exchange layouts, scatter destinations, and scratch reuse on the GPU.

Plain CuTe accesses fill inputs and observe outputs, so layout checks do
not depend on Load or Store. Scatter cases compare only defined outputs
and verify that values, ranks, and flags remain unchanged. Loop cases
check scratch reuse. Final-cubin cases check that the linked kernel
inlines provider calls and that logical warps use no block barrier.
"""

import re
import subprocess
from itertools import product

import cutlass
import ml_dtypes
import numpy as np
import pytest
from cuda.pathfinder import find_nvidia_binary_utility
from cutlass import cute
from cutlass.base_dsl.compiler import DumpDir, KeepCUBIN

import cuda.coop.cutlass as coop
from tests.runtime_support import (
    NUMPY_DTYPES,
    cutlass_dtype,
    device_array,
    parametrize_sweep,
    values_for,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]

_BLOCK = (8, 4, 2)
_THREADS = 64
_ITEMS = 3
_TILE = _THREADS * _ITEMS
_LAYOUTS = ("striped_to_blocked", "blocked_to_striped")
_SCATTERS = (
    "scatter_to_blocked",
    "scatter_to_striped",
    "scatter_to_striped_guarded",
    "scatter_to_striped_flagged",
)


def _layout(source, width, mode, items_per_thread=3):
    """Map each destination item back to its source lane and payload position.

    The host loops apply the selected blocked/striped conversion independently
    inside each group. This models the caller's payload layout without using
    the device provider or reversing its output with another Exchange call.
    """

    result = np.empty_like(source)
    for first in range(0, source.size, width * items_per_thread):
        for lane in range(width):
            for item in range(items_per_thread):
                logical = (
                    lane * items_per_thread + item
                    if mode == "striped_to_blocked"
                    else item * width + lane
                )
                source_lane, source_item = (
                    (logical % width, logical // width)
                    if mode == "striped_to_blocked"
                    else divmod(logical, items_per_thread)
                )
                result[first + lane * items_per_thread + item] = source[
                    first + source_lane * items_per_thread + source_item
                ]
    return result


def _run_layout(
    dtype,
    mode,
    scope,
    *,
    width=8,
    block=_BLOCK,
    time_slicing=False,
    items_per_thread=3,
):
    """Observe a layout conversion and check the original payload separately.

    The launch varies group width, scalar type, and block shape. The host
    compares full-block tiles for ordinary block scope, 32-lane tiles for
    physical warps or warp-striped block modes, and ``width``-lane tiles for
    logical warps. Results must keep the requested minimum alignment.
    """

    value_type = cutlass_dtype(dtype)
    threads = int(np.prod(block))
    size = threads * items_per_thread

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        observed: cute.Pointer,
        preserved: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        x, y, z = cute.arch.thread_idx()
        thread = x + block[0] * (y + block[1] * z)
        inputs = cute.recast_tensor(
            cute.make_tensor(source, cute.make_layout(size)), value_type
        )
        outputs = cute.recast_tensor(
            cute.make_tensor(observed, cute.make_layout(size)), value_type
        )
        checks = cute.recast_tensor(
            cute.make_tensor(preserved, cute.make_layout(size)), value_type
        )
        if cutlass.const_expr(scope == "block"):
            group = coop.this_block()
        elif cutlass.const_expr(scope == "warp"):
            group = coop.this_warp()
        else:
            group = coop.this_warp().group_by(width)
        payload = coop.ThreadData(
            items_per_thread, dtype=value_type, alignment=64
        )
        for item in cutlass.range_constexpr(items_per_thread):
            payload[item] = inputs[thread * items_per_thread + item]
        if cutlass.const_expr(time_slicing):
            result = coop.exchange(
                group, payload, mode=mode, warp_time_slicing=True
            )
        else:
            result = coop.exchange(group, payload, mode=mode)
        assert result.alignment >= 64
        for item in cutlass.range_constexpr(items_per_thread):
            outputs[thread * items_per_thread + item] = result[item]
            checks[thread * items_per_thread + item] = payload[item]

    @cute.jit
    def launch(
        source: cute.Pointer,
        observed: cute.Pointer,
        preserved: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, observed, preserved, items_per_thread).launch(
            grid=1, block=block
        )

    source = values_for(dtype, size, shift=17)
    observed = np.zeros_like(source)
    preserved = np.zeros_like(source)
    group_width = (
        threads if scope == "block" else 32 if scope == "warp" else width
    )
    if "warp_striped" in mode:
        group_width = 32
        oracle_mode = mode.replace("warp_striped", "striped")
    else:
        oracle_mode = mode
    expected = _layout(source, group_width, oracle_mode, items_per_thread)
    with (
        device_array(source) as src,
        device_array(observed) as out,
        device_array(preserved) as check,
    ):
        launch(src, out, check, items_per_thread)
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(preserved, source)


@parametrize_sweep(
    "items_per_thread, scope, mode, dtype",
    product((1, 4), ("block", "warp", "logical"), _LAYOUTS, NUMPY_DTYPES),
    pr_cases={
        (1, "block", "striped_to_blocked", np.int8),
        (4, "warp", "blocked_to_striped", np.uint8),
        (1, "logical", "blocked_to_striped", np.int16),
        (4, "logical", "striped_to_blocked", np.uint16),
        (1, "warp", "striped_to_blocked", np.int32),
        (4, "block", "blocked_to_striped", np.uint32),
        (1, "block", "striped_to_blocked", np.int64),
        (4, "warp", "blocked_to_striped", np.uint64),
        (1, "logical", "striped_to_blocked", np.float32),
        (4, "warp", "blocked_to_striped", np.float16),
        (1, "block", "striped_to_blocked", ml_dtypes.bfloat16),
        (4, "block", "blocked_to_striped", np.float64),
    },
)
def test_layout_types(dtype, mode, scope, items_per_thread):
    _run_layout(dtype, mode, scope, items_per_thread=items_per_thread)


@pytest.mark.parametrize("width", (1, 2, 4, 8, 16, 32))
@pytest.mark.parametrize("mode", _LAYOUTS)
def test_logical_width(width, mode):
    _run_layout(np.int32, mode, "logical", width=width)


@pytest.mark.parametrize(
    "mode", (*_LAYOUTS, "blocked_to_warp_striped", "warp_striped_to_blocked")
)
@pytest.mark.parametrize(
    "time_slicing", (False, True), ids=("ordinary", "time-sliced")
)
def test_block_modes(mode, time_slicing):
    _run_layout(np.int32, mode, "block", time_slicing=time_slicing)


@pytest.mark.parametrize("mode", _LAYOUTS)
def test_partial_block(mode):
    _run_layout(np.int64, mode, "block", block=(8, 3, 2))


def _run_scatter(
    mode,
    *,
    dtype=np.int32,
    rank_dtype=np.int32,
    flag_dtype=np.int8,
    time_slicing=False,
    block=(8, 4, 1),
):
    """Compare scatter destinations that receive a write.

    The modular rank map is a permutation for the tested tile sizes. Guarded
    cases replace some ranks with a negative value; flagged cases clear some
    flags. Other nonzero flags include negative signed values. The oracle
    checks only destinations that receive a write, plus preservation of all
    three input payloads.
    """

    threads = int(np.prod(block))
    size = threads * _ITEMS
    value_type = cutlass_dtype(dtype)
    rank_type = cutlass_dtype(rank_dtype)
    flag_type = cutlass_dtype(flag_dtype)

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        ranks_source: cute.Pointer,
        flags_source: cute.Pointer,
        observed: cute.Pointer,
        preserved: cute.Pointer,
        ranks_out: cute.Pointer,
        flags_out: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        x, y, z = cute.arch.thread_idx()
        thread = x + block[0] * (y + block[1] * z)
        inputs = cute.recast_tensor(
            cute.make_tensor(source, cute.make_layout(size)), value_type
        )
        rank_inputs = cute.recast_tensor(
            cute.make_tensor(ranks_source, cute.make_layout(size)), rank_type
        )
        flag_inputs = cute.recast_tensor(
            cute.make_tensor(flags_source, cute.make_layout(size)), flag_type
        )
        outputs = cute.recast_tensor(
            cute.make_tensor(observed, cute.make_layout(size)), value_type
        )
        checks = cute.recast_tensor(
            cute.make_tensor(preserved, cute.make_layout(size)), value_type
        )
        rank_checks = cute.recast_tensor(
            cute.make_tensor(ranks_out, cute.make_layout(size)), rank_type
        )
        flag_checks = cute.recast_tensor(
            cute.make_tensor(flags_out, cute.make_layout(size)), flag_type
        )
        payload = coop.ThreadData(items_per_thread, dtype=value_type)
        ranks = coop.ThreadData(items_per_thread, dtype=rank_type)
        flags = coop.ThreadData(items_per_thread, dtype=flag_type)
        for item in cutlass.range_constexpr(items_per_thread):
            index = thread * items_per_thread + item
            payload[item] = inputs[index]
            ranks[item] = rank_inputs[index]
            flags[item] = flag_inputs[index]
        if cutlass.const_expr(mode == "scatter_to_striped_flagged"):
            result = coop.exchange(
                coop.this_block(),
                payload,
                mode=mode,
                ranks=ranks,
                valid_flags=flags,
            )
        else:
            result = coop.exchange(
                coop.this_block(),
                payload,
                mode=mode,
                ranks=ranks,
                warp_time_slicing=time_slicing,
            )
        for item in cutlass.range_constexpr(items_per_thread):
            index = thread * items_per_thread + item
            outputs[index] = result[item]
            checks[index] = payload[item]
            rank_checks[index] = ranks[item]
            flag_checks[index] = flags[item]

    @cute.jit
    def launch(
        source: cute.Pointer,
        ranks_source: cute.Pointer,
        flags_source: cute.Pointer,
        observed: cute.Pointer,
        preserved: cute.Pointer,
        ranks_out: cute.Pointer,
        flags_out: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(
            source,
            ranks_source,
            flags_source,
            observed,
            preserved,
            ranks_out,
            flags_out,
            items_per_thread,
        ).launch(grid=1, block=block)

    source = values_for(dtype, size, shift=23)
    ranks = ((np.arange(size) * 17 + 11) % size).astype(rank_dtype)
    flags = np.full(size, 3, dtype=flag_dtype)
    if np.dtype(flag_dtype).kind == "i":
        flags[1::3] = -2
    if mode.endswith("guarded"):
        ranks[::7] = -1
    if mode.endswith("flagged"):
        flags[::7] = 0
    observed = np.zeros_like(source)
    preserved = np.zeros_like(source)
    ranks_out = np.zeros_like(ranks)
    flags_out = np.zeros_like(flags)
    expected = np.empty_like(source)
    defined = np.zeros(size, dtype=bool)
    for index, rank in enumerate(ranks):
        if int(rank) < 0 or (mode.endswith("flagged") and flags[index] == 0):
            continue
        destination = (
            int(rank)
            if mode == "scatter_to_blocked"
            else (int(rank) % threads) * _ITEMS + int(rank) // threads
        )
        expected[destination] = source[index]
        defined[destination] = True
    with (
        device_array(source) as src,
        device_array(ranks) as rank,
        device_array(flags) as flag,
        device_array(observed) as out,
        device_array(preserved) as check,
        device_array(ranks_out) as rank_check,
        device_array(flags_out) as flag_check,
    ):
        launch(src, rank, flag, out, check, rank_check, flag_check, _ITEMS)
    np.testing.assert_array_equal(observed[defined], expected[defined])
    np.testing.assert_array_equal(preserved, source)
    np.testing.assert_array_equal(ranks_out, ranks)
    np.testing.assert_array_equal(flags_out, flags)


@parametrize_sweep(
    "mode, dtype",
    product(_SCATTERS, NUMPY_DTYPES),
    pr_cases={
        ("scatter_to_blocked", np.int8),
        ("scatter_to_striped", np.uint8),
        ("scatter_to_striped_guarded", np.int16),
        ("scatter_to_striped_flagged", np.uint16),
        ("scatter_to_blocked", np.int32),
        ("scatter_to_striped", np.uint32),
        ("scatter_to_striped_guarded", np.int64),
        ("scatter_to_striped_flagged", np.uint64),
        ("scatter_to_blocked", np.float32),
        ("scatter_to_blocked", np.float16),
        ("scatter_to_striped", ml_dtypes.bfloat16),
        ("scatter_to_striped", np.float64),
    },
)
def test_scatter_types(dtype, mode):
    _run_scatter(mode, dtype=dtype)


@pytest.mark.parametrize("rank_dtype", (np.int8, np.int16, np.int32, np.int64))
@pytest.mark.parametrize("mode", _SCATTERS)
def test_rank_types(rank_dtype, mode):
    _run_scatter(mode, rank_dtype=rank_dtype)


@pytest.mark.parametrize("flag_dtype", NUMPY_DTYPES[:8])
def test_flag_types(flag_dtype):
    _run_scatter("scatter_to_striped_flagged", flag_dtype=flag_dtype)


@pytest.mark.parametrize("mode", ("scatter_to_blocked", "scatter_to_striped"))
def test_scatter_slicing(mode):
    _run_scatter(mode, time_slicing=True, block=_BLOCK)


@pytest.mark.parametrize("mode", _SCATTERS)
def test_scatter_partial_block(mode):
    _run_scatter(mode, block=(8, 3, 2))


@pytest.mark.parametrize("width", (1, 8, 32, 64))
@pytest.mark.parametrize(
    "divergent", (False, True), ids=("all-groups", "selected-group")
)
def test_reuse_loop(width, divergent):
    """Repeat Exchange while complete sibling groups may skip the calls.

    Five runtime iterations convert the previous payload and add a changing
    increment. The host repeats the same steps. Full-block and all-groups
    cases keep every member active. Selected-group warp cases run only the
    second physical warp for width 32, or the third subgroup of each physical
    warp for narrower widths. Other groups keep their sentinels. They must not
    join the warp barrier that protects scratch before the next iteration.
    """

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        observed: cute.Pointer,
        iterations: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        x, y, z = cute.arch.thread_idx()
        thread = x + _BLOCK[0] * (y + _BLOCK[1] * z)
        inputs = cute.make_tensor(source, cute.make_layout(_TILE))
        outputs = cute.make_tensor(observed, cute.make_layout(_TILE))
        if cutlass.const_expr(width == 64):
            group = coop.this_block()
            selected = True
        else:
            group = coop.this_warp().group_by(width)
            if cutlass.const_expr(width == 32):
                selected = thread // 32 == 1
            else:
                selected = (thread % 32) // width == 2
        if selected or not divergent:
            payload = coop.ThreadData(items_per_thread, dtype=cutlass.Int32)
            for item in cutlass.range_constexpr(items_per_thread):
                payload[item] = inputs[thread * items_per_thread + item]
            for iteration in range(iterations):
                payload = coop.exchange(
                    group, payload, mode="blocked_to_striped"
                )
                for item in cutlass.range_constexpr(items_per_thread):
                    payload[item] = payload[item] + iteration
            for item in cutlass.range_constexpr(items_per_thread):
                outputs[thread * items_per_thread + item] = payload[item]

    @cute.jit
    def launch(
        source: cute.Pointer,
        observed: cute.Pointer,
        iterations: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, observed, iterations, items_per_thread).launch(
            grid=1, block=_BLOCK
        )

    iterations = 5
    source = values_for(np.int32, _TILE, shift=37)
    observed = np.full_like(source, -101)
    transformed = source.copy()
    for iteration in range(iterations):
        transformed = (
            _layout(transformed, width, "blocked_to_striped") + iteration
        )
    expected = observed.copy()
    for first in range(0, _THREADS, width):
        selected = (
            True
            if width == 64
            else first // 32 == 1
            if width == 32
            else (first % 32) // width == 2
        )
        if selected or not divergent:
            expected[first * _ITEMS : (first + width) * _ITEMS] = transformed[
                first * _ITEMS : (first + width) * _ITEMS
            ]
    with device_array(source) as src, device_array(observed) as out:
        launch(src, out, iterations, _ITEMS)
    np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize("warp", (False, True), ids=("block", "logical-warp"))
def test_final_cubin(tmp_path, warp):
    """Check provider inlining and the logical-warp barrier boundary.

    First compare the output with the independent layout oracle. Then reject
    provider symbols. Compiler warp-synchronization helper calls may remain.
    Logical-warp kernels must omit block barriers. Resource reports are saved
    but have no assertions here.
    """

    cuobjdump = find_nvidia_binary_utility("cuobjdump")
    if cuobjdump is None:
        pytest.skip(
            "cuobjdump is required to inspect final linked instructions"
        )

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        observed: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        thread = cute.arch.thread_idx()[0]
        inputs = cute.make_tensor(source, cute.make_layout(_TILE))
        outputs = cute.make_tensor(observed, cute.make_layout(_TILE))
        if cutlass.const_expr(warp):
            group = coop.this_warp().group_by(8)
        else:
            group = coop.this_block()
        payload = coop.ThreadData(items_per_thread, dtype=cutlass.Int32)
        for item in cutlass.range_constexpr(items_per_thread):
            payload[item] = inputs[thread * items_per_thread + item]
        result = coop.exchange(group, payload, mode="blocked_to_striped")
        for item in cutlass.range_constexpr(items_per_thread):
            outputs[thread * items_per_thread + item] = result[item]

    @cute.jit
    def launch(
        source: cute.Pointer,
        observed: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, observed, items_per_thread).launch(
            grid=1, block=_THREADS
        )

    source = values_for(np.int32, _TILE, shift=43)
    observed = np.zeros_like(source)
    with device_array(source) as src, device_array(observed) as out:
        compiled = cute.compile[(KeepCUBIN, DumpDir(str(tmp_path)))](
            launch, src, out, _ITEMS
        )
        compiled(src, out)
    np.testing.assert_array_equal(
        observed, _layout(source, 8 if warp else _THREADS, "blocked_to_striped")
    )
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
        assert "cuda_coop_cutlass_" not in sass
        if warp:
            assert re.search(r"\bBAR(?:\.[A-Z0-9_]+)*\b", sass) is None
