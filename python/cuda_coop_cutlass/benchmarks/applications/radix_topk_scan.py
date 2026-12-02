# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Clean-room 4-pass 8-bit Radix Top-K benchmark with histogram scan ablation.

Models a 1,024-thread per-row deterministic radix Top-K kernel over four
MSB-to-LSB 8-bit histogram passes, isolating the two collective seams from
our frontier inference evaluation:
  - ``thread0_scan``: serial thread-0 256-bin histogram prefix walk + bitonic
    survivor sort.
  - ``coop_scan`` (default): ``coop.inclusive_sum`` over the 256 bins +
    bitonic survivor sort.
  - ``coop_scan_merge_sort``: ``coop.inclusive_sum`` + ``coop.merge_sort_pairs``
    over the K survivors.

Run A/B comparison with nvbench-compare-robust:
  python applications/radix_topk_scan.py --impl thread0_scan \\
    -d 0 --jsonbin ref.json
  python applications/radix_topk_scan.py --impl coop_scan \\
    -d 0 --jsonbin cmp.json
  nvbench-compare-robust ref.json cmp.json
"""

import math
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cuda.bench as bench
import cutlass
import numpy as np
from _device_side import run_benchmark
from _frontier_common import (
    alloc_device_array,
    capture_graph,
    checked,
    copy_device_array,
    extract_option,
)
from cutlass import cute
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop
from cuda.bindings import driver

BLOCK_THREADS = 1024
HIST_BINS = 256
SHAPES = {
    "N2048_K64": (2048, 64),
    "N4096_K512": (4096, 512),
    "N32768_K1024": (32768, 1024),
    "N131072_K64": (131072, 64),
}
DISTRIBUTIONS = ["normal", "tied_7"]
IMPLS = ("coop_scan", "thread0_scan", "coop_scan_merge_sort")


@cute.jit
def _f32_to_ordinal(val: cutlass.Float32) -> cutlass.Uint32:
    """Map IEEE-754 float32 monotonically onto unsigned 32-bit ordinals."""
    buf = cute.make_rmem_tensor((1,), cutlass.Float32)
    buf[0] = cutlass.Float32(0.0) if val == cutlass.Float32(0.0) else val
    bits = cute.recast_tensor(buf, cutlass.Uint32)[0]
    sign = bits & cutlass.Uint32(0x80000000)
    return (
        (bits ^ cutlass.Uint32(0xFFFFFFFF))
        if sign != cutlass.Uint32(0)
        else (bits ^ cutlass.Uint32(0x80000000))
    )


@cute.jit
def _warp_exclusive_sum_32(val: cutlass.Int32):
    """Return ``(exclusive_prefix, warp_total)`` across a full 32-lane warp."""
    lane = cute.arch.lane_idx()
    inclusive = val
    for step in cutlass.range_constexpr(5):
        offset = 1 << step
        peer = cute.arch.shuffle_sync_up(inclusive, offset, mask_and_clamp=0)
        if lane >= offset:
            inclusive = inclusive + peer
    total = cute.arch.shuffle_sync(inclusive, 31)
    return inclusive - val, total


def _make_radix_topk_launcher(n_cols: int, k_sel: int, impl: str):
    log2_k = int(math.log2(k_sel))
    use_coop_scan = impl != "thread0_scan"
    use_coop_sort = impl == "coop_scan_merge_sort"
    num_chunks = (n_cols + BLOCK_THREADS - 1) // BLOCK_THREADS
    vec = 2 if n_cols < BLOCK_THREADS * 4 else 4
    vec_iters = n_cols // (BLOCK_THREADS * vec)

    @cute.kernel
    def radix_topk_kernel(
        scores_in: cute.Pointer,
        scores_out: cute.Pointer,
        indices_out: cute.Pointer,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp_id = tid >> 5
        lane = tid & 31
        row_base = row * n_cols

        smem = cutlass.memory.SmemAllocator()
        s_hist = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(HIST_BINS), 16
        )
        s_state = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(5), 16)
        s_warp_ties = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(32), 16
        )
        s_keys = smem.allocate_tensor(
            cutlass.Int64, cute.make_layout(BLOCK_THREADS), 16
        )
        s_vals = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(BLOCK_THREADS), 16
        )

        if cutlass.const_expr(use_coop_scan or use_coop_sort):
            block = coop.this_block()
            scratch = coop.TempStorage(sharing="shared", auto_sync=True)

        if tid == 0:
            s_state[0] = cutlass.Uint32(0)  # prefix
            s_state[1] = cutlass.Uint32(0)  # mask
            s_state[2] = cutlass.Uint32(k_sel)  # remaining_k
            s_state[3] = cutlass.Uint32(0)  # strict_count
            s_state[4] = cutlass.Uint32(0)  # tie_cursor
        cute.arch.sync_threads()

        # Phase 1: Four 8-bit MSB-to-LSB radix histogram passes.
        row_vec = cute.make_tensor(
            scores_in + row_base,
            cute.make_layout((vec, BLOCK_THREADS, vec_iters)),
        )
        for p in cutlass.range_constexpr(4):
            shift = 24 - 8 * p
            if tid < HIST_BINS:
                s_hist[tid] = cutlass.Int32(0)
            cute.arch.sync_threads()

            prefix = s_state[0]
            mask = s_state[1]
            rem_k = cutlass.Int32(s_state[2])

            for step in cutlass.range(vec_iters):
                for vi in cutlass.range_constexpr(vec):
                    v = row_vec[vi, tid, step]
                    ord_u = _f32_to_ordinal(v)
                    if cutlass.const_expr(p == 0):
                        digit = cutlass.Int32(
                            (ord_u >> cutlass.Uint32(shift))
                            & cutlass.Uint32(0xFF)
                        )
                        cute.arch.atomic_add(
                            s_hist.iterator + digit,
                            cutlass.Int32(1),
                            scope="cta",
                        )
                    else:
                        if (ord_u & mask) == prefix:
                            digit = cutlass.Int32(
                                (ord_u >> cutlass.Uint32(shift))
                                & cutlass.Uint32(0xFF)
                            )
                            cute.arch.atomic_add(
                                s_hist.iterator + digit,
                                cutlass.Int32(1),
                                scope="cta",
                            )
            cute.arch.sync_threads()

            if cutlass.const_expr(use_coop_scan):
                bin_id = cutlass.Int32(255) - tid
                cnt = cutlass.Int32(0)
                if tid < HIST_BINS:
                    cnt = s_hist[bin_id]
                cum = coop.inclusive_sum(block, cnt, temp_storage=scratch)
                if tid < HIST_BINS:
                    before = cum - cnt
                    if before < rem_k and cum >= rem_k:
                        s_state[0] = prefix | (
                            cutlass.Uint32(bin_id) << cutlass.Uint32(shift)
                        )
                        s_state[1] = mask | (
                            cutlass.Uint32(0xFF) << cutlass.Uint32(shift)
                        )
                        s_state[2] = cutlass.Uint32(rem_k - before)
            else:
                if tid == 0:
                    acc = cutlass.Int32(0)
                    found = cutlass.Int32(0)
                    sel_bin = cutlass.Int32(0)
                    above = cutlass.Int32(0)
                    for b in cutlass.range(HIST_BINS):
                        bin_id = cutlass.Int32(255) - b
                        cnt = s_hist[bin_id]
                        if found == 0:
                            if acc + cnt >= rem_k:
                                sel_bin = bin_id
                                above = acc
                                found = cutlass.Int32(1)
                        acc = acc + cnt
                    s_state[0] = prefix | (
                        cutlass.Uint32(sel_bin) << cutlass.Uint32(shift)
                    )
                    s_state[1] = mask | (
                        cutlass.Uint32(0xFF) << cutlass.Uint32(shift)
                    )
                    s_state[2] = cutlass.Uint32(rem_k - above)
            cute.arch.sync_threads()

        # Phase 2: Gather strict winners (> threshold) and first rem_k ties.
        threshold = s_state[0]
        need_ties = cutlass.Int32(s_state[2])
        tie_base_slot = cutlass.Int32(k_sel) - need_ties

        for chunk in cutlass.range(num_chunks):
            col = chunk * BLOCK_THREADS + tid
            in_bounds = col < n_cols
            val = cutlass.Float32(0)
            ord_u = cutlass.Uint32(0)
            if in_bounds:
                val = scores_in[row_base + col]
                ord_u = _f32_to_ordinal(val)
            signed_ord = cutlass.Int64(
                cutlass.Int32(ord_u ^ cutlass.Uint32(0x80000000))
            )
            packed_key = (signed_ord << cutlass.Int64(32)) | cutlass.Int64(
                cutlass.Int32(0x7FFFFFFF) - col
            )

            if in_bounds and ord_u > threshold:
                pos = cute.arch.atomic_add(
                    s_state.iterator + 3, cutlass.Uint32(1), scope="cta"
                )
                s_keys[cutlass.Int32(pos)] = packed_key
                s_vals[cutlass.Int32(pos)] = val

            ties_so_far = cutlass.Int32(s_state[4])
            if ties_so_far < need_ties:
                is_tie = (
                    cutlass.Int32(1)
                    if (in_bounds and ord_u == threshold)
                    else cutlass.Int32(0)
                )
                lane_off, warp_total = _warp_exclusive_sum_32(is_tie)
                if lane == 31:
                    s_warp_ties[warp_id] = warp_total
                cute.arch.sync_threads()

                if warp_id == 0:
                    w_cnt = s_warp_ties[lane]
                    w_off, chunk_ties = _warp_exclusive_sum_32(w_cnt)
                    s_warp_ties[lane] = ties_so_far + w_off
                    if lane == 31:
                        s_state[4] = cutlass.Uint32(ties_so_far + chunk_ties)
                cute.arch.sync_threads()

                if is_tie != 0:
                    rank_in_ties = s_warp_ties[warp_id] + lane_off
                    if rank_in_ties < need_ties:
                        slot = tie_base_slot + rank_in_ties
                        s_keys[slot] = packed_key
                        s_vals[slot] = val
                cute.arch.sync_threads()

        cute.arch.sync_threads()

        # Phase 3: Sort K survivors descending by (ordinal, -index).
        if cutlass.const_expr(use_coop_sort):
            ktd = coop.ThreadData(1)
            vtd = coop.ThreadData(1)
            ktd[0] = s_keys[tid] if tid < k_sel else cutlass.Int64(-(1 << 63))
            vtd[0] = s_vals[tid] if tid < k_sel else cutlass.Float32(0.0)
            sk, sv = coop.merge_sort_pairs(
                block,
                ktd,
                vtd,
                descending=True,
                valid_items=k_sel,
                oob_default=cutlass.Int64(-(1 << 63)),
                temp_storage=scratch,
            )
            if tid < k_sel:
                low32 = sk[0] & cutlass.Int64(0x7FFFFFFF)
                orig_idx = cutlass.Int64(0x7FFFFFFF) - low32
                scores_out[row * k_sel + tid] = sv[0]
                indices_out[row * k_sel + tid] = orig_idx
        else:
            for stage in cutlass.range_constexpr(log2_k):
                k_box = 2 << stage
                for step in cutlass.range_constexpr(stage + 1):
                    stride = 1 << (stage - step)
                    if tid < k_sel:
                        ixj = tid ^ stride
                        if ixj > tid:
                            asc_dir = (tid & k_box) != 0
                            ki = s_keys[tid]
                            kj = s_keys[ixj]
                            vi = s_vals[tid]
                            vj = s_vals[ixj]
                            swap = (ki > kj) if asc_dir else (ki < kj)
                            if swap:
                                s_keys[tid] = kj
                                s_keys[ixj] = ki
                                s_vals[tid] = vj
                                s_vals[ixj] = vi
                    cute.arch.sync_threads()

            if tid < k_sel:
                low32 = s_keys[tid] & cutlass.Int64(0x7FFFFFFF)
                orig_idx = cutlass.Int64(0x7FFFFFFF) - low32
                scores_out[row * k_sel + tid] = s_vals[tid]
                indices_out[row * k_sel + tid] = orig_idx

    @cute.jit
    def launcher(
        scores_in: cute.Pointer,
        scores_out: cute.Pointer,
        indices_out: cute.Pointer,
        rows: cutlass.Int32,
        stream: driver.CUstream,
    ):
        radix_topk_kernel(scores_in, scores_out, indices_out).launch(
            grid=rows,
            block=BLOCK_THREADS,
            stream=stream,
            max_number_threads=[BLOCK_THREADS, 1, 1],
        )

    return launcher


def _make_radix_inputs(rows: int, cols: int, dist: str, seed=20261027):
    rng = np.random.default_rng(seed)
    if dist == "normal":
        return rng.standard_normal((rows, cols), dtype=np.float32)
    if dist == "tied_7":
        return rng.integers(-3, 4, size=(rows, cols)).astype(np.float32)
    raise ValueError(f"Unsupported distribution: {dist!r}")


def _verify_exact_sorted_topk(
    inputs: np.ndarray, got_scores: np.ndarray, got_indices: np.ndarray, k: int
) -> None:
    """Check bit-exact FP32 values and lower-index tie-breaking order."""
    order = np.argsort(-inputs, axis=1, kind="stable")[:, :k]
    expected_scores = np.take_along_axis(inputs, order, axis=1)
    np.testing.assert_array_equal(
        got_indices, order.astype(np.int64), err_msg="Top-K index mismatch"
    )
    np.testing.assert_array_equal(
        got_scores.view(np.uint32),
        expected_scores.view(np.uint32),
        err_msg="Top-K FP32 bit mismatch",
    )


_COMPILED_CACHE: dict[tuple, object] = {}


def make_callback(selected_impl: str):
    def bench_radix_topk_scan(state: bench.State):
        impl = (
            state.get_string("Impl")
            if selected_impl == "all"
            else selected_impl
        )
        shape_name = state.get_string("Shape")
        n_cols, k_sel = SHAPES[shape_name]
        rows = int(state.get_int64("Rows"))
        dist = state.get_string("Distribution")
        launches = int(state.get_int64("Launches"))

        if rows * n_cols > 64 * 1024 * 1024:
            state.skip("Skipping oversized allocation state.")
            return

        device_id = int(state.get_device())
        stream = driver.CUstream(state.get_stream().addressof())
        host_in = _make_radix_inputs(rows, n_cols, dist)
        host_scores = np.zeros((rows, k_sel), dtype=np.float32)
        host_indices = np.full((rows, k_sel), -1, dtype=np.int64)

        with ExitStack() as stack:
            d_in = alloc_device_array(stack, host_in)
            d_scores = alloc_device_array(stack, host_scores)
            d_indices = alloc_device_array(stack, host_indices)

            p_in = make_ptr(
                cutlass.Float32,
                int(d_in),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_scores = make_ptr(
                cutlass.Float32,
                int(d_scores),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_indices = make_ptr(
                cutlass.Int64,
                int(d_indices),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )

            cache_key = (device_id, shape_name, impl)
            compiled = _COMPILED_CACHE.get(cache_key)
            if compiled is None:
                launcher = _make_radix_topk_launcher(n_cols, k_sel, impl)
                compiled = cute.compile(
                    launcher,
                    p_in,
                    p_scores,
                    p_indices,
                    cutlass.Int32(rows),
                    stream,
                )
                _COMPILED_CACHE[cache_key] = compiled

            rows_arg = cutlass.Int32(rows)

            def step_fn():
                compiled(p_in, p_scores, p_indices, rows_arg, stream)

            # Bit-exact oracle check before timing.
            step_fn()
            checked(driver.cuStreamSynchronize(stream))
            _verify_exact_sorted_topk(
                host_in,
                copy_device_array(d_scores, host_scores),
                copy_device_array(d_indices, host_indices),
                k_sel,
            )

            if launches > 1:
                graph_exec = capture_graph(stack, stream, step_fn, launches)

                def run_timed(_: bench.Launch):
                    checked(driver.cuGraphLaunch(graph_exec, stream))

            else:

                def run_timed(_: bench.Launch):
                    step_fn()

            state.add_element_count(rows * n_cols * launches)
            state.add_global_memory_reads(rows * n_cols * 4 * launches)
            state.add_global_memory_writes(rows * k_sel * 12 * launches)
            state.exec(run_timed, batched=False)

    return bench_radix_topk_scan


def make_configure(selected_impl: str):
    def configure(benchmark):
        benchmark.set_name("base")
        if selected_impl == "all":
            benchmark.add_string_axis("Impl", list(IMPLS))
        benchmark.add_string_axis("Shape", list(SHAPES))
        benchmark.add_int64_axis("Rows", [1, 152, 1024])
        benchmark.add_string_axis("Distribution", DISTRIBUTIONS)
        benchmark.add_int64_axis("Launches", [1, 32])

    return configure


if __name__ == "__main__":
    chosen_impl, nvbench_argv = extract_option(
        sys.argv, "--impl", (*IMPLS, "all"), "coop_scan"
    )
    run_benchmark(
        make_callback(chosen_impl), make_configure(chosen_impl), nvbench_argv
    )
