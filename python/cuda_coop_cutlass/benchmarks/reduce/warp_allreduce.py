# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compare warp reductions in cuda.coop.cutlass against CuTe shuffle trees.

Covers both root-only reductions (where int32 uses hardware REDUX.SYNC) and
all-lane broadcast reductions used by inference RMSNorm (Width=32, Calls=1)
and fused Gated RMSNorm + group-128 quantization (Width=16, Calls=2).

Run A/B comparison with nvbench-compare-robust:
  python reduce/warp_allreduce.py --impl cute_shfl -d 0 --jsonbin cute.json
  python reduce/warp_allreduce.py --impl coop -d 0 --jsonbin coop.json
  nvbench-compare-robust cute.json coop.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cuda.bench as bench
import cutlass
from _device_side import (
    generate_per_thread_data,
    run_benchmark,
    run_device_side_benchmark,
)
from _frontier_common import extract_option
from cutlass import cute

import cuda.coop.cutlass as coop

TYPE_MAP = {
    "I32": cutlass.Int32,
    "F32": cutlass.Float32,
}

IMPLS = ("coop", "cute_shfl")


@cute.jit
def _cute_tree_sum(val, width: cutlass.Constexpr, bcast: cutlass.Constexpr):
    steps = 5 if width == 32 else 4
    acc = val
    for step in cutlass.range_constexpr(steps):
        if cutlass.const_expr(bcast):
            acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=1 << step)
        else:
            acc = acc + cute.arch.shuffle_sync_down(
                acc, offset=1 << step, mask_and_clamp=31
            )
    return acc


@cute.jit
def _cute_tree_max(val, width: cutlass.Constexpr, bcast: cutlass.Constexpr):
    steps = 5 if width == 32 else 4
    acc = val
    for step in cutlass.range_constexpr(steps):
        if cutlass.const_expr(bcast):
            peer = cute.arch.shuffle_sync_bfly(acc, offset=1 << step)
        else:
            peer = cute.arch.shuffle_sync_down(
                acc, offset=1 << step, mask_and_clamp=31
            )
        acc = peer if peer > acc else acc
    return acc


@cute.jit
def _coop_reduce_op(
    val,
    width: cutlass.Constexpr,
    bcast: cutlass.Constexpr,
    op: cutlass.Constexpr,
):
    lane = cute.arch.lane_idx()
    group = coop.this_warp() if width == 32 else coop.this_warp().group_by(16)
    if cutlass.const_expr(op == "sum"):
        root_val = coop.sum(group, val)
    else:
        root_val = coop.reduce(group, val, binary_op="max")
    if cutlass.const_expr(bcast):
        root_lane = 0 if width == 32 else (lane // 16) * 16
        return cute.arch.shuffle_sync(root_val, root_lane)
    return root_val


@cute.jit
def warp_allreduce_rounds(
    seed,
    impl: cutlass.Constexpr,
    width: cutlass.Constexpr,
    calls_per_round: cutlass.Constexpr,
    bcast: cutlass.Constexpr,
    rounds: cutlass.Constexpr,
):
    lane = cute.arch.lane_idx()
    sublane = lane if width == 32 else (lane & 15)
    val = seed
    consumer = type(seed)(0)
    for _ in cutlass.range(rounds):
        if cutlass.const_expr(impl == "coop"):
            total = _coop_reduce_op(val, width, bcast, "sum")
        else:
            total = _cute_tree_sum(val, width, bcast)

        if cutlass.const_expr(calls_per_round == 2):
            if cutlass.const_expr(impl == "coop"):
                maximum = _coop_reduce_op(val, width, bcast, "max")
            else:
                maximum = _cute_tree_max(val, width, bcast)
            combined = total + maximum
        else:
            combined = total

        if cutlass.const_expr(bcast):
            # Every lane consumes the broadcast aggregate, while only sublane 0
            # carries into the next round so inputs remain non-uniform and
            # bounded across all 128 rounds.
            consumer = consumer + combined
            val = combined if sublane == 0 else seed
        else:
            val = combined if sublane == 0 else seed

    return (consumer + val) if bcast else val


def make_workload(impl: str, width: int, calls: int, bcast: bool):
    def workload(value_type, rounds):
        seed = generate_per_thread_data(value_type)
        return warp_allreduce_rounds(seed, impl, width, calls, bcast, rounds)

    return workload


def make_callback(selected_impl: str):
    def bench_warp_allreduce(state: bench.State):
        impl = (
            state.get_string("Impl")
            if selected_impl == "all"
            else selected_impl
        )
        value_type = TYPE_MAP[state.get_string("T{ct}")]
        width = int(state.get_int64("Width"))
        calls = int(state.get_int64("CallsPerRound"))
        bcast = state.get_string("Broadcast") == "all_lanes"
        latency = state.get_string("Mode") == "latency"

        if not bcast and width != 32:
            state.skip("Root-only mode is measured on full 32-lane warps.")
            return

        run_device_side_benchmark(
            state,
            make_workload(impl, width, calls, bcast),
            value_type,
            block_size=256,
            rounds=128,
            grid_size=1 if latency else None,
            bound_threads=True,
        )

    return bench_warp_allreduce


def make_configure(selected_impl: str):
    def configure(benchmark):
        benchmark.set_name("base")
        if selected_impl == "all":
            benchmark.add_string_axis("Impl", list(IMPLS))
        benchmark.add_string_axis("T{ct}", list(TYPE_MAP))
        benchmark.add_int64_axis("Width", [16, 32])
        benchmark.add_int64_axis("CallsPerRound", [1, 2])
        benchmark.add_string_axis("Broadcast", ["all_lanes", "root_only"])
        benchmark.add_string_axis("Mode", ["throughput", "latency"])

    return configure


if __name__ == "__main__":
    chosen_impl, nvbench_argv = extract_option(
        sys.argv, "--impl", (*IMPLS, "all"), "coop"
    )
    run_benchmark(
        make_callback(chosen_impl), make_configure(chosen_impl), nvbench_argv
    )
