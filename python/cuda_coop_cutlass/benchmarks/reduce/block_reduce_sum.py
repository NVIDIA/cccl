# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Python benchmark for block reduce sum using cuda.coop.cutlass.sum.

C++ equivalent: cub/benchmarks/bench/reduce/block_reduce_sum.cu

Compare the six T{ct} values and three Algorithm{ct} values shared by both
providers. The native benchmark also registers, when available, I128, F16,
BF16 and __float128, and BLOCK_REDUCE_WARP_REDUCTIONS_NONDETERMINISTIC,
which cuda.coop.cutlass does not expose. The native type list omits the
unsigned integers supported by cuda.coop.cutlass.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cuda.bench as bench
import cutlass
from _device_side import run_benchmark, run_device_side_benchmark
from cutlass import cute

import cuda.coop.cutlass as coop

TYPE_MAP = {
    "I8": cutlass.Int8,
    "I16": cutlass.Int16,
    "I32": cutlass.Int32,
    "I64": cutlass.Int64,
    "F32": cutlass.Float32,
    "F64": cutlass.Float64,
}

ALGORITHM_MAP = {
    "BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY": "raking_commutative_only",
    "BLOCK_REDUCE_RAKING": "raking",
    "BLOCK_REDUCE_WARP_REDUCTIONS": "warp_reductions",
}


@cute.jit
def block_reduce_sum_rounds(
    seed, algorithm: cutlass.Constexpr, rounds: cutlass.Constexpr
):
    thread = cute.arch.thread_idx()[0]
    data = seed
    contribution = seed
    for _ in cutlass.range(rounds):
        total = coop.sum(coop.this_block(), data, algorithm=algorithm)
        # Only thread zero owns the sum. Other threads reuse their seed for
        # round two, then alternate its sign.
        if thread == 0:
            data = total
        else:
            data = contribution
        contribution = type(seed)(-contribution)
    return data


def block_reduce(algorithm):
    def workload(value_type, rounds):
        bit = (
            cutlass.Uint32(cute.arch.clock())
            >> cutlass.Uint32(cute.arch.lane_idx())
        ) & 1
        seed = value_type(2 * cutlass.Int32(bit) - 1)
        return block_reduce_sum_rounds(seed, algorithm, rounds)

    return workload


def bench_block_reduce_sum(state: bench.State):
    value_type = TYPE_MAP[state.get_string("T{ct}")]
    algorithm = ALGORITHM_MAP[state.get_string("Algorithm{ct}")]
    # Latency mode runs a single block, as in the C++ benchmark.
    latency = state.get_string("Mode") == "latency"
    run_device_side_benchmark(
        state,
        block_reduce(algorithm),
        value_type,
        block_size=state.get_int64("BlockSize"),
        rounds=128,
        grid_size=1 if latency else None,
        # Emit .maxntid, as nvcc does for CUB's __launch_bounds__ kernels.
        # Under CuTe's default .reqntid, ptxas 13.4 if-converts the raking
        # warp's region into predicated loads in every warp.
        bound_threads=True,
    )


def configure(benchmark):
    benchmark.set_name("base")
    benchmark.add_string_axis("T{ct}", list(TYPE_MAP))
    benchmark.add_string_axis("Algorithm{ct}", list(ALGORITHM_MAP))
    benchmark.add_int64_power_of_two_axis("BlockSize", range(6, 11))
    benchmark.add_string_axis("Mode", ["throughput", "latency"])


if __name__ == "__main__":
    run_benchmark(bench_block_reduce_sum, configure, sys.argv)
