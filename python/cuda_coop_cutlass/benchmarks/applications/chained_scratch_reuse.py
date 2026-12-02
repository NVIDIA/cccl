# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Benchmark multi-collective shared TempStorage reuse across CuTe and C++ CUB.

Distills the three-collective probability-sampling chunk loop uncovered in the
frontier inference evaluation:
  BlockReduce (sum) -> BlockScan (inclusive_sum) -> BlockAdjacentDifference
sharing one ``TempStorage`` union per 1,024-thread block across ``Chunks`` of
4,096 vocabulary probabilities.

Comparing ``--impl cub`` with ``--impl cutlass`` isolates the per-chunk LTO
scratch address-space and rank-0 broadcast overhead in NVBench.

Run A/B comparison with nvbench-compare-robust:
  python applications/chained_scratch_reuse.py --impl cub \\
    -d 0 --jsonbin cub.json
  python applications/chained_scratch_reuse.py --impl cutlass \\
    -d 0 --jsonbin cute.json
  nvbench-compare-robust cub.json cute.json
"""

import sys
import tempfile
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
    compile_cpp_cubin,
    copy_device_array,
    device_compute_capability,
    extract_option,
    make_cubin_launcher,
)
from cutlass import cute
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop
from cuda.bindings import driver

BLOCK_THREADS = 1024
VEC_SIZE = 4
CHUNK_ITEMS = BLOCK_THREADS * VEC_SIZE
IMPLS = ("cutlass", "cub")


def _make_cutlass_sampling_launcher(num_chunks: int):
    vocab = num_chunks * CHUNK_ITEMS

    @cute.kernel
    def sample_chunks_kernel(
        probs_in: cute.Pointer,
        u_samples: cute.Pointer,
        sampled_out: cute.Pointer,
    ):
        tx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        block = coop.this_block()
        storage = coop.TempStorage(sharing="shared", auto_sync=True)

        smem = cutlass.memory.SmemAllocator()
        s_agg = smem.allocate_tensor(cutlass.Float32, cute.make_layout(1), 16)
        s_state = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1), 16)

        u_val = u_samples[row]
        running = cutlass.Float32(0.0)
        if tx == 0:
            s_state[0] = cutlass.Int32(vocab - 1)
        cute.arch.sync_threads()

        row_base = row * vocab
        for chunk in cutlass.range(num_chunks):
            chunk_offset = row_base + chunk * CHUNK_ITEMS
            items = coop.load(
                block, probs_in + chunk_offset, items_per_thread=VEC_SIZE
            )
            chunk_sum = coop.sum(
                block,
                items,
                algorithm="warp_reductions",
                temp_storage=storage,
            )
            if tx == 0:
                s_agg[0] = chunk_sum
            cute.arch.sync_threads()
            total_chunk = s_agg[0]

            if running + total_chunk > u_val:
                cdf = coop.inclusive_sum(
                    block,
                    items,
                    algorithm="warp_scans",
                    temp_storage=storage,
                )
                gt_flags = coop.ThreadData(VEC_SIZE)
                for j in cutlass.range_constexpr(VEC_SIZE):
                    gt_flags[j] = (
                        cutlass.Int8(1)
                        if (cdf[j] + running > u_val)
                        else cutlass.Int8(0)
                    )
                prev_flag = (
                    cutlass.Int8(1) if running > u_val else cutlass.Int8(0)
                )
                diff = coop.adjacent_difference(
                    block,
                    gt_flags,
                    direction="left",
                    tile_predecessor_item=prev_flag,
                    temp_storage=storage,
                )
                base_id = chunk * CHUNK_ITEMS + tx * VEC_SIZE
                for j in cutlass.range_constexpr(VEC_SIZE):
                    if diff[j] > cutlass.Int8(0):
                        cute.arch.atomic_min(s_state.iterator, base_id + j)
                cute.arch.sync_threads()
            running = running + total_chunk

        if tx == 0:
            sampled_out[row] = s_state[0]

    @cute.jit
    def launcher(
        probs_in: cute.Pointer,
        u_samples: cute.Pointer,
        sampled_out: cute.Pointer,
        rows: cutlass.Int32,
        stream: driver.CUstream,
    ):
        sample_chunks_kernel(probs_in, u_samples, sampled_out).launch(
            grid=rows,
            block=BLOCK_THREADS,
            stream=stream,
            max_number_threads=[BLOCK_THREADS, 1, 1],
        )

    return launcher


def _native_cub_sampling_source(num_chunks: int) -> str:
    vocab = num_chunks * CHUNK_ITEMS
    return f"""
#include <cub/block/block_adjacent_difference.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

extern "C" __global__ __launch_bounds__({BLOCK_THREADS})
void cub_sample_chunks(
    const float* __restrict__ probs_in,
    const float* __restrict__ u_samples,
    int* __restrict__ sampled_out)
{{
  constexpr int Threads = {BLOCK_THREADS};
  constexpr int Vec = {VEC_SIZE};
  constexpr int ChunkItems = {CHUNK_ITEMS};
  constexpr int NumChunks = {num_chunks};
  constexpr int Vocab = {vocab};

  using BlockLoad =
      cub::BlockLoad<float, Threads, Vec, cub::BLOCK_LOAD_VECTORIZE>;
  using BlockReduce =
      cub::BlockReduce<float, Threads, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;
  using BlockScan =
      cub::BlockScan<float, Threads, cub::BLOCK_SCAN_WARP_SCANS>;
  using BlockAdjDiff = cub::BlockAdjacentDifference<signed char, Threads>;

  __shared__ struct {{
    union {{
      typename BlockLoad::TempStorage load;
      typename BlockReduce::TempStorage reduce;
      typename BlockScan::TempStorage scan;
      typename BlockAdjDiff::TempStorage adj;
    }} prim;
    float agg;
    int sampled_id;
  }} smem;

  const int tx = static_cast<int>(threadIdx.x);
  const long long row = static_cast<long long>(blockIdx.x);
  const float u_val = u_samples[row];
  float running = 0.0f;
  if (tx == 0) {{
    smem.sampled_id = Vocab - 1;
  }}
  __syncthreads();

  const float* row_probs = probs_in + row * Vocab;
  for (int chunk = 0; chunk < NumChunks; ++chunk) {{
    float items[Vec];
    BlockLoad(smem.prim.load).Load(row_probs + chunk * ChunkItems, items);
    __syncthreads();
    const float chunk_sum = BlockReduce(smem.prim.reduce).Sum(items);
    if (tx == 0) {{
      smem.agg = chunk_sum;
    }}
    __syncthreads();
    const float total_chunk = smem.agg;

    if (running + total_chunk > u_val) {{
      float cdf[Vec];
      BlockScan(smem.prim.scan).InclusiveSum(items, cdf);
      __syncthreads();
      signed char gt[Vec];
      #pragma unroll
      for (int j = 0; j < Vec; ++j) {{
        gt[j] = (cdf[j] + running > u_val) ? 1 : 0;
      }}
      signed char diff[Vec];
      const signed char pred = (running > u_val) ? 1 : 0;
      BlockAdjDiff(smem.prim.adj).SubtractLeft(
          gt, diff, cuda::std::minus<>(), pred);
      __syncthreads();
      const int base_id = chunk * ChunkItems + tx * Vec;
      #pragma unroll
      for (int j = 0; j < Vec; ++j) {{
        if (diff[j] > 0) {{
          atomicMin(&smem.sampled_id, base_id + j);
        }}
      }}
      __syncthreads();
    }}
    running += total_chunk;
  }}

  if (tx == 0) {{
    sampled_out[row] = smem.sampled_id;
  }}
}}
"""


def _make_sampling_inputs(rows: int, num_chunks: int, traversal: str):
    vocab = num_chunks * CHUNK_ITEMS
    rng = np.random.default_rng(20261108)
    raw = rng.uniform(0.5, 1.5, size=(rows, vocab)).astype(np.float64)
    probs64 = raw / raw.sum(axis=1, keepdims=True)
    probs32 = probs64.astype(np.float32)

    if traversal == "full_scan":
        # u_val = 0.02 enters the scan + adjacent_difference branch on ~98%
        # of chunks once running > u_val, maximizing shared-scratch traffic.
        u_vals = np.full((rows,), 0.02, dtype=np.float32)
    else:
        u_vals = np.linspace(0.15, 0.85, rows, dtype=np.float32)

    cdf = np.cumsum(probs64, axis=1)
    expected = np.array(
        [
            int(np.searchsorted(cdf[r], float(u_vals[r]), side="right"))
            for r in range(rows)
        ],
        dtype=np.int32,
    )
    expected = np.minimum(expected, vocab - 1)
    return probs32, u_vals, expected


_COMPILED_CACHE: dict[tuple, object] = {}


def make_callback(selected_impl: str):
    def bench_chained_scratch_reuse(state: bench.State):
        impl = (
            state.get_string("Impl")
            if selected_impl == "all"
            else selected_impl
        )
        rows = int(state.get_int64("Rows"))
        chunks = int(state.get_int64("Chunks"))
        traversal = state.get_string("Traversal")
        launches = int(state.get_int64("Launches"))
        vocab = chunks * CHUNK_ITEMS

        device_id = int(state.get_device())
        stream = driver.CUstream(state.get_stream().addressof())
        probs, u_vals, expected = _make_sampling_inputs(rows, chunks, traversal)
        host_out = np.full((rows,), -1, dtype=np.int32)

        with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
            d_probs = alloc_device_array(stack, probs)
            d_u = alloc_device_array(stack, u_vals)
            d_out = alloc_device_array(stack, host_out)

            if impl == "cub":
                cc_major, cc_minor = device_compute_capability(device_id)
                cubin = compile_cpp_cubin(
                    _native_cub_sampling_source(chunks),
                    cc_major,
                    cc_minor,
                    Path(tmp),
                )
                step_fn = make_cubin_launcher(
                    stack,
                    cubin,
                    "cub_sample_chunks",
                    rows,
                    BLOCK_THREADS,
                    stream,
                    [d_probs, d_u, d_out],
                )
            else:
                p_probs = make_ptr(
                    cutlass.Float32,
                    int(d_probs),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                p_u = make_ptr(
                    cutlass.Float32,
                    int(d_u),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                p_out = make_ptr(
                    cutlass.Int32,
                    int(d_out),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                cache_key = (device_id, chunks)
                compiled = _COMPILED_CACHE.get(cache_key)
                if compiled is None:
                    launcher = _make_cutlass_sampling_launcher(chunks)
                    compiled = cute.compile(
                        launcher,
                        p_probs,
                        p_u,
                        p_out,
                        cutlass.Int32(rows),
                        stream,
                    )
                    _COMPILED_CACHE[cache_key] = compiled
                rows_arg = cutlass.Int32(rows)

                def step_fn():
                    compiled(p_probs, p_u, p_out, rows_arg, stream)

            step_fn()
            checked(driver.cuStreamSynchronize(stream))
            observed = copy_device_array(d_out, host_out)
            # Allow +-1 token index tolerance for float32 vs float64 rounding.
            if np.any(np.abs(observed - expected) > 1):
                raise AssertionError(
                    f"Sampled index mismatch: {observed} vs {expected}"
                )

            if launches > 1:
                graph_exec = capture_graph(stack, stream, step_fn, launches)

                def run_timed(_: bench.Launch):
                    checked(driver.cuGraphLaunch(graph_exec, stream))

            else:

                def run_timed(_: bench.Launch):
                    step_fn()

            state.add_element_count(rows * vocab * launches)
            state.add_global_memory_reads(
                (rows * vocab * 4 + rows * 4) * launches
            )
            state.add_global_memory_writes(rows * 4 * launches)
            state.exec(run_timed, batched=False)

    return bench_chained_scratch_reuse


def make_configure(selected_impl: str):
    def configure(benchmark):
        benchmark.set_name("base")
        if selected_impl == "all":
            benchmark.add_string_axis("Impl", list(IMPLS))
        benchmark.add_int64_axis("Rows", [1, 16, 64])
        benchmark.add_int64_axis("Chunks", [8, 32])
        benchmark.add_string_axis("Traversal", ["early_exit", "full_scan"])
        benchmark.add_int64_axis("Launches", [1, 16])

    return configure


if __name__ == "__main__":
    chosen_impl, nvbench_argv = extract_option(
        sys.argv, "--impl", (*IMPLS, "all"), "cutlass"
    )
    run_benchmark(
        make_callback(chosen_impl), make_configure(chosen_impl), nvbench_argv
    )
