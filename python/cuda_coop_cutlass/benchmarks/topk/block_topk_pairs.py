# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Benchmark block Top-K pair selection across frontier shapes & distributions.

Compares ``cuda.coop.cutlass.topk_max_pairs`` against full cooperative sorting
(``merge_sort_pairs``, ``radix_sort_pairs``) and native ``nvcc -O3`` C++ CUB
``cub::detail::block_topk`` across partial tiles (31-of-93), MoE router widths
(E=128 K=6, E=512 K=22), and sparse-attention block selection (N=2048 K=64/512).

Run A/B comparison with nvbench-compare-robust:
  python topk/block_topk_pairs.py --impl merge_sort -d 0 --jsonbin msort.json
  python topk/block_topk_pairs.py --impl topk -d 0 --jsonbin topk.json
  nvbench-compare-robust msort.json topk.json
"""

import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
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
    make_topk_scores,
    verify_topk_pairs,
)
from cutlass import cute
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop
from cuda.bindings import driver


@dataclass(frozen=True)
class TopKShape:
    threads: int
    items: int
    valid_items: int
    k: int

    @property
    def tile_items(self) -> int:
        return self.threads * self.items


SHAPES = {
    "64x2_v93_k31": TopKShape(threads=64, items=2, valid_items=93, k=31),
    "64x2_k6": TopKShape(threads=64, items=2, valid_items=128, k=6),
    "128x4_k22": TopKShape(threads=128, items=4, valid_items=512, k=22),
    "256x8_k64": TopKShape(threads=256, items=8, valid_items=2048, k=64),
    "256x8_k512": TopKShape(threads=256, items=8, valid_items=2048, k=512),
}

DISTRIBUTIONS = ["normal", "sign_separated", "common_prefix", "tied_7"]
IMPLS = ("topk", "merge_sort", "radix_sort", "cub")
_NEG_FLT_MAX = -3.4028235e38


def _make_cute_launcher(shape: TopKShape, impl: str):
    threads = shape.threads
    items = shape.items
    tile = shape.tile_items
    valid = shape.valid_items
    k = shape.k
    partial = valid < tile

    @cute.kernel
    def select_kernel(
        scores_in: cute.Pointer,
        scores_out: cute.Pointer,
        indices_out: cute.Pointer,
    ):
        row, _, _ = cute.arch.block_idx()
        block = coop.this_block()
        storage = coop.TempStorage(sharing="shared", auto_sync=True)
        rank = cutlass.Int32(block.rank())
        keys = coop.load(block, scores_in + row * tile, items_per_thread=items)
        ids = coop.ThreadData(items)
        for i in cutlass.range_constexpr(items):
            ids[i] = rank * items + i

        if cutlass.const_expr(impl == "topk"):
            if cutlass.const_expr(partial):
                wk, wi = coop.topk_max_pairs(
                    block,
                    keys,
                    ids,
                    k=k,
                    valid_items=valid,
                    temp_storage=storage,
                )
            else:
                wk, wi = coop.topk_max_pairs(
                    block, keys, ids, k=k, temp_storage=storage
                )
        elif cutlass.const_expr(impl == "merge_sort"):
            if cutlass.const_expr(partial):
                wk, wi = coop.merge_sort_pairs(
                    block,
                    keys,
                    ids,
                    descending=True,
                    valid_items=valid,
                    oob_default=cutlass.Float32(_NEG_FLT_MAX),
                    temp_storage=storage,
                )
            else:
                wk, wi = coop.merge_sort_pairs(
                    block, keys, ids, descending=True, temp_storage=storage
                )
        else:
            if cutlass.const_expr(partial):
                padded = coop.ThreadData(items)
                for i in cutlass.range_constexpr(items):
                    slot = rank * items + i
                    padded[i] = (
                        keys[i]
                        if slot < valid
                        else cutlass.Float32(_NEG_FLT_MAX)
                    )
                wk, wi = coop.radix_sort_pairs(
                    block, padded, ids, descending=True, temp_storage=storage
                )
            else:
                wk, wi = coop.radix_sort_pairs(
                    block, keys, ids, descending=True, temp_storage=storage
                )

        coop.store(block, scores_out + row * k, wk, valid_items=k)
        coop.store(block, indices_out + row * k, wi, valid_items=k)

    @cute.jit
    def launcher(
        scores_in: cute.Pointer,
        scores_out: cute.Pointer,
        indices_out: cute.Pointer,
        rows: cutlass.Int32,
        stream: driver.CUstream,
    ):
        select_kernel(scores_in, scores_out, indices_out).launch(
            grid=rows,
            block=threads,
            stream=stream,
            max_number_threads=[threads, 1, 1],
        )

    return launcher


def _native_cub_source(shape: TopKShape) -> str:
    full_flag = "true" if shape.valid_items == shape.tile_items else "false"
    return f"""
#include <cub/block/block_load.cuh>
#include <cub/block/block_topk.cuh>

extern "C" __global__ __launch_bounds__({shape.threads})
void cub_block_topk_pairs(
    const float* __restrict__ scores_in,
    float* __restrict__ scores_out,
    int* __restrict__ indices_out)
{{
  constexpr int Threads = {shape.threads};
  constexpr int Items = {shape.items};
  constexpr int Tile = Threads * Items;
  constexpr int Valid = {shape.valid_items};
  constexpr int K = {shape.k};

  using BlockLoad =
      cub::BlockLoad<float, Threads, Items, cub::BLOCK_LOAD_VECTORIZE>;
  using BlockTopK = cub::detail::block_topk<float, Threads, Items, int>;
  __shared__ union {{
    typename BlockLoad::TempStorage load;
    typename BlockTopK::TempStorage topk;
  }} temp_storage;

  float keys[Items];
  int ids[Items];
  const long long row = static_cast<long long>(blockIdx.x);
  BlockLoad(temp_storage.load).Load(scores_in + row * Tile, keys);
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < Items; ++i) {{
    ids[i] = static_cast<int>(threadIdx.x) * Items + i;
  }}
  BlockTopK(temp_storage.topk)
      .template max_pairs<{full_flag}>(keys, ids, K, Valid);
  #pragma unroll
  for (int i = 0; i < Items; ++i) {{
    const int slot = static_cast<int>(threadIdx.x) * Items + i;
    if (slot < K) {{
      scores_out[row * K + slot] = keys[i];
      indices_out[row * K + slot] = ids[i];
    }}
  }}
}}
"""


_COMPILED_CACHE: dict[tuple, object] = {}


def make_callback(selected_impl: str):
    def bench_block_topk_pairs(state: bench.State):
        impl = (
            state.get_string("Impl")
            if selected_impl == "all"
            else selected_impl
        )
        shape_name = state.get_string("Shape")
        shape = SHAPES[shape_name]
        tiles = int(state.get_int64("Tiles{io}"))
        dist = state.get_string("Distribution")
        launches = int(state.get_int64("Launches"))

        device_id = int(state.get_device())
        stream = driver.CUstream(state.get_stream().addressof())
        host_in = make_topk_scores(
            tiles, shape.tile_items, shape.valid_items, shape.k, dist
        )
        host_scores = np.zeros((tiles, shape.k), dtype=np.float32)
        host_indices = np.full((tiles, shape.k), -1, dtype=np.int32)

        with (
            ExitStack() as stack,
            tempfile.TemporaryDirectory() as tmp,
        ):
            d_in = alloc_device_array(stack, host_in)
            d_scores = alloc_device_array(stack, host_scores)
            d_indices = alloc_device_array(stack, host_indices)

            if impl == "cub":
                cc_major, cc_minor = device_compute_capability(device_id)
                cubin = compile_cpp_cubin(
                    _native_cub_source(shape), cc_major, cc_minor, Path(tmp)
                )
                step_fn = make_cubin_launcher(
                    stack,
                    cubin,
                    "cub_block_topk_pairs",
                    tiles,
                    shape.threads,
                    stream,
                    [d_in, d_scores, d_indices],
                )
            else:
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
                    assumed_align=4,
                )
                p_indices = make_ptr(
                    cutlass.Int32,
                    int(d_indices),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
                cache_key = (device_id, shape_name, impl)
                compiled = _COMPILED_CACHE.get(cache_key)
                if compiled is None:
                    launcher = _make_cute_launcher(shape, impl)
                    compiled = cute.compile(
                        launcher,
                        p_in,
                        p_scores,
                        p_indices,
                        cutlass.Int32(tiles),
                        stream,
                    )
                    _COMPILED_CACHE[cache_key] = compiled
                rows_arg = cutlass.Int32(tiles)

                def step_fn():
                    compiled(p_in, p_scores, p_indices, rows_arg, stream)

            # Independent pre-measurement oracle check.
            step_fn()
            checked(driver.cuStreamSynchronize(stream))
            verify_topk_pairs(
                host_in,
                copy_device_array(d_scores, host_scores),
                copy_device_array(d_indices, host_indices),
                shape.valid_items,
                shape.k,
            )

            if launches > 1:
                graph_exec = capture_graph(stack, stream, step_fn, launches)

                def run_timed(_: bench.Launch):
                    checked(driver.cuGraphLaunch(graph_exec, stream))

            else:

                def run_timed(_: bench.Launch):
                    step_fn()

            state.add_element_count(tiles * shape.valid_items * launches)
            state.add_global_memory_reads(
                tiles * shape.tile_items * 4 * launches
            )
            state.add_global_memory_writes(tiles * shape.k * 8 * launches)
            state.exec(run_timed, batched=False)

    return bench_block_topk_pairs


def make_configure(selected_impl: str):
    def configure(benchmark):
        benchmark.set_name("base")
        if selected_impl == "all":
            benchmark.add_string_axis("Impl", list(IMPLS))
        benchmark.add_string_axis("Shape", list(SHAPES))
        benchmark.add_int64_axis("Tiles{io}", [1, 152, 1024, 4096])
        benchmark.add_string_axis("Distribution", DISTRIBUTIONS)
        benchmark.add_int64_axis("Launches", [1, 16])

    return configure


if __name__ == "__main__":
    chosen_impl, nvbench_argv = extract_option(
        sys.argv, "--impl", (*IMPLS, "all"), "topk"
    )
    run_benchmark(
        make_callback(chosen_impl), make_configure(chosen_impl), nvbench_argv
    )
