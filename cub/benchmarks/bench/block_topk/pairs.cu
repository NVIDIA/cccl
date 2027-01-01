// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/block/block_topk.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include <algorithm>
#include <random>
#include <string>
#include <vector>

#include <device_side_benchmark.cuh>

#include <nvbench/nvbench.cuh>

using algorithm  = cub::detail::block_topk_algorithm;
using algorithms = nvbench::enum_type_list<algorithm::air, algorithm::warp_select>;
using threads    = nvbench::enum_type_list<32, 64, 128>;
using items      = nvbench::enum_type_list<2, 4>;

NVBENCH_DECLARE_ENUM_TYPE_STRINGS(
  algorithm,
  [](algorithm value) {
    return value == algorithm::air ? "air" : "warp_select";
  },
  [](auto) {
    return std::string{};
  })

template <algorithm Algorithm, int BlockThreads, int ItemsPerThread, int Iterations, bool IsFullTile>
__global__ void select_pairs(const float* input, float* scores, int* indices, int k, int num_valid, unsigned mask_stride)
{
  using block_topk         = cub::detail::block_topk<float, BlockThreads, ItemsPerThread, int, Algorithm>;
  constexpr int tile_items = BlockThreads * ItemsPerThread;
  __shared__ typename block_topk::TempStorage storage;

  const auto tile      = static_cast<cuda::std::int64_t>(blockIdx.x);
  const int first_slot = static_cast<int>(threadIdx.x) * ItemsPerThread;
  float original[ItemsPerThread];
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    original[i] = input[(tile * tile_items) + first_slot + i];
  }

#pragma unroll 1
  for (int iter = 0; iter < Iterations; ++iter)
  {
    float keys[ItemsPerThread];
    int values[ItemsPerThread];
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      keys[i]   = original[i];
      values[i] = first_slot + i;
      if constexpr (Iterations > 1)
      {
        // The caller passes zero. Keeping the mask opaque to device compilation forces key normalization
        // and ranking to run on every iteration while preserving the exact input pairs.
        const unsigned mask = iter * mask_stride;
        keys[i]             = cuda::std::bit_cast<float>(cuda::std::bit_cast<unsigned>(keys[i]) ^ mask);
        values[i]           = static_cast<int>(static_cast<unsigned>(values[i]) ^ mask);
      }
    }

    block_topk{storage}.template max_pairs<IsFullTile>(keys, values, k, num_valid);
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      const int slot = first_slot + i;
      if (slot < k)
      {
        if constexpr (Iterations == 1)
        {
          scores[(tile * k) + slot]  = keys[i];
          indices[(tile * k) + slot] = values[i];
        }
        else
        {
          sink(keys[i]);
          sink(values[i]);
        }
      }
    }
    if constexpr (Iterations > 1)
    {
      __syncthreads(); // All lanes must finish reading the shared output before the next selection reuses it.
    }
  }
}

std::vector<float>
make_input(cuda::std::int64_t tiles, int tile_items, int k, int valid_items, const std::string& distribution)
{
  std::vector<float> input(tiles * tile_items, (::cuda::std::numeric_limits<float>::max)());
  std::mt19937 rng{123};
  std::normal_distribution<float> normal;
  for (cuda::std::int64_t tile = 0; tile < tiles; ++tile)
  {
    const auto first = input.begin() + tile * tile_items;
    if (distribution == "normal")
    {
      std::generate_n(first, valid_items, [&] {
        return normal(rng);
      });
      continue;
    }

    // All controlled inputs have identical winning pairs after the shuffle. Only the losing keys differ.
    // common_prefix places winners and losers close in radix order. The other two controls separate
    // them in the first byte, and sign_separated has exactly k nonnegative keys.
    for (int rank = 0; rank < valid_items; ++rank)
    {
      const auto offset = static_cast<cuda::std::uint32_t>(rank);
      float key         = cuda::std::bit_cast<float>(0x3f800000u + offset);
      if (rank < valid_items - k)
      {
        if (distribution == "sign_separated")
        {
          key = -key;
        }
        else if (distribution == "positive_separated")
        {
          key = cuda::std::bit_cast<float>(0x3d000000u + offset);
        }
      }
      first[rank] = key;
    }
    std::shuffle(first, first + valid_items, rng);
  }
  return input;
}

template <algorithm Algorithm, int BlockThreads, int ItemsPerThread, int Iterations, typename ExecTag>
void run_pairs(nvbench::state& state, cuda::std::int64_t tiles, ExecTag exec_tag)
{
  constexpr int tile_items = BlockThreads * ItemsPerThread;
  const auto invalid       = state.get_int64("InvalidItems");
  const auto requested     = state.get_int64("K");
  if (invalid < 0 || invalid >= tile_items || requested < 1 || requested > tile_items - invalid)
  {
    state.skip("K must fit the valid portion of the tile.");
    return;
  }
  const int k           = static_cast<int>(requested);
  const int valid_items = tile_items - static_cast<int>(invalid);
  const auto host       = make_input(tiles, tile_items, k, valid_items, state.get_string("Distribution"));
  thrust::device_vector<float> input(host.begin(), host.end());
  const auto output_size = Iterations == 1 ? tiles * k : 0;
  thrust::device_vector<float> scores(output_size, thrust::no_init);
  thrust::device_vector<int> indices(output_size, thrust::no_init);

  const float* in = thrust::raw_pointer_cast(input.data());
  float* out      = thrust::raw_pointer_cast(scores.data());
  int* idx        = thrust::raw_pointer_cast(indices.data());

  state.add_element_count(tiles * valid_items * Iterations);
  state.add_global_memory_reads<float>(tiles * tile_items);
  if constexpr (Iterations == 1)
  {
    state.add_global_memory_writes<float>(tiles * k, "Scores");
    state.add_global_memory_writes<int>(tiles * k, "Indices");
  }
  state.exec(exec_tag, [&](nvbench::launch& launch) {
    const auto kernel = invalid == 0 ? select_pairs<Algorithm, BlockThreads, ItemsPerThread, Iterations, true>
                                     : select_pairs<Algorithm, BlockThreads, ItemsPerThread, Iterations, false>;
    kernel<<<static_cast<int>(tiles), BlockThreads, 0, launch.get_stream()>>>(in, out, idx, k, valid_items, 0u);
  });
}

template <algorithm Algorithm, int BlockThreads, int ItemsPerThread>
using axes =
  nvbench::type_list<nvbench::enum_type<Algorithm>, nvbench::enum_type<BlockThreads>, nvbench::enum_type<ItemsPerThread>>;

template <algorithm Algorithm, int BlockThreads, int ItemsPerThread>
void pairs(nvbench::state& state, axes<Algorithm, BlockThreads, ItemsPerThread>)
{
  const auto tiles = state.get_int64("Tiles{io}");
  if (tiles < 1 || tiles > (::cuda::std::numeric_limits<int>::max)())
  {
    state.skip("Tile count must fit the grid's x dimension.");
    return;
  }
  run_pairs<Algorithm, BlockThreads, ItemsPerThread, 1>(state, tiles, nvbench::exec_tag::gpu);
}

template <algorithm Algorithm, int BlockThreads, int ItemsPerThread>
void register_pairs(nvbench::state& state, axes<Algorithm, BlockThreads, ItemsPerThread>)
{
  const bool latency = state.get_string("Mode") == "latency";
  const int tiles =
    latency ? 1 : 32 * state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)
  run_pairs<Algorithm, BlockThreads, ItemsPerThread, 64>(
    state, tiles, nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch);
}

NVBENCH_BENCH_TYPES(pairs, NVBENCH_TYPE_AXES(algorithms, threads, items))
  .set_name("base")
  .set_type_axes_names({"Algorithm{ct}", "BlockThreads{ct}", "ItemsPerThread{ct}"})
  .add_int64_axis("K", {8, 32, 48})
  .add_int64_axis("InvalidItems", {0, 5})
  .add_int64_axis("Tiles{io}", {4096})
  .add_string_axis("Distribution", {"normal", "sign_separated", "common_prefix", "positive_separated"});

NVBENCH_BENCH_TYPES(register_pairs, NVBENCH_TYPE_AXES(algorithms, threads, items))
  .set_name("registers")
  .set_type_axes_names({"Algorithm{ct}", "BlockThreads{ct}", "ItemsPerThread{ct}"})
  .add_int64_axis("K", {8, 32, 48})
  .add_int64_axis("InvalidItems", {0, 5})
  .add_string_axis("Mode", {"latency", "throughput"})
  .add_string_axis("Distribution", {"normal", "sign_separated", "common_prefix", "positive_separated"});
