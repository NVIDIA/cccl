// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Scan a tile of 64 counts and a tile of 512 in one kernel, and regroup a tile
// of 512 values for 64 and for 256 threads.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int small_items = 64;
constexpr int large_items = 512;
constexpr int tile_count  = 2;
constexpr int small_size  = tile_count * small_items;
constexpr int large_size  = tile_count * large_items;

// tile-compose-hint-begin
[[cutile::hint(0, num_worker_warps_per_cta = 2)]]
__tile_global__ void
offsets_kernel(const int* small_counts, const int* large_counts, int* small_offsets, int* large_offsets)
{
  auto small_in  = ct::tensor_span{small_counts, ct::shape<small_size>{}};
  auto large_in  = ct::tensor_span{large_counts, ct::shape<large_size>{}};
  auto small_out = ct::tensor_span{small_offsets, ct::shape<small_size>{}};
  auto large_out = ct::tensor_span{large_offsets, ct::shape<large_size>{}};

  const auto tile_index = ct::bid().x;
  const auto small      = ct::partition_view{small_in, ct::shape<small_items>{}}.load(tile_index);
  const auto large      = ct::partition_view{large_in, ct::shape<large_items>{}}.load(tile_index);
  const auto small_sums = coop::exclusive_sum(small);
  const auto large_sums = coop::exclusive_sum(large);
  ct::partition_view{small_out, ct::shape<small_items>{}}.store(small_sums, tile_index);
  ct::partition_view{large_out, ct::shape<large_items>{}}.store(large_sums, tile_index);
}
// tile-compose-hint-end

// tile-compose-threads-begin
template <int Threads>
[[cutile::hint(0, num_worker_warps_per_cta = Threads / 32)]]
__tile_global__ void regroup_kernel(const int* source, int* results)
{
  auto source_span  = ct::tensor_span{source, ct::shape<large_items>{}};
  auto results_span = ct::tensor_span{results, ct::shape<2 * large_items>{}};
  auto input        = ct::partition_view{source_span, ct::shape<large_items>{}};
  auto output       = ct::partition_view{results_span, ct::shape<large_items>{}};

  const coop::exchange_policy<Threads> width{};
  const auto values   = input.load(0);
  const auto blocked  = coop::exchange_striped_to_blocked(values, width);
  const auto restored = coop::exchange_blocked_to_striped(blocked, width);
  output.store(blocked, 0);
  output.store(restored, 1);
}
// tile-compose-threads-end

bool check(cudaError_t status)
{
  if (status != cudaSuccess)
  {
    std::cerr << cudaGetErrorString(status) << '\n';
    return false;
  }
  return true;
}

bool launched()
{
  return check(cudaGetLastError()) && check(cudaDeviceSynchronize());
}

int* allocate(int items)
{
  int* data = nullptr;
  return check(cudaMallocManaged(&data, items * sizeof(int))) ? data : nullptr;
}

bool same(const char* name, const int* actual, const std::vector<int>& expected)
{
  for (std::size_t i = 0; i < expected.size(); ++i)
  {
    if (actual[i] != expected[i])
    {
      std::cerr << name << "[" << i << "]: expected " << expected[i] << '\n';
      return false;
    }
  }
  return true;
}

// Every tile's offsets start again from zero.
std::vector<int> offsets_of(const int* counts, int items)
{
  std::vector<int> expected(tile_count * items);
  for (int tile = 0; tile < tile_count; ++tile)
  {
    int sum = 0;
    for (int i = tile * items; i < (tile + 1) * items; ++i)
    {
      expected[i] = sum;
      sum += counts[i];
    }
  }
  return expected;
}

// Thread t holds the values at positions t, t + threads and so on.
bool regrouped(const int* source, const int* results, int threads)
{
  const int items = large_items / threads;
  std::vector<int> blocked(large_items);
  for (int t = 0; t < threads; ++t)
  {
    for (int j = 0; j < items; ++j)
    {
      blocked[t * items + j] = source[j * threads + t];
    }
  }
  const std::vector<int> restored(source, source + large_items);
  return same("blocked", results, blocked) && same("restored", results + large_items, restored);
}

int main()
{
  int* small_counts  = allocate(small_size);
  int* large_counts  = allocate(large_size);
  int* small_offsets = allocate(small_size);
  int* large_offsets = allocate(large_size);
  int* source        = allocate(large_items);
  int* for_64        = allocate(2 * large_items);
  int* for_256       = allocate(2 * large_items);
  if (!small_counts || !large_counts || !small_offsets || !large_offsets || !source || !for_64 || !for_256)
  {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < small_size; ++i)
  {
    small_counts[i] = i % 5;
  }
  for (int i = 0; i < large_size; ++i)
  {
    large_counts[i] = i % 7 + 1;
  }
  for (int i = 0; i < large_items; ++i)
  {
    source[i] = i;
  }

  offsets_kernel<<<tile_count, 1>>>(small_counts, large_counts, small_offsets, large_offsets);
  bool valid = launched();
  if (valid)
  {
    regroup_kernel<64><<<1, 1>>>(source, for_64);
    valid = launched();
  }
  if (valid)
  {
    regroup_kernel<256><<<1, 1>>>(source, for_256);
    valid = launched();
  }

  if (valid)
  {
    valid = same("small_offsets", small_offsets, offsets_of(small_counts, small_items));
    valid = valid && same("large_offsets", large_offsets, offsets_of(large_counts, large_items));
    valid = valid && regrouped(source, for_64, 64) && regrouped(source, for_256, 256);
  }
  if (valid)
  {
    std::cout << "PASS: offsets begin";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << small_offsets[i];
    }
    std::cout << " and";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << large_offsets[i];
    }
    std::cout << ", regrouped for 64 threads";
    for (int i = 0; i < 3; ++i)
    {
      std::cout << ' ' << for_64[i];
    }
    std::cout << ", for 256 threads";
    for (int i = 0; i < 3; ++i)
    {
      std::cout << ' ' << for_256[i];
    }
    std::cout << '\n';
  }
  bool freed = check(cudaFree(small_counts)) && check(cudaFree(large_counts));
  freed      = check(cudaFree(small_offsets)) && check(cudaFree(large_offsets)) && freed;
  freed      = check(cudaFree(source)) && check(cudaFree(for_64)) && check(cudaFree(for_256)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
