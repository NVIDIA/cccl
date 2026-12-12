// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Turn the counts in each tile into starting offsets, scan one tile four other
// ways, and scan a tile of 32 values.

#include <cuda/coop/tile.cuh>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

// tile-scan-kernel-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;
constexpr int tile_count = 2;
constexpr int size       = tile_count * tile_items;

__tile_global__ void offsets_kernel(const int* counts, int* offsets)
{
  auto counts_span  = ct::tensor_span{counts, ct::shape<size>{}};
  auto offsets_span = ct::tensor_span{offsets, ct::shape<size>{}};
  auto input        = ct::partition_view{counts_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{offsets_span, ct::shape<tile_items>{}};

  const auto tile_index = ct::bid().x;
  const auto values     = input.load(tile_index);
  const auto sums       = coop::exclusive_sum(values);
  output.store(sums, tile_index);
}
// tile-scan-kernel-end

__tile_global__ void variants_kernel(const int* counts, int first_offset, int* results)
{
  auto counts_span  = ct::tensor_span{counts, ct::shape<size>{}};
  auto results_span = ct::tensor_span{results, ct::shape<4 * tile_items>{}};
  auto input        = ct::partition_view{counts_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{results_span, ct::shape<tile_items>{}};
  const auto values = input.load(0);
  // tile-scan-calls-begin
  auto shifted        = coop::exclusive_sum(values, first_offset);
  auto running        = coop::inclusive_sum(values);
  auto largest        = coop::inclusive_scan(values, cuda::maximum<>{});
  auto largest_before = coop::exclusive_scan(values, cuda::maximum<>{}, 0);
  // tile-scan-calls-end
  output.store(shifted, 0);
  output.store(running, 1);
  output.store(largest, 2);
  output.store(largest_before, 3);
}

// tile-scan-small-begin
[[cutile::hint(0, num_worker_warps_per_cta = 1)]]
__tile_global__ void small_kernel(const int* counts, int* offsets)
{
  auto counts_span  = ct::tensor_span{counts, ct::shape<32>{}};
  auto offsets_span = ct::tensor_span{offsets, ct::shape<32>{}};
  auto input        = ct::partition_view{counts_span, ct::shape<32>{}};
  auto output       = ct::partition_view{offsets_span, ct::shape<32>{}};

  const auto values = input.load(0);
  const auto sums   = coop::exclusive_sum(values);
  output.store(sums, 0);
}
// tile-scan-small-end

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

int main()
{
  constexpr int first_offset = 1000;
  int* counts                = allocate(size);
  int* offsets               = allocate(size);
  int* results               = allocate(4 * tile_items);
  int* small                 = allocate(32);
  if (!counts || !offsets || !results || !small)
  {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < size; ++i)
  {
    counts[i] = i % 5;
  }

  offsets_kernel<<<tile_count, 1>>>(counts, offsets);
  bool valid = launched();
  if (valid)
  {
    variants_kernel<<<1, 1>>>(counts, first_offset, results);
    valid = launched();
  }
  if (valid)
  {
    small_kernel<<<1, 1>>>(counts, small);
    valid = launched();
  }

  if (valid)
  {
    // Every tile starts again from zero.
    std::vector<int> exclusive(size);
    for (int tile = 0; tile < tile_count; ++tile)
    {
      int sum = 0;
      for (int i = tile * tile_items; i < (tile + 1) * tile_items; ++i)
      {
        exclusive[i] = sum;
        sum += counts[i];
      }
    }
    std::vector<int> shifted(tile_items);
    std::vector<int> running(tile_items);
    std::vector<int> largest(tile_items);
    std::vector<int> largest_before(tile_items);
    int sum     = 0;
    int maximum = 0;
    for (int i = 0; i < tile_items; ++i)
    {
      shifted[i]        = first_offset + sum;
      largest_before[i] = maximum;
      sum += counts[i];
      maximum    = std::max(maximum, counts[i]);
      running[i] = sum;
      largest[i] = maximum;
    }
    const std::vector<int> first_32(exclusive.begin(), exclusive.begin() + 32);
    valid = same("offsets", offsets, exclusive);
    valid = valid && same("shifted", results, shifted);
    valid = valid && same("running", results + tile_items, running);
    valid = valid && same("largest", results + 2 * tile_items, largest);
    valid = valid && same("largest_before", results + 3 * tile_items, largest_before);
    valid = valid && same("small", small, first_32);
  }
  if (valid)
  {
    std::cout << "PASS: offsets begin";
    for (int i = 0; i < 6; ++i)
    {
      std::cout << ' ' << offsets[i];
    }
    std::cout << '\n';
  }
  const bool freed      = check(cudaFree(counts)) && check(cudaFree(offsets));
  const bool freed_rest = check(cudaFree(results)) && check(cudaFree(small));
  return freed && freed_rest && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
