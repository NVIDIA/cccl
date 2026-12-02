// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Turn the counts in each tile into starting offsets, then scan one tile four
// other ways.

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

bool check(cudaError_t status)
{
  if (status != cudaSuccess)
  {
    std::cerr << cudaGetErrorString(status) << '\n';
    return false;
  }
  return true;
}

bool same(const char* name, const int* actual, const std::vector<int>& expected)
{
  for (std::size_t i = 0; i < expected.size(); ++i)
  {
    if (actual[i] != expected[i])
    {
      std::cerr << name << " at " << i << ": expected " << expected[i] << ", got " << actual[i] << '\n';
      return false;
    }
  }
  return true;
}

int main()
{
  constexpr int first_offset = 1000;
  int* counts                = nullptr;
  int* offsets               = nullptr;
  int* results               = nullptr;
  if (!check(cudaMallocManaged(&counts, size * sizeof(int))) || !check(cudaMallocManaged(&offsets, size * sizeof(int)))
      || !check(cudaMallocManaged(&results, 4 * tile_items * sizeof(int))))
  {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < size; ++i)
  {
    counts[i] = i % 5;
  }

  offsets_kernel<<<tile_count, 1>>>(counts, offsets);
  bool valid = check(cudaGetLastError()) && check(cudaDeviceSynchronize());
  if (valid)
  {
    variants_kernel<<<1, 1>>>(counts, first_offset, results);
    valid = check(cudaGetLastError()) && check(cudaDeviceSynchronize());
  }

  if (valid)
  {
    // Every tile starts again from zero.
    std::vector<int> exclusive(size);
    for (int tile = 0; tile < tile_count; ++tile)
    {
      int sum = 0;
      for (int i = 0; i < tile_items; ++i)
      {
        exclusive[tile * tile_items + i] = sum;
        sum += counts[tile * tile_items + i];
      }
    }
    valid = same("offsets", offsets, exclusive);

    std::vector<int> shifted(tile_items), running(tile_items), largest(tile_items), largest_before(tile_items);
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
    valid = valid && same("shifted", results, shifted) && same("running", results + tile_items, running)
         && same("largest", results + 2 * tile_items, largest)
         && same("largest_before", results + 3 * tile_items, largest_before);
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
  const bool freed = check(cudaFree(counts)) && check(cudaFree(offsets)) && check(cudaFree(results));
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
