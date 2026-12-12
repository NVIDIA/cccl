// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Turn the counts in two tiles into starting offsets and check them.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>
#include <numeric>

#include <cuda_runtime.h>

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

bool check(cudaError_t status)
{
  if (status != cudaSuccess)
  {
    std::cerr << cudaGetErrorString(status) << '\n';
    return false;
  }
  return true;
}

int* allocate()
{
  int* data = nullptr;
  return check(cudaMallocManaged(&data, size * sizeof(int))) ? data : nullptr;
}

// Every tile's offsets start again from zero.
bool offsets_match(const int* counts, const int* offsets)
{
  for (int tile = 0; tile < tile_count; ++tile)
  {
    int expected = 0;
    for (int i = tile * tile_items; i < (tile + 1) * tile_items; ++i)
    {
      if (offsets[i] != expected)
      {
        std::cerr << "offsets[" << i << "]: expected " << expected << '\n';
        return false;
      }
      expected += counts[i];
    }
  }
  return true;
}

int main()
{
  int* counts  = allocate();
  int* offsets = allocate();
  if (!counts || !offsets)
  {
    return EXIT_FAILURE;
  }
  // Two tiles of counts: 0, 1, 2, ... and 256, 257, 258, ...
  std::iota(counts, counts + size, 0);

  // One block for each tile.
  offsets_kernel<<<tile_count, 1>>>(counts, offsets);
  const bool ran   = check(cudaGetLastError()) && check(cudaDeviceSynchronize());
  const bool valid = ran && offsets_match(counts, offsets);
  if (valid)
  {
    std::cout << "PASS: offsets begin";
    for (int tile = 0; tile < tile_count; ++tile)
    {
      const int* first = offsets + tile * tile_items;
      std::cout << (tile == 0 ? " " : " and ");
      std::cout << first[0] << ' ' << first[1] << ' ' << first[2] << ' ' << first[3];
    }
    std::cout << '\n';
  }
  const bool freed = check(cudaFree(counts)) && check(cudaFree(offsets));
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
