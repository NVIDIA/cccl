// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Turn 456 counts into offsets: one full tile and one of 200 values.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>

#include <cuda_runtime.h>

namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;

__tile_global__ void offsets_kernel(const int* counts, int* offsets, int size)
{
  auto extents      = ct::extents<int, ct::dynamic_extent>{size};
  auto counts_span  = ct::tensor_span{counts, extents};
  auto offsets_span = ct::tensor_span{offsets, extents};
  auto input        = ct::partition_view{counts_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{offsets_span, ct::shape<tile_items>{}};

  const auto tile_index = ct::bid().x;
  const auto values     = input.load_masked(tile_index);
  const auto sums       = coop::exclusive_sum(values);
  output.store_masked(sums, tile_index);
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

int* allocate(int items)
{
  int* data = nullptr;
  return check(cudaMallocManaged(&data, items * sizeof(int))) ? data : nullptr;
}

// Every tile's offsets start again from zero, and nothing past the end of the
// array is written.
bool offsets_match(const int* counts, const int* offsets, int size, int room)
{
  for (int first = 0; first < size; first += tile_items)
  {
    int expected = 0;
    for (int i = first; i < size && i < first + tile_items; ++i)
    {
      if (offsets[i] != expected)
      {
        std::cerr << "offsets[" << i << "]: expected " << expected << '\n';
        return false;
      }
      expected += counts[i];
    }
  }
  for (int i = size; i < room; ++i)
  {
    if (offsets[i] != -1)
    {
      std::cerr << "offsets[" << i << "] was written\n";
      return false;
    }
  }
  return true;
}

int main()
{
  constexpr int size = 456;
  constexpr int room = 512;
  int* counts        = allocate(room);
  int* offsets       = allocate(room);
  if (!counts || !offsets)
  {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < room; ++i)
  {
    counts[i]  = i % 5;
    offsets[i] = -1;
  }

  // The last tile holds 200 counts, and it still takes a block.
  const int blocks = (size + tile_items - 1) / tile_items;
  offsets_kernel<<<blocks, 1>>>(counts, offsets, size);
  const bool ran   = check(cudaGetLastError()) && check(cudaDeviceSynchronize());
  const bool valid = ran && offsets_match(counts, offsets, size, room);
  if (valid)
  {
    const int* last = offsets + tile_items;
    std::cout << "PASS: " << blocks << " blocks, the last tile's offsets begin";
    for (int i = 0; i < 6; ++i)
    {
      std::cout << ' ' << last[i];
    }
    std::cout << '\n';
  }
  const bool freed = check(cudaFree(counts)) && check(cudaFree(offsets));
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
