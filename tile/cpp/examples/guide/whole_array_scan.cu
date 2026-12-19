// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Turn 1024 counts into offsets that run through the whole array: sum each
// tile, then scan each tile from the total of the tiles before it.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>

#include <cuda_runtime.h>

// tile-whole-array-kernels-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;
constexpr int tile_count = 4;
constexpr int size       = tile_count * tile_items;

__tile_global__ void totals_kernel(const int* counts, int* totals)
{
  auto counts_span = ct::tensor_span{counts, ct::shape<size>{}};
  auto totals_span = ct::tensor_span{totals, ct::shape<tile_count>{}};
  auto input       = ct::partition_view{counts_span, ct::shape<tile_items>{}};
  auto output      = ct::partition_view{totals_span, ct::shape<1>{}};

  const auto tile_index = ct::bid().x;
  const auto values     = input.load(tile_index);
  output.store(coop::sum<0>(values), tile_index);
}

__tile_global__ void offsets_kernel(const int* counts, const int* starts, int* offsets)
{
  auto counts_span  = ct::tensor_span{counts, ct::shape<size>{}};
  auto starts_span  = ct::tensor_span{starts, ct::shape<tile_count>{}};
  auto offsets_span = ct::tensor_span{offsets, ct::shape<size>{}};
  auto input        = ct::partition_view{counts_span, ct::shape<tile_items>{}};
  auto first        = ct::partition_view{starts_span, ct::shape<1>{}};
  auto output       = ct::partition_view{offsets_span, ct::shape<tile_items>{}};

  const auto tile_index = ct::bid().x;
  const auto values     = input.load(tile_index);
  const auto start      = first.load(tile_index);
  output.store(coop::exclusive_sum(values, start), tile_index);
}
// tile-whole-array-kernels-end

bool check(cudaError_t status)
{
  if (status != cudaSuccess)
  {
    std::cerr << cudaGetErrorString(status) << '\n';
    return false;
  }
  return true;
}

// Wait for the kernel, so that the host can read what it stored.
bool launched()
{
  return check(cudaGetLastError()) && check(cudaDeviceSynchronize());
}

int* allocate(int items)
{
  int* data = nullptr;
  return check(cudaMallocManaged(&data, items * sizeof(int))) ? data : nullptr;
}

// One scan of the whole array, which no tile boundary interrupts.
bool offsets_match(const int* counts, const int* offsets)
{
  int expected = 0;
  for (int i = 0; i < size; ++i)
  {
    if (offsets[i] != expected)
    {
      std::cerr << "offsets[" << i << "]: expected " << expected << '\n';
      return false;
    }
    expected += counts[i];
  }
  return true;
}

int main()
{
  int* counts  = allocate(size);
  int* totals  = allocate(tile_count);
  int* starts  = allocate(tile_count);
  int* offsets = allocate(size);
  if (!counts || !totals || !starts || !offsets)
  {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < size; ++i)
  {
    counts[i] = i % 5;
  }

  // tile-whole-array-launches-begin
  totals_kernel<<<tile_count, 1>>>(counts, totals);
  bool valid = launched();
  // Where each tile starts: the exclusive sum of the totals.
  int sum = 0;
  for (int tile = 0; valid && tile < tile_count; ++tile)
  {
    starts[tile] = sum;
    sum += totals[tile];
  }
  if (valid)
  {
    offsets_kernel<<<tile_count, 1>>>(counts, starts, offsets);
    valid = launched();
  }
  // tile-whole-array-launches-end

  valid = valid && offsets_match(counts, offsets);
  if (valid)
  {
    std::cout << "PASS: tiles start at";
    for (int tile = 0; tile < tile_count; ++tile)
    {
      std::cout << ' ' << starts[tile];
    }
    std::cout << ", the second tile's offsets begin";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << offsets[tile_items + i];
    }
    std::cout << '\n';
  }
  bool freed = check(cudaFree(counts)) && check(cudaFree(totals));
  freed      = check(cudaFree(starts)) && check(cudaFree(offsets)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
