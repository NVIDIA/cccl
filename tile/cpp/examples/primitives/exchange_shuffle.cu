// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Regroup a tile of 256 values for 128 threads, and put it back.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>

#include <cuda_runtime.h>

namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;
constexpr int threads    = 128;

// tile-exchange-kernel-begin
__tile_global__ void exchange_kernel(const int* source, int* results)
{
  auto source_span  = ct::tensor_span{source, ct::shape<tile_items>{}};
  auto results_span = ct::tensor_span{results, ct::shape<2 * tile_items>{}};
  auto input        = ct::partition_view{source_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{results_span, ct::shape<tile_items>{}};

  const coop::exchange_policy<128> width{};
  const auto values   = input.load(0);
  const auto blocked  = coop::exchange_striped_to_blocked(values, width);
  const auto restored = coop::exchange_blocked_to_striped(blocked, width);
  output.store(blocked, 0);
  output.store(restored, 1);
}
// tile-exchange-kernel-end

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

int main()
{
  int* source  = allocate(tile_items);
  int* results = allocate(2 * tile_items);
  if (!source || !results)
  {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < tile_items; ++i)
  {
    source[i] = i;
  }

  exchange_kernel<<<1, 1>>>(source, results);
  bool valid = check(cudaGetLastError()) && check(cudaDeviceSynchronize());

  // Thread t of 128 holds the items at positions t and t + 128.
  const int* blocked  = results;
  const int* restored = results + tile_items;
  const int items     = tile_items / threads;
  for (int t = 0; valid && t < threads; ++t)
  {
    for (int j = 0; valid && j < items; ++j)
    {
      const int position = t * items + j;
      const bool moved   = blocked[position] == source[j * threads + t];
      if (!moved || restored[position] != source[position])
      {
        std::cerr << "position " << position << " is wrong\n";
        valid = false;
      }
    }
  }
  if (valid)
  {
    std::cout << "PASS: blocked begins";
    for (int i = 0; i < 6; ++i)
    {
      std::cout << ' ' << blocked[i];
    }
    std::cout << '\n';
  }
  const bool freed = check(cudaFree(source)) && check(cudaFree(results));
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
