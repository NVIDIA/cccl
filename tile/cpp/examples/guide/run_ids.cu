// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Number the runs of equal values in each tile, with two primitives.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>

#include <cuda_runtime.h>

namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;

__tile_global__ void run_ids_kernel(const int* labels, int* ids)
{
  auto labels_span = ct::tensor_span{labels, ct::shape<tile_items>{}};
  auto ids_span    = ct::tensor_span{ids, ct::shape<tile_items>{}};
  auto input       = ct::partition_view{labels_span, ct::shape<tile_items>{}};
  auto output      = ct::partition_view{ids_span, ct::shape<tile_items>{}};

  const auto tile_index = ct::bid().x;
  const auto values     = input.load(tile_index);
  const auto heads      = coop::discontinuity_flag_heads(values);
  const auto run_ids    = coop::inclusive_sum(heads);
  output.store(run_ids, tile_index);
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
  return check(cudaMallocManaged(&data, tile_items * sizeof(int))) ? data : nullptr;
}

int main()
{
  int* labels = allocate();
  int* ids    = allocate();
  if (!labels || !ids)
  {
    return EXIT_FAILURE;
  }
  // 64 runs of four equal labels: 7, 7, 7, 7, 8, 8, 8, 8, ...
  for (int i = 0; i < tile_items; ++i)
  {
    labels[i] = i / 4 + 7;
  }

  run_ids_kernel<<<1, 1>>>(labels, ids);
  bool valid = check(cudaGetLastError()) && check(cudaDeviceSynchronize());
  for (int i = 0; valid && i < tile_items; ++i)
  {
    if (ids[i] != i / 4 + 1)
    {
      std::cerr << "ids[" << i << "]: expected " << i / 4 + 1 << '\n';
      valid = false;
    }
  }
  if (valid)
  {
    std::cout << "PASS: run ids begin";
    for (int i = 0; i < 6; ++i)
    {
      std::cout << ' ' << ids[i];
    }
    std::cout << " and end at " << ids[tile_items - 1] << '\n';
  }
  const bool freed = check(cudaFree(labels)) && check(cudaFree(ids));
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
