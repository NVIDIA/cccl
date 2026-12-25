// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cub/detail/launcher/cuda_runtime.cuh>

#include <cuda/cmath>

#include <nv/target>

#include <cstddef>

// Helpers to test kernels launched with programmatic dependent launch (PDL). The kernels below trigger the next
// kernel's launch immediately and only write their output ~100 us later. A following kernel that touches global memory
// before its PDL grid dependency sync will therefore see stale data.

template <int ThreadsPerBlock, int ItemsPerThread, typename T>
__global__ void fill_pdl_kernel(T* data, size_t n, T value)
{
  // we trigger the next kernel's launch very soon and wait a bit for it to spin up before starting to write. this way
  // we try to expose the next kernel reading uninitialized data, if it contains a bug.
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();
  _CCCL_PDL_TRIGGER_NEXT_LAUNCH();
  NV_IF_TARGET(NV_PROVIDES_SM_70, __nanosleep(100'000);); // must be enough to cover the next kernel's launch overhead

  const int tile_size = ItemsPerThread * ThreadsPerBlock;
  const size_t offset = size_t{blockIdx.x} * tile_size;

  data += offset;
  n -= offset;

  for (int j = 0; j < ItemsPerThread; j++)
  {
    const int i = threadIdx.x + (j * ThreadsPerBlock);
    if (i < n)
    {
      data[i] = value;
    }
  }
}

// Fills data[0, n) with value on the default stream, launched with PDL.
template <typename T>
cudaError_t fill_pdl(T* data, size_t n, T value)
{
  constexpr auto threads_per_block = 256;
  constexpr auto items_per_thread  = 4;
  const auto blocks                = static_cast<unsigned>(::cuda::ceil_div(n, threads_per_block * items_per_thread));

  cuda::compute_capability cc{};
  if (const auto error = cub::detail::ptx_compute_cap(cc))
  {
    return error;
  }
  const bool use_pdl = cc >= cuda::compute_capability{9, 0};

  return cub::detail::TripleChevronFactory{}(
           blocks, threads_per_block, /* smem */ 0, /* stream */ nullptr, /* pdl */ use_pdl)
    .doit(fill_pdl_kernel<threads_per_block, items_per_thread, T>, data, n, value);
}
