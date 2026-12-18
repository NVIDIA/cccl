//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/** @file
 * @brief Widely used artifacts used by most of the library (subset that is compatible with nvrtc)
 */

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/type_traits>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>

#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/hash.cuh>

#include <unordered_map>
#include <utility>

#include <cuda.h>

namespace cuda::experimental::stf::reserved
{
struct compute_occupancy_result
{
  int min_grid_size;
  int block_size;
};

template <typename Kernel>
compute_occupancy_result compute_occupancy(Kernel&& f, size_t dynamicSMemSize = 0, int blockSizeLimit = 0)
{
  using key_t = ::std::pair<size_t /*dynamicSMemSize*/, int /*blockSizeLimit*/>;
  // Concurrent launches query occupancy before taking the graph lock. Keep each submitting thread's cache private.
  static thread_local ::std::unordered_map<key_t, compute_occupancy_result, ::cuda::experimental::stf::hash<key_t>>
    occupancy_cache;
  const auto key = ::std::make_pair(dynamicSMemSize, blockSizeLimit);

  if (auto i = occupancy_cache.find(key); i != occupancy_cache.end())
  {
    // Cache hit
    return i->second;
  }
  // Miss. Compute into a local first so a thrown cuda_try does not leave
  // a default-initialized entry behind in the cache.
  compute_occupancy_result result{};
  if constexpr (::cuda::std::is_same_v<::cuda::std::decay_t<Kernel>, CUfunction>)
  {
    cuda_try(cuOccupancyMaxPotentialBlockSize(
      &result.min_grid_size, &result.block_size, f, nullptr, dynamicSMemSize, blockSizeLimit));
  }
  else
  {
    cuda_try(cudaOccupancyMaxPotentialBlockSize(
      &result.min_grid_size, &result.block_size, f, dynamicSMemSize, blockSizeLimit));
  }
  occupancy_cache[key] = result;
  return result;
}

struct cuda_kernel_limits_result
{
  int min_grid_size;
  int max_block_size;
  int block_size_limit;
};

/**
 * This method computes the block and grid sizes to optimize thread occupancy.
 *
 * If cooperative kernels are needed, the grid size is capped to the number of
 * blocks
 *
 * - min_grid_size and max_block_size are the grid and block sizes to
 *   _optimize_ occupancy
 * - block_size_limit is the absolute maximum of threads in a block due to
 *   resource constraints
 */
template <typename Fun>
cuda_kernel_limits_result compute_kernel_limits(const Fun&& f, size_t shared_mem_bytes, bool cooperative)
{
  static_assert(::cuda::std::is_function<typename ::cuda::std::remove_pointer<Fun>::type>::value,
                "Template parameter Fun must be a pointer to a function type.");

  cuda_kernel_limits_result res{};

  auto occupancy_res = compute_occupancy(f, shared_mem_bytes);
  res.min_grid_size  = occupancy_res.min_grid_size;

  if (cooperative)
  {
    // For cooperative kernels, the number of blocks is limited. We compute the number of SM on device 0 and assume
    // we have a homogeneous machine.
    static const int sm_count = cuda_try<cudaDeviceGetAttribute>(cudaDevAttrMultiProcessorCount, 0);

    // TODO there could be more than 1 block per SM, but we do not know the actual block sizes for now ...
    res.min_grid_size = (::cuda::std::min) (res.min_grid_size, sm_count);
  }

  res.max_block_size = occupancy_res.block_size;

  /* Compute the maximum block size (not the optimal size).
   * cudaFuncGetAttributes is an overload set (cuda_runtime.h templated wrapper),
   * so it keeps the runtime-status cuda_try form. */
  cudaFuncAttributes attrs{};
  cuda_try(cudaFuncGetAttributes(&attrs, f));
  res.block_size_limit = attrs.maxThreadsPerBlock;

  return res;
}
} // namespace cuda::experimental::stf::reserved
