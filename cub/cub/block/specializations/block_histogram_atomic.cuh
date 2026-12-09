// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

/**
 * @file
 * The cub::BlockHistogramAtomic class provides atomic-based methods for constructing block-wide
 * histograms from data samples partitioned across a CUDA thread block.
 */

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/util_namespace.cuh>

#include <cuda/__atomic_counter/atomic_counter.h>
#if !_CCCL_CUDA_COMPILER(CLANG)
#  include <cuda/__memory/address_space.h>
#endif // !_CCCL_CUDA_COMPILER(CLANG)
#include <cuda/std/__atomic/scopes.h>

CUB_NAMESPACE_BEGIN
namespace detail
{
/**
 * @brief The BlockHistogramAtomic class provides atomic-based methods for constructing block-wide
 *        histograms from data samples partitioned across a CUDA thread block.
 */
template <int Bins>
struct BlockHistogramAtomic
{
  /// Shared memory storage layout type
  struct TempStorage
  {};

  /// Constructor
  _CCCL_DEVICE_API _CCCL_FORCEINLINE BlockHistogramAtomic(TempStorage& temp_storage) {}

  /**
   * @brief Composite data onto an existing histogram
   *
   * @param[in] items
   *   Calling thread's input values to histogram
   *
   * @param[out] histogram
   *   Reference to shared/device-accessible memory histogram
   */
  template <typename T, typename CounterT, int ItemsPerThread>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Composite(const T (&items)[ItemsPerThread], CounterT histogram[Bins])
  {
    if constexpr (::cuda::__is_atomic_counter_type_v<CounterT>)
    {
      // Clang does not lower block-scoped atomics to shared-memory instructions
#if !_CCCL_CUDA_COMPILER(CLANG)
      if (::cuda::device::is_address_from(histogram, ::cuda::device::address_space::shared))
      {
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int i = 0; i < ItemsPerThread; ++i)
        {
          ::cuda::atomic_counter_ref<CounterT, ::cuda::thread_scope_block>{histogram[items[i]]}.fetch_add(1);
        }
        return;
      }
#endif // !_CCCL_CUDA_COMPILER(CLANG)

      // Global histograms need device scope
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        ::cuda::atomic_counter_ref{histogram[items[i]]}.fetch_add(1);
      }
    }
    else
    { // other counter types may provide atomicAdd through ADL
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        atomicAdd(histogram + items[i], 1); // NOLINT(cccl-avoid-adl)
      }
    }
  }
};
} // namespace detail

CUB_NAMESPACE_END
