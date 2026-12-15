// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! The fallback scan, which is only used when the shared memory required by the lookahead scan turns out to be
//! unavailable at runtime. It should never run in practice, so it favors small and simple code over performance, and it
//! needs no shared memory at all.
//!
//! The input is split into one chunk of consecutive items per thread, and scanned by three kernels in sequence:
//! 1. DeviceScanFallbackReduceKernel: each thread reduces its chunk
//! 2. DeviceScanFallbackPrefixKernel: a single thread scans the chunk aggregates
//! 3. DeviceScanFallbackScanKernel: each thread scans its chunk, seeded with the aggregate of all preceding chunks

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/null_type.cuh>
#include <cub/util_macro.cuh> // suppresses kernel visibility warnings
#include <cub/util_namespace.cuh>

#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cccl/cuda_capabilities.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::scan
{
//! The number of threads per thread block of the fallback scan kernels
inline constexpr int fallback_scan_block_threads = 128;

//! The index of the chunk of items, which the calling thread is responsible for
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint64_t fallback_scan_chunk() noexcept
{
  return (::cuda::std::uint64_t{blockIdx.x} * blockDim.x) + threadIdx.x;
}

//! @brief Reduces each chunk but the last one, whose aggregate nobody needs. The initial value, if there is one, is
//! part of the aggregate of the first chunk.
//!
//! @param[in] d_in Random-access iterator to the scan input
//! @param[out] d_chunk_aggregates Pointer to storage for one value per chunk
//! @param[in] scan_op Binary scan functor
//! @param[in] init_value Wrapped initial value of the scan (wrapping `cub::NullType` if there is none)
//! @param[in] num_items Total number of items to scan
//! @param[in] chunk_size Number of items per chunk
template <typename InputIteratorT,
          typename AccumT,
          typename ScanOpT,
          typename InitValueT,
          typename RealInitValueT = typename InitValueT::value_type>
__launch_bounds__(fallback_scan_block_threads) _CCCL_KERNEL_ATTRIBUTES void DeviceScanFallbackReduceKernel(
  const InputIteratorT d_in,
  AccumT* const d_chunk_aggregates,
  ScanOpT scan_op,
  [[maybe_unused]] const InitValueT init_value,
  const ::cuda::std::uint64_t num_items,
  const ::cuda::std::uint64_t chunk_size)
{
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();

  const auto chunk = _CUB::detail::scan::fallback_scan_chunk();
  const auto begin = chunk * chunk_size;
  const auto end   = begin + chunk_size;
  if (end >= num_items)
  {
    return;
  }

  AccumT aggregate = d_in[begin];
  if constexpr (!::cuda::std::is_same_v<RealInitValueT, NullType>)
  {
    if (chunk == 0)
    {
      aggregate = scan_op(static_cast<AccumT>(static_cast<RealInitValueT>(init_value)), aggregate);
    }
  }
  _CCCL_PRAGMA_NOUNROLL() // keep the kernel tiny
  for (auto i = begin + 1; i < end; ++i)
  {
    aggregate = scan_op(aggregate, d_in[i]);
  }
  d_chunk_aggregates[chunk] = aggregate;
}

//! @brief Scans the chunk aggregates in-place, using a single thread.
//!
//! @param[inout] d_chunk_aggregates Pointer to the chunk aggregates
//! @param[in] num_chunk_aggregates Number of chunk aggregates, at least one
//! @param[in] scan_op Binary scan functor
template <typename AccumT, typename ScanOpT>
__launch_bounds__(1) _CCCL_KERNEL_ATTRIBUTES void DeviceScanFallbackPrefixKernel(
  AccumT* const d_chunk_aggregates, const ::cuda::std::uint64_t num_chunk_aggregates, ScanOpT scan_op)
{
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();

  AccumT prefix = d_chunk_aggregates[0];
  _CCCL_PRAGMA_NOUNROLL() // keep the kernel tiny
  for (::cuda::std::uint64_t i = 1; i < num_chunk_aggregates; ++i)
  {
    prefix                = scan_op(prefix, d_chunk_aggregates[i]);
    d_chunk_aggregates[i] = prefix;
  }
}

//! @brief Scans each chunk, continuing from the aggregate of all preceding chunks.
//!
//! @param[in] d_in Random-access iterator to the scan input
//! @param[out] d_out Random-access iterator to the scan output
//! @param[in] d_chunk_prefixes Pointer to the scanned chunk aggregates
//! @param[in] scan_op Binary scan functor
//! @param[in] init_value Wrapped initial value of the scan (wrapping `cub::NullType` if there is none)
//! @param[in] num_items Total number of items to scan
//! @param[in] chunk_size Number of items per chunk
template <typename InputIteratorT,
          typename OutputIteratorT,
          typename AccumT,
          typename ScanOpT,
          typename InitValueT,
          bool ForceInclusive,
          typename RealInitValueT = typename InitValueT::value_type>
__launch_bounds__(fallback_scan_block_threads) _CCCL_KERNEL_ATTRIBUTES void DeviceScanFallbackScanKernel(
  const InputIteratorT d_in,
  const OutputIteratorT d_out,
  const AccumT* const d_chunk_prefixes,
  ScanOpT scan_op,
  [[maybe_unused]] const InitValueT init_value,
  const ::cuda::std::uint64_t num_items,
  const ::cuda::std::uint64_t chunk_size)
{
  constexpr bool has_init     = !::cuda::std::is_same_v<RealInitValueT, NullType>;
  constexpr bool is_inclusive = ForceInclusive || !has_init;

  _CCCL_PDL_GRID_DEPENDENCY_SYNC();

  const auto chunk = _CUB::detail::scan::fallback_scan_chunk();
  auto begin       = chunk * chunk_size;
  const auto end   = (::cuda::std::min) (num_items, begin + chunk_size);
  if (begin >= num_items)
  {
    return;
  }

  // the first chunk has no preceding chunk to continue from
  AccumT prefix = [&]() -> AccumT {
    if (chunk > 0)
    {
      return d_chunk_prefixes[chunk - 1];
    }
    if constexpr (has_init)
    {
      return static_cast<RealInitValueT>(init_value);
    }
    else
    {
      // without an initial value, the scan is inclusive and starts from the first item
      const AccumT first = d_in[0];
      d_out[0]           = first;
      ++begin;
      return first;
    }
  }();

  _CCCL_PRAGMA_NOUNROLL() // keep the kernel tiny
  for (auto i = begin; i < end; ++i)
  {
    // the input has to be read before the output is written, since the scan may run in-place
    AccumT inclusive = scan_op(prefix, d_in[i]);
    if constexpr (is_inclusive)
    {
      d_out[i] = inclusive;
    }
    else
    {
      d_out[i] = prefix;
    }
    prefix = inclusive;
  }
}
} // namespace detail::scan

CUB_NAMESPACE_END
