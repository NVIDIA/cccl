// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/policy_selector_concept.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/round_up.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__host_stdlib/iosfwd>

#if _CCCL_HAS_CONCEPTS()
#  include <cub/util_device.cuh>
#endif // _CCCL_HAS_CONCEPTS()

CUB_NAMESPACE_BEGIN

//! The policy for block-level kernels in @ref DeviceSegmentedScan.
struct SegmentedScanBlockPolicy
{
  int threads_per_block; //!< Number of threads in a CUDA block
  int items_per_thread; //!< Number of items processed per thread
  BlockLoadAlgorithm load_algorithm; //!< The @ref BlockLoadAlgorithm used for loading items from global memory
  CacheLoadModifier load_modifier; //!< The @ref CacheLoadModifier used for loading items from global memory
  BlockStoreAlgorithm store_algorithm; //!< The @ref BlockStoreAlgorithm used for storing items to global memory
  BlockScanAlgorithm scan_algorithm; //!< The @ref BlockScanAlgorithm used for block scanning
  int max_segments; //!< Maximum number of segments processed per block

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const SegmentedScanBlockPolicy& lhs, const SegmentedScanBlockPolicy& rhs) noexcept
  {
    return lhs.threads_per_block == rhs.threads_per_block && lhs.items_per_thread == rhs.items_per_thread
        && lhs.load_algorithm == rhs.load_algorithm && lhs.load_modifier == rhs.load_modifier
        && lhs.store_algorithm == rhs.store_algorithm && lhs.scan_algorithm == rhs.scan_algorithm
        && lhs.max_segments == rhs.max_segments;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const SegmentedScanBlockPolicy& lhs, const SegmentedScanBlockPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const SegmentedScanBlockPolicy& policy)
  {
    return os
        << "SegmentedScanBlockPolicy { .threads_per_block = " << policy.threads_per_block
        << ", .items_per_thread = " << policy.items_per_thread << ", .load_algorithm = " << policy.load_algorithm
        << ", .load_modifier = " << policy.load_modifier << ", .store_algorithm = " << policy.store_algorithm
        << ", .scan_algorithm = " << policy.scan_algorithm << ", .max_segments_per_block = " << policy.max_segments
        << " }";
  }
#endif // _CCCL_HOSTED()
};

//! The tuning policy for all algorithms in @ref DeviceSegmentedScan.
struct SegmentedScanPolicy
{
  SegmentedScanBlockPolicy block; //!< Policy for the block-level segmented scan kernel

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const SegmentedScanPolicy& lhs, const SegmentedScanPolicy& rhs) noexcept
  {
    return lhs.block == rhs.block;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const SegmentedScanPolicy& lhs, const SegmentedScanPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const SegmentedScanPolicy& policy)
  {
    return os << "SegmentedScanPolicy { .block = " << policy.block << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail::segmented_scan
{
#if _CCCL_HAS_CONCEPTS()
template <typename T>
concept segmented_scan_policy_selector = policy_selector<T, SegmentedScanPolicy>;
#endif // _CCCL_HAS_CONCEPTS()

struct policy_selector
{
  // size and alignment of accumulator type, that would be used by non-segmented scan
  int accum_size;
  int accum_align;

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const
    -> SegmentedScanPolicy
  {
    // only SM90+ was retuned, older architectures keep their policy
    const bool retuned = cc >= ::cuda::compute_capability{9, 0};

    // tuned with cub/benchmarks/bench/segmented_scan/sum.cu on H100 and RTX PRO 6000 for 1, 2 and 4-byte values.
    // The device algorithm scans one segment per block, which does not need the segment flags of the multi-segment
    // agent. trp_1.ld_0.ipt_7.tpb_128.spb_1 is faster than spb_512 in every benchmarked workload.
    constexpr int nominal_threads_per_block = 128;
    const int nominal_items_per_thread      = retuned ? 7 : 9;
    const int max_segments_per_block        = retuned ? 1 : 512;

    _CCCL_ASSERT(accum_size > 0, "Accumulator size must be positive");
    _CCCL_ASSERT(accum_align > 0, "Accumulator alignment must be positive");
    _CCCL_ASSERT((accum_size % accum_align) == 0, "Size and alignment are not consistent");

    // multi-segment block- granularity agents use tuple<AccumT, bool>, single segment use AccumT
    // deduce its size here.
    const int augmented_size_block =
      ::cuda::round_up(accum_size + ((max_segments_per_block == 1) ? 0 : 1), accum_align);

    // tuned with cub/benchmarks/bench/segmented_scan/custom.cu and sum.cu on H100 and GB200, for int8, int16 and
    // complex32 values. Smaller blocks give more blocks per SM, which pays off for short segments.
    // 1 byte: trp_1.ld_0.ipt_24.tpb_96.spb_1, 2 bytes: trp_1.ld_0.ipt_12.tpb_128.spb_1,
    // 8 bytes: trp_1.ld_0.ipt_3.tpb_96.spb_1, and trp_1.ld_0.ipt_4.tpb_96.spb_1 on RTX PRO 6000 (SM120), where 3 items
    // are up to 3.5% slower than before for long segments
    const auto block_scaled =
      (retuned && accum_size == 1)   ? _CUB::detail::scaling_result{24, 96}
      : (retuned && accum_size == 2) ? _CUB::detail::scaling_result{12, 128}
      : (retuned && accum_size == 8)
        ? _CUB::detail::scaling_result{(cc >= ::cuda::compute_capability{12, 0}) ? 4 : 3, 96}
        : _CUB::detail::scale_mem_bound(nominal_threads_per_block, nominal_items_per_thread, augmented_size_block);

    const bool large_values = augmented_size_block > 128;
    const auto scan_transposed_blockload =
      large_values ? BLOCK_LOAD_WARP_TRANSPOSE_TIMESLICED : BLOCK_LOAD_WARP_TRANSPOSE;
    const auto scan_transposed_blockstore =
      large_values ? BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED : BLOCK_STORE_WARP_TRANSPOSE;

    return SegmentedScanPolicy{SegmentedScanBlockPolicy{
      block_scaled.threads_per_block,
      block_scaled.items_per_thread,
      scan_transposed_blockload,
      LOAD_DEFAULT,
      scan_transposed_blockstore,
      BLOCK_SCAN_WARP_SCANS,
      max_segments_per_block}};
  }
};

#if _CCCL_HAS_CONCEPTS()
static_assert(segmented_scan_policy_selector<policy_selector>);
#endif // _CCCL_HAS_CONCEPTS()

// stateless version which can be passed to kernels
template <typename AccumT>
struct policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const
    -> SegmentedScanPolicy
  {
    constexpr auto accum_size  = static_cast<int>(sizeof(AccumT));
    constexpr auto accum_align = static_cast<int>(alignof(AccumT));
    return policy_selector{accum_size, accum_align}(cc);
  }
};
} // namespace detail::segmented_scan

CUB_NAMESPACE_END
