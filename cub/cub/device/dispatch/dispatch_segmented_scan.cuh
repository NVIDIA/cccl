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

#include <cub/detail/choose_offset.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/logging.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/segmented_params.cuh>
#include <cub/detail/sync_stream.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/kernels/kernel_segmented_scan.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_scan.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_macro.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__algorithm/clamp.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__tuple_dir/get.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_empty.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/cmp.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_scan
{
enum class worker
{
  block
};

template <typename PolicySelector,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename BeginOffsetIteratorInputT,
          typename EndOffsetIteratorInputT,
          typename BeginOffsetIteratorOutputT,
          typename OffsetT,
          typename ScanOpT,
          typename InitValueT,
          typename AccumT,
          ForceInclusive EnforceInclusive>
struct device_segmented_scan_kernel_source
{
  static_assert(::cuda::std::is_empty_v<PolicySelector>);

  CUB_DEFINE_KERNEL_GETTER(
    segmented_scan_kernel,
    device_segmented_scan_kernel<
      PolicySelector,
      InputIteratorT,
      OutputIteratorT,
      BeginOffsetIteratorInputT,
      EndOffsetIteratorInputT,
      BeginOffsetIteratorOutputT,
      OffsetT,
      ScanOpT,
      InitValueT,
      AccumT,
      EnforceInclusive == ForceInclusive::Yes>);
};

template <typename PolicySelector,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename OffsetT,
          typename ScanOpT,
          typename InitValueT,
          typename AccumT,
          ForceInclusive EnforceInclusive>
struct device_fixed_size_segmented_scan_kernel_source
{
  static_assert(::cuda::std::is_empty_v<PolicySelector>);

  CUB_DEFINE_KERNEL_GETTER(
    fixed_size_segmented_scan_kernel,
    device_fixed_size_segmented_scan_kernel<
      PolicySelector,
      InputIteratorT,
      OutputIteratorT,
      OffsetT,
      ScanOpT,
      InitValueT,
      AccumT,
      EnforceInclusive == ForceInclusive::Yes>);
};

// The fixed-size kernel uses 32-bit offsets, unless the type or static bounds of the segment size allow values beyond
// INT_MAX
template <typename SegmentSizeT>
using fixed_size_offset_t = ::cuda::std::conditional_t<
  ::cuda::std::cmp_less_equal(+params::__validate_uniform_integral_param<SegmentSizeT>::args_traits::highest,
                              (::cuda::std::numeric_limits<int>::max)()),
  int,
  ::cuda::std::int64_t>;

// Returns the host-known segment size, or -1 if it does not fit into OffsetT
template <typename OffsetT, typename SegmentSizeT>
_CCCL_API OffsetT host_segment_size(SegmentSizeT segment_size)
{
  using validation = params::__validate_uniform_integral_param<SegmentSizeT>;
  static_assert(!validation::args_traits::is_deferred,
                "cub::DeviceSegmentedScan: a fixed segment size must be known on the host, so cuda::args::deferred "
                "is not supported.");
  if constexpr (validation::all_ok && !validation::args_traits::is_deferred)
  {
    // Unary plus promotes character types, which in_range does not accept
    const auto size = +_CUB::detail::params::get_param(segment_size, 0);
    return ::cuda::std::in_range<OffsetT>(size) ? static_cast<OffsetT>(size) : OffsetT{-1};
  }
  else
  {
    return OffsetT{-1};
  }
}

template <typename ScanOpT, typename InitValueT, typename InputValueT>
using deduced_accum_t = ::cuda::std::__accumulator_t<
  ScanOpT,
  InputValueT,
  ::cuda::std::conditional_t<::cuda::std::is_same_v<InitValueT, NullType>, InputValueT, typename InitValueT::value_type>>;

template <
  ForceInclusive EnforceInclusive = ForceInclusive::No,
  typename InputIteratorT,
  typename OutputIteratorT,
  typename BeginOffsetIteratorInputT,
  typename EndOffsetIteratorInputT,
  typename BeginOffsetIteratorOutputT,
  typename ScanOpT,
  typename InitValueT,
  typename AccumT = deduced_accum_t<ScanOpT, InitValueT, it_value_t<InputIteratorT>>,
  typename OffsetT =
    common_iterator_value_t<BeginOffsetIteratorInputT, EndOffsetIteratorInputT, BeginOffsetIteratorOutputT>,
  typename PolicySelector = policy_selector_from_types<AccumT>,
  typename KernelSource   = device_segmented_scan_kernel_source<
    PolicySelector,
    InputIteratorT,
    OutputIteratorT,
    BeginOffsetIteratorInputT,
    EndOffsetIteratorInputT,
    BeginOffsetIteratorOutputT,
    OffsetT,
    ScanOpT,
    InitValueT,
    AccumT,
    EnforceInclusive>,
  typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
#if _CCCL_HAS_CONCEPTS()
  requires segmented_scan_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE auto dispatch(
  void* d_temp_storage,
  size_t& temp_storage_bytes,
  InputIteratorT d_in,
  OutputIteratorT d_out,
  ::cuda::std::int64_t num_segments,
  BeginOffsetIteratorInputT input_begin_offsets,
  EndOffsetIteratorInputT input_end_offsets,
  BeginOffsetIteratorOutputT output_begin_offsets,
  ScanOpT scan_op,
  InitValueT init_value,
  int num_segments_per_worker,
  worker worker_choice,
  cudaStream_t stream,
  PolicySelector policy_selector         = {},
  KernelSource kernel_source             = {},
  KernelLauncherFactory launcher_factory = {})
{
  static_assert(::cuda::std::is_integral_v<OffsetT> && sizeof(OffsetT) >= 4 && sizeof(OffsetT) <= 8,
                "dispatch_segmented_scan only supports integral offset types of 4- or 8-bytes");

  if (num_segments <= 0)
  {
    return (num_segments == 0) ? cudaSuccess : cudaErrorUnknown;
  }

  ::cuda::compute_capability cc{};
  if (const auto error = CubDebug(launcher_factory.PtxComputeCap(cc)))
  {
    return error;
  }

  const SegmentedScanPolicy active_policy = policy_selector(cc);

  _CUB::detail::log_dispatch("DeviceSegmentedScan", cc, active_policy);

  if (d_temp_storage == nullptr)
  {
    temp_storage_bytes = 1;
    return cudaSuccess;
  }

  _CCCL_ASSERT((active_policy.block.load_modifier != CacheLoadModifier::LOAD_LDG),
               "The memory consistency model does not apply to texture accesses");

  _CCCL_ASSERT(num_segments_per_worker > 0, "Number of segments per worker parameter must be positive");

  const auto [workers_per_block, block_size, normalized_spw] =
    [&](worker selector) -> ::cuda::std::tuple<int, int, int> {
    switch (selector)
    {
      case worker::block: {
        constexpr int workers_per_block = 1;
        const auto max_segments         = active_policy.block.max_segments;
        const auto threads_per_block    = active_policy.block.threads_per_block;
        _CCCL_ASSERT(active_policy.block.threads_per_block > 0, "Policy value for threads_per_block is not positive");
        _CCCL_ASSERT(active_policy.block.items_per_thread > 0, "Policy value for items_per_thread is not positive");
        _CCCL_ASSERT(max_segments > 0, "Policy value for max segments is not positive");
        _CCCL_ASSERT(num_segments_per_worker <= max_segments, "Number of segments per block exceeds maximum value");
        return {workers_per_block, threads_per_block, (::cuda::std::min) (num_segments_per_worker, max_segments)};
      }
      default:
        _CCCL_UNREACHABLE();
    }
    _CCCL_UNREACHABLE();
  }(worker_choice);

  // Clamp to produce a positive integer
  num_segments_per_worker = (::cuda::std::max) (normalized_spw, 1);

  const auto segments_per_block = num_segments_per_worker * workers_per_block;
  _CCCL_ASSERT(segments_per_block > 0, "Number of segments to be processed by block must be positive");

  static constexpr auto int32_max                       = (::cuda::std::numeric_limits<::cuda::std::int32_t>::max)();
  static constexpr auto max_num_segments_per_invocation = static_cast<::cuda::std::int64_t>(int32_max);

  const ::cuda::std::int64_t num_invocations = ::cuda::ceil_div(num_segments, max_num_segments_per_invocation);

  for (::cuda::std::int64_t invocation_index = 0; invocation_index < num_invocations; invocation_index++)
  {
    const auto current_seg_offset          = invocation_index * max_num_segments_per_invocation;
    const auto next_seg_offset             = current_seg_offset + max_num_segments_per_invocation;
    const auto num_segments_per_invocation = (::cuda::std::min) (next_seg_offset, num_segments) - current_seg_offset;

    _CCCL_ASSERT(num_segments_per_invocation <= max_num_segments_per_invocation,
                 "data loss during narrowing: num_segments_per_invocation exceeds int32_t range");

    const auto grid_size = ::cuda::ceil_div(static_cast<int>(num_segments_per_invocation), segments_per_block);

    auto launcher = launcher_factory(grid_size, block_size, 0, stream);

    // Cast is safe, since OffsetT is integral with sizeof(OffsetT) >= 4, and num_segments_per_invocation
    // fits in int32_t by construction
    const auto segment_count = static_cast<OffsetT>(num_segments_per_invocation);

    switch (worker_choice)
    {
      case worker::block:
        if (const auto error = CubDebug(launcher.doit(
              kernel_source.segmented_scan_kernel(),
              d_in,
              d_out,
              input_begin_offsets,
              input_end_offsets,
              output_begin_offsets,
              segment_count,
              scan_op,
              init_value,
              num_segments_per_worker));
            cudaSuccess != error)
        {
          return error;
        };
        break;
      default:
        _CCCL_UNREACHABLE();
    }

    if (const auto error = CubDebug(::cudaPeekAtLastError()); cudaSuccess != error)
    {
      return error;
    }

    if (invocation_index + 1 < num_invocations)
    {
      input_begin_offsets += num_segments_per_invocation;
      input_end_offsets += num_segments_per_invocation;
      output_begin_offsets += num_segments_per_invocation;
    }

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)); cudaSuccess != error)
    {
      return error;
    }
  }

  return cudaSuccess;
}

// Segment i occupies [i * segment_size, (i + 1) * segment_size) in both input and output
_CCCL_EXEC_CHECK_DISABLE
template <ForceInclusive EnforceInclusive = ForceInclusive::No,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename SegmentSizeT,
          typename ScanOpT,
          typename InitValueT,
          typename AccumT         = deduced_accum_t<ScanOpT, InitValueT, it_value_t<InputIteratorT>>,
          typename OffsetT        = fixed_size_offset_t<SegmentSizeT>,
          typename PolicySelector = policy_selector_from_types<AccumT>,
          typename KernelSource   = device_fixed_size_segmented_scan_kernel_source<
            PolicySelector,
            InputIteratorT,
            OutputIteratorT,
            OffsetT,
            ScanOpT,
            InitValueT,
            AccumT,
            EnforceInclusive>,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
#if _CCCL_HAS_CONCEPTS()
  requires segmented_scan_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
_CCCL_API _CCCL_FORCEINLINE cudaError_t dispatch_fixed_size(
  void* d_temp_storage,
  size_t& temp_storage_bytes,
  InputIteratorT d_in,
  OutputIteratorT d_out,
  ::cuda::std::int64_t num_segments,
  SegmentSizeT segment_size_arg,
  ScanOpT scan_op,
  InitValueT init_value,
  cudaStream_t stream,
  PolicySelector policy_selector         = {},
  KernelSource kernel_source             = {},
  KernelLauncherFactory launcher_factory = {})
{
  static constexpr auto int64_max = (::cuda::std::numeric_limits<::cuda::std::int64_t>::max)();
  const OffsetT segment_size      = _CUB::detail::segmented_scan::host_segment_size<OffsetT>(segment_size_arg);

  // The total number of items is used to advance d_in and d_out, so it must fit into int64_t
  if (num_segments < 0 || segment_size < 0 || (segment_size > 0 && num_segments > int64_max / segment_size))
  {
    return cudaErrorInvalidValue;
  }

  if (d_temp_storage == nullptr)
  {
    temp_storage_bytes = 1;
    return cudaSuccess;
  }

  if (num_segments == 0 || segment_size == 0)
  {
    return cudaSuccess;
  }

  ::cuda::compute_capability cc{};
  if (const auto error = CubDebug(launcher_factory.PtxComputeCap(cc)))
  {
    return error;
  }

  const SegmentedScanPolicy active_policy = policy_selector(cc);

  _CUB::detail::log_dispatch("DeviceSegmentedScan (fixed size)", cc, active_policy);

  _CCCL_ASSERT((active_policy.block.load_modifier != CacheLoadModifier::LOAD_LDG),
               "The memory consistency model does not apply to texture accesses");
  _CCCL_ASSERT(active_policy.block.max_segments > 0, "Policy value for max segments is not positive");

  // Group as many whole segments per block as fit into one tile
  const int tile_items         = active_policy.block.threads_per_block * active_policy.block.items_per_thread;
  const int segments_per_block = static_cast<int>(
    ::cuda::std::clamp(tile_items / segment_size, OffsetT{1}, static_cast<OffsetT>(active_policy.block.max_segments)));

  static constexpr auto max_num_segments_per_invocation =
    static_cast<::cuda::std::int64_t>((::cuda::std::numeric_limits<::cuda::std::int32_t>::max)());

  for (::cuda::std::int64_t first_segment = 0; first_segment < num_segments;
       first_segment += max_num_segments_per_invocation)
  {
    const auto num_segments_per_invocation =
      static_cast<int>((::cuda::std::min) (num_segments - first_segment, max_num_segments_per_invocation));
    const auto first_item = first_segment * segment_size;
    const int grid_size   = ::cuda::ceil_div(num_segments_per_invocation, segments_per_block);

    if (const auto error = CubDebug(
          launcher_factory(grid_size, active_policy.block.threads_per_block, 0, stream)
            .doit(kernel_source.fixed_size_segmented_scan_kernel(),
                  d_in + first_item,
                  d_out + first_item,
                  num_segments_per_invocation,
                  segment_size,
                  scan_op,
                  init_value,
                  segments_per_block));
        cudaSuccess != error)
    {
      return error;
    }

    if (const auto error = CubDebug(cudaPeekAtLastError()); cudaSuccess != error)
    {
      return error;
    }

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)); cudaSuccess != error)
    {
      return error;
    }
  }

  return cudaSuccess;
}
} // namespace detail::segmented_scan

CUB_NAMESPACE_END
