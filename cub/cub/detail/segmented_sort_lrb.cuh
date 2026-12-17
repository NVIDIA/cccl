// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Sorting-kernel contract: compose capacity bounds and configurations for partitioning and sorting.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/cc_dispatch.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__utility/cmp.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/array>
#include <cuda/std/tuple>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_sort_lrb
{
// Ordered capacity bounds supplied by sorting kernels; partition finds the smallest fitting bin.
template <int... Bounds>
struct capacity_list
{
  static constexpr int size = sizeof...(Bounds);
  static constexpr ::cuda::std::array<int, size> bounds{{Bounds...}};

  // Require nonempty, positive, strictly increasing bounds for binary-search routing.
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr bool valid() noexcept
  {
    for (int i = 0; i < size; ++i)
    {
      if (bounds[i] <= 0 || (i && bounds[i - 1] >= bounds[i]))
      {
        return false;
      }
    }
    return size > 0;
  }
  static_assert(valid(), "capacities must be positive and strictly increasing");

  // Find the smallest capacity covering length; size denotes the implicit overflow bin.
  // Offset is any signed or unsigned integer type.
  template <int Begin = 0, int End = size, typename Offset>
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr int first_fit([[maybe_unused]] Offset length) noexcept
  {
    if constexpr (Begin == End)
    {
      return Begin;
    }
    else
    {
      constexpr int mid = Begin + ((End - Begin) / 2);
      return ::cuda::std::cmp_less_equal(length, bounds[mid])
             ? first_fit<Begin, mid>(length)
             : first_fit<mid + 1, End>(length);
    }
  }
};

// Fixed layout of the tiny-segment walk: one warp per block, with each thread visiting segments_per_thread segments.
// Lengths 2 to inline_cutoff - 1 are sorted by logical warps of up to max_threads_per_segment threads.
// These values are not tuning parameters. The cutoff bounds the ID buffers and is the first capacity bound, and
// the tiny sorter provides storage for logical warps of exactly 1, 2, and 4 threads.
struct tiny_walk_constants
{
  static constexpr int threads_per_block       = 32;
  static constexpr int segments_per_thread     = 4;
  static constexpr int items_per_thread        = 9;
  static constexpr int max_threads_per_segment = 4;
  // Exclusive: the walk sorts shorter segments; this length and longer go to capacity bins.
  static constexpr int inline_cutoff = max_threads_per_segment * items_per_thread;
};

// Flatten kernel capacities in launch order, preserving each kernel's bin order.
template <typename... Lists>
struct concatenate_capacities;
template <typename List>
struct concatenate_capacities<List>
{
  using type _CCCL_NODEBUG = List;
};
template <int... Left, int... Right, typename... Rest>
struct concatenate_capacities<capacity_list<Left...>, capacity_list<Right...>, Rest...>
    : concatenate_capacities<capacity_list<Left..., Right...>, Rest...>
{};

// Encode one bin's configuration in a type for compile-time mapping.
// group_merge_expansion::shape_for_bin<Bin> supplies this type to the lookup below.
template <int Threads, int ItemsPerThread>
struct bin_shape
{
  static constexpr int threads_per_segment = Threads;
  static constexpr int items_per_thread    = ItemsPerThread;
};

// Configuration values returned by lookup_bin_config to sort_kernel for work packing
// and passed to the GroupMerge worker. Also used during compile-time capacity expansion.
struct bin_config
{
  int threads_per_segment;
  int items_per_thread;
};

// An expansion enumerates a sorter's bins: capacities and a shape_for_bin<Bin> type.
// The runtime local bin selects a leaf whose configuration is known at compile time.
template <typename Expansion, int Begin = 0, int End = Expansion::capacities::size>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bin_config lookup_bin_config(int bin_idx) noexcept
{
  static_assert(Begin < End);
  if constexpr (End - Begin == 1)
  {
    using shape = typename Expansion::template shape_for_bin<Begin>;
    return {shape::threads_per_segment, shape::items_per_thread};
  }
  else
  {
    constexpr int mid = Begin + ((End - Begin) / 2);
    return bin_idx < mid ? _CUB::detail::segmented_sort_lrb::lookup_bin_config<Expansion, Begin, mid>(bin_idx)
                         : _CUB::detail::segmented_sort_lrb::lookup_bin_config<Expansion, mid, End>(bin_idx);
  }
}

// Describe a sorting launch without fixing its architecture-selected tuning in the type.
template <template <typename> class Implementation, typename PolicySelector>
struct sort_kernel_t
{
  using policy_selector = PolicySelector;
  template <typename PolicyGetter>
  using selected_policy_getter = typename PolicySelector::template getter<PolicyGetter>;
  template <typename PolicyGetter>
  using implementation_t = Implementation<PolicyGetter>;
  template <typename PolicyGetter>
  using expansion_t = typename implementation_t<PolicyGetter>::expansion;
  template <typename PolicyGetter>
  using capacities_t = typename expansion_t<PolicyGetter>::capacities;
};

// Compose an ordered kernel list; resolve capacities for host setup or device compilation.
template <typename... Kernels>
struct sort_kernel_list_t
{
  static constexpr int size = sizeof...(Kernels);
  static_assert(size > 0);
  using kernels_t = ::cuda::std::tuple<Kernels...>;
  template <::cuda::std::size_t KernelIndex>
  using kernel_t = ::cuda::std::tuple_element_t<KernelIndex, kernels_t>;
  template <typename PolicyGetter>
  using capacities_t = typename concatenate_capacities<
    typename Kernels::template capacities_t<typename Kernels::template selected_policy_getter<PolicyGetter>>...>::type;

  // First global bin index for the selected kernel; local bin indices start at zero.
  template <typename PolicyGetter>
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr int kernel_bin_begin_idx(int kernel_idx) noexcept
  {
    constexpr int kernel_bin_counts[] = {
      Kernels::template capacities_t<typename Kernels::template selected_policy_getter<PolicyGetter>>::size...};
    int first_bin_idx = 0;
    for (int i = 0; i < kernel_idx; ++i)
    {
      first_bin_idx += kernel_bin_counts[i];
    }
    return first_bin_idx;
  }
};

// All bins share one queue of window-local segment IDs. Dispatch reuses this storage for each window.
// After the sort completes, these views describe the final window. An empty sort launches nothing and resets them.
struct partition_result
{
  unsigned* bin_offsets{}; // Bounded bin count + 2 offsets, including overflow's end.
  unsigned* segment_ids{};
};
} // namespace detail::segmented_sort_lrb

CUB_NAMESPACE_END
