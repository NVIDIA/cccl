// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Device kernels for the tiny-segment walk, capacity-based ID scattering, and sorting with work prefixes
// built in shared memory.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/agent/agent_segmented_sort_lrb.cuh>
#include <cub/agent/agent_segmented_sort_tiny.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/detail/segmented_sort_lrb.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_sort_group_merge.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_macro.cuh> // suppresses kernel visibility warnings
#include <cub/util_namespace.cuh>
#include <cub/warp/warp_load.cuh>
#include <cub/warp/warp_store.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__iterator/readable_traits.h>
#include <cuda/std/__type_traits/integral_constant.h>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_sort_lrb
{
// Each block walks one tile of threads_per_block * segments_per_thread segments. Empty segments are skipped,
// singletons are copied, and segments shorter than inline_cutoff are queued by logical warp size and sorted
// by the block. Longer segments are counted by capacity and appended to deferred_ids in no particular order;
// the block flushes its counts only if it found one. deferred_ids holds max_deferred IDs, which covers every
// deferred segment of a valid input. deferred_count counts all of them, but segments past max_deferred are
// neither queued nor counted by capacity, so overlapping segments cannot write past the ID buffers.
template <typename Capacities, SortOrder Order, typename BeginIterator, typename EndIterator, typename Key>
__launch_bounds__(tiny_walk_constants::threads_per_block) _CCCL_KERNEL_ATTRIBUTES void tiny_walk_kernel(
  BeginIterator begins,
  EndIterator ends,
  unsigned num_segments,
  const Key* in,
  Key* out,
  unsigned* counts,
  unsigned* deferred_count,
  unsigned* deferred_ids,
  unsigned max_deferred)
{
  using walk_t                     = tiny_walk_constants;
  using sorter_t                   = agent_tiny_sort<Key>;
  constexpr int total_bins         = Capacities::size + 1;
  constexpr unsigned tile_segments = walk_t::threads_per_block * walk_t::segments_per_thread;
  // One queue each for logical warps of 1, 2, and 4 threads.
  constexpr int num_queues = 3;
  __shared__ unsigned bin_counts_shared[total_bins];
  __shared__ unsigned queue_sizes_shared[num_queues];
  __shared__ unsigned queues_shared[num_queues][tile_segments];
  __shared__ typename sorter_t::temp_storage sort_storage;
  for (int bin_idx = static_cast<int>(threadIdx.x); bin_idx < total_bins; bin_idx += static_cast<int>(blockDim.x))
  {
    bin_counts_shared[bin_idx] = 0;
  }
  if (threadIdx.x < num_queues)
  {
    queue_sizes_shared[threadIdx.x] = 0;
  }
  __syncthreads();
  const unsigned tile_begin = blockIdx.x * tile_segments;
  // Compare tile-local indices so that the last tile cannot overflow unsigned segment IDs.
  const unsigned tile_size = (::cuda::std::min) (tile_segments, num_segments - tile_begin);
  bool has_deferred        = false;
  for (int pass = 0; pass < walk_t::segments_per_thread; ++pass)
  {
    const unsigned idx_in_tile = (pass * walk_t::threads_per_block) + threadIdx.x;
    if (idx_in_tile < tile_size)
    {
      const unsigned segment_id = tile_begin + idx_in_tile;
      // Read the offsets by value: the iterators may yield proxy references.
      const ::cuda::std::iter_value_t<BeginIterator> begin = begins[segment_id];
      const ::cuda::std::iter_value_t<EndIterator> end     = ends[segment_id];
      // Compare before subtracting: with unsigned offsets, end < begin would wrap to a huge length.
      const auto length = end > begin ? end - begin : decltype(end - begin){};
      if (length == 1)
      {
        out[begin] = in[begin];
      }
      else if (length > 1 && length < walk_t::inline_cutoff)
      {
        const int queue = length <= walk_t::items_per_thread ? 0 : length <= 2 * walk_t::items_per_thread ? 1 : 2;
        queues_shared[queue][::atomicAdd(&queue_sizes_shared[queue], 1u)] = segment_id;
      }
      else if (length >= walk_t::inline_cutoff)
      {
        const unsigned deferred_idx = ::atomicAdd(deferred_count, 1u);
        if (deferred_idx < max_deferred)
        {
          deferred_ids[deferred_idx] = segment_id;
          ::atomicAdd(&bin_counts_shared[Capacities::first_fit(length)], 1u);
          has_deferred = true;
        }
      }
    }
  }
  if (::__syncthreads_or(has_deferred))
  {
    for (int bin_idx = static_cast<int>(threadIdx.x); bin_idx < total_bins; bin_idx += static_cast<int>(blockDim.x))
    {
      if (bin_counts_shared[bin_idx])
      {
        ::atomicAdd(&counts[bin_idx], bin_counts_shared[bin_idx]);
      }
    }
  }
  // Logical warp sizes alias sort_storage, so every pass ends with a block barrier.
  const auto sort_queue = [&](auto logical_warp_threads, int queue) {
    constexpr int threads                = decltype(logical_warp_threads)::value;
    constexpr unsigned segments_per_pass = walk_t::threads_per_block / threads;
    const unsigned queue_size            = queue_sizes_shared[queue];
    for (unsigned pass_begin = 0; pass_begin < queue_size; pass_begin += segments_per_pass)
    {
      const unsigned queue_idx = pass_begin + (threadIdx.x / threads);
      const bool is_valid      = queue_idx < queue_size;
      sorter_t::template sort_segment<threads, Order == SortOrder::Descending>(
        sort_storage, is_valid ? queues_shared[queue][queue_idx] : 0, is_valid, begins, ends, in, out);
      __syncthreads();
    }
  };
  sort_queue(::cuda::std::integral_constant<int, 1>{}, 0);
  sort_queue(::cuda::std::integral_constant<int, 2>{}, 1);
  sort_queue(::cuda::std::integral_constant<int, 4>{}, 2);
}

// One warp converts bin counts into global ID offsets and initial scatter cursors.
template <int NumBins>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void scan_bin_counts(const unsigned* counts, unsigned* offsets, unsigned* cursors)
{
  constexpr int items_per_thread = ::cuda::ceil_div(NumBins, detail::warp_threads);
  using load_t                   = WarpLoad<unsigned, items_per_thread, WARP_LOAD_TRANSPOSE>;
  using scan_t                   = BlockScan<unsigned, detail::warp_threads>;
  using store_t                  = WarpStore<unsigned, items_per_thread, WARP_STORE_TRANSPOSE>;
  __shared__ typename load_t::TempStorage load_storage;
  __shared__ scan_t::TempStorage scan_storage;
  __shared__ typename store_t::TempStorage store_storage;
  unsigned items[items_per_thread];
  unsigned prefixes[items_per_thread];
  unsigned cursor_prefixes[items_per_thread];
  unsigned total;
  load_t(load_storage).Load(counts, items, NumBins, 0u);
  scan_t(scan_storage).ExclusiveSum(items, prefixes, total);
  // WarpStore transposes its input registers; retain a copy for the second output.
  for (int item = 0; item < items_per_thread; ++item)
  {
    cursor_prefixes[item] = prefixes[item];
  }
  store_t(store_storage).Store(offsets, prefixes, NumBins);
  ::__syncwarp(); // Reuse the transpose storage after every lane has read it.
  store_t(store_storage).Store(cursors, cursor_prefixes, NumBins);
  if (threadIdx.x == 0)
  {
    offsets[NumBins] = total;
  }
}

template <typename Capacities>
_CCCL_KERNEL_ATTRIBUTES void segment_prefix_kernel(const unsigned* counts, unsigned* offsets, unsigned* cursors)
{
  _CUB::detail::segmented_sort_lrb::scan_bin_counts<Capacities::size + 1>(counts, offsets, cursors);
}

// Scatter the walk's deferred IDs into reserved per-bin ranges, reading offsets for deferred segments only.
// Every deferred segment holds at least inline_cutoff keys, so each has a bin. The walk queued at most
// max_deferred IDs.
template <typename Capacities,
          typename BeginIterator,
          typename EndIterator,
          typename PolicySelector = partition_policy_selector>
__launch_bounds__(_CUB::detail::current_policy<PolicySelector>().threads_per_block)
  _CCCL_KERNEL_ATTRIBUTES void compact_scatter_kernel(
    BeginIterator begins,
    EndIterator ends,
    const unsigned* deferred_count,
    const unsigned* deferred_ids,
    unsigned max_deferred,
    unsigned* cursors,
    unsigned* ids) // NOLINT(readability-non-const-parameter)
{
  constexpr int total_bins = Capacities::size + 1;
  __shared__ unsigned bin_counts_shared[total_bins];
  __shared__ unsigned bin_starts_shared[total_bins];
  const unsigned num_deferred = (::cuda::std::min) (*deferred_count, max_deferred);
  const auto tile_stride      = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  for (auto tile_begin = static_cast<unsigned long long>(blockIdx.x) * blockDim.x; tile_begin < num_deferred;
       tile_begin += tile_stride)
  {
    for (int bin_idx = static_cast<int>(threadIdx.x); bin_idx < total_bins; bin_idx += static_cast<int>(blockDim.x))
    {
      bin_counts_shared[bin_idx] = 0;
    }
    __syncthreads();
    const auto deferred_idx      = tile_begin + threadIdx.x;
    int bin_idx                  = -1;
    unsigned segment_id          = 0;
    unsigned segment_rank_in_bin = 0;
    if (deferred_idx < num_deferred)
    {
      segment_id = deferred_ids[deferred_idx];
      // Read the offsets by value: the iterators may yield proxy references.
      const ::cuda::std::iter_value_t<BeginIterator> begin = begins[segment_id];
      const ::cuda::std::iter_value_t<EndIterator> end     = ends[segment_id];
      bin_idx                                              = Capacities::first_fit(end - begin);
      segment_rank_in_bin                                  = ::atomicAdd(&bin_counts_shared[bin_idx], 1u);
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < total_bins; i += static_cast<int>(blockDim.x))
    {
      if (bin_counts_shared[i])
      {
        bin_starts_shared[i] = ::atomicAdd(&cursors[i], bin_counts_shared[i]);
      }
    }
    __syncthreads();
    if (bin_idx >= 0)
    {
      ids[bin_starts_shared[bin_idx] + segment_rank_in_bin] = segment_id;
    }
  }
}

// Consume this kernel's bins, packing segments into groups and invoking its sorting implementation.
// The kernel type carries the selector; launch bounds and the body select tuning for the compiled target.
template <typename Kernel, SortOrder Order, typename Key, typename BeginIterator, typename EndIterator>
__launch_bounds__(_CUB::detail::current_policy<typename Kernel::policy_selector>().threads_per_block,
                  _CUB::detail::current_policy<typename Kernel::policy_selector>().min_resident_blocks_per_sm)
  _CCCL_KERNEL_ATTRIBUTES void sort_kernel(
    partition_result partition, BeginIterator begins, EndIterator ends, const Key* in, Key* out)
{
  using implementation_t = typename Kernel::template implementation_t<
    device_policy_getter<typename Kernel::policy_selector, _CUB::detail::current_tuning_cc().get()>>;
  using agent = agent_t<implementation_t>;
  __shared__ typename agent::TempStorage temp_storage;
  extern __shared__ __align__(256) unsigned char dynamic_smem[];
  agent::template process<Order == SortOrder::Descending>(
    partition, begins, ends, in, out, temp_storage, reinterpret_cast<Key*>(dynamic_smem));
}
} // namespace detail::segmented_sort_lrb

CUB_NAMESPACE_END
