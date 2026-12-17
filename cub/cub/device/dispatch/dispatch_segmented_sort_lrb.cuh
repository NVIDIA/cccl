// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Assemble private sorting kernels, manage temporary storage, and launch the tiny-segment walk and partitioning
// followed by sorting.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/agent/agent_segmented_sort_group_merge.cuh>
#include <cub/detail/cc_dispatch.cuh>
#include <cub/detail/choose_offset.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/device_double_buffer.cuh>
#include <cub/detail/double_buffer.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/segmented_sort_lrb.cuh>
#include <cub/detail/sync_stream.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/kernels/kernel_segmented_sort.cuh>
#include <cub/device/dispatch/kernels/kernel_segmented_sort_lrb.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_sort_group_merge.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_namespace.cuh>
#include <cub/util_temporary_storage.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/array>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_sort_lrb
{
// Each launch stores its implementation and selector, independently of the selected architecture.
template <typename Key, typename PolicySelector = policy_selector<Key>>
using group_merge_sort_kernels_t = sort_kernel_list_t<
  sort_kernel_t<agent_group_merge, group_merge_policy_selector<PolicySelector, &group_merge_policies::warp>>,
  sort_kernel_t<agent_group_merge, group_merge_policy_selector<PolicySelector, &group_merge_policies::small_block>>,
  sort_kernel_t<agent_group_merge, group_merge_policy_selector<PolicySelector, &group_merge_policies::large>>>;

// Query or use temporary storage, then sort tiny segments while counting and queueing the rest, prefix, and
// scatter the queued IDs into capacity bins. These pointers alias caller-provided global storage. It must remain
// valid until every operation queued on the stream has completed, as with other CUB algorithms.
// Empty ranges are skipped; segments shorter than tiny_walk_constants::inline_cutoff are written to out here.
// Segments must not overlap and must lie within the num_items keys of in, as CUB requires. Otherwise more
// segments can be deferred than the ID buffers hold, and the walk drops the surplus.
template <typename Capacities,
          SortOrder Order,
          typename PartitionPolicySelector = partition_policy_selector,
          typename BeginIterator,
          typename EndIterator,
          typename Key,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
_CCCL_HOST_API cudaError_t dispatch_tiny_sort_and_partition(
  void* temp_storage,
  size_t& temp_storage_bytes,
  BeginIterator begins,
  EndIterator ends,
  unsigned num_segments,
  ::cuda::std::int64_t num_items,
  const Key* in,
  Key* out,
  partition_result& result,
  cudaStream_t stream                    = 0,
  KernelLauncherFactory launcher_factory = {},
  partition_policy tuning                = {})
{
  constexpr int total_bins = Capacities::size + 1;
  // Non-overlapping segments within num_items keys hold at most num_items / inline_cutoff deferred segments.
  const auto max_deferred = static_cast<unsigned>(
    (::cuda::std::min) (::cuda::std::int64_t{num_segments},
                        (::cuda::std::max) (num_items, ::cuda::std::int64_t{0}) / tiny_walk_constants::inline_cutoff));
  // The first allocation holds counts and the deferred count (cleared together), offsets (with an end
  // sentinel), and cursors. The others hold binned IDs and the walk's deferred IDs.
  const size_t sizes[] = {sizeof(unsigned) * ((3 * total_bins) + 2),
                          sizeof(unsigned) * size_t{max_deferred},
                          sizeof(unsigned) * size_t{max_deferred}};
  void* allocations[3]{};
  if (const auto error =
        CubDebug(_CUB::detail::alias_temporaries(temp_storage, temp_storage_bytes, allocations, sizes)))
  {
    return error;
  }
  if (!temp_storage)
  {
    return cudaSuccess;
  }
  // Read the SM count before the first launch, so that a failure occurs before any output write.
  int sm_count = 0;
  if (max_deferred)
  {
    if (const auto error = CubDebug(launcher_factory.MultiProcessorCount(sm_count)))
    {
      return error;
    }
  }
  auto* counts         = static_cast<unsigned*>(allocations[0]);
  auto* deferred_count = counts + total_bins;
  auto* offsets        = deferred_count + 1;
  auto* cursors        = offsets + total_bins + 1;
  auto* deferred_ids   = static_cast<unsigned*>(allocations[2]);
  result               = {offsets, static_cast<unsigned*>(allocations[1])};
  if (const auto error = CubDebug(::cudaMemsetAsync(counts, 0, (total_bins + 1) * sizeof(unsigned), stream)))
  {
    return error;
  }
  constexpr unsigned walk_threads  = tiny_walk_constants::threads_per_block;
  constexpr unsigned walk_segments = walk_threads * tiny_walk_constants::segments_per_thread;
  if (num_segments)
  {
    if (const auto error = CubDebug(
          launcher_factory(::cuda::ceil_div(num_segments, walk_segments), walk_threads, 0, stream)
            .doit(tiny_walk_kernel<Capacities, Order, BeginIterator, EndIterator, Key>,
                  begins,
                  ends,
                  num_segments,
                  in,
                  out,
                  counts,
                  deferred_count,
                  deferred_ids,
                  max_deferred)))
    {
      return error;
    }
  }
  if (const auto error = CubDebug(launcher_factory(1, detail::warp_threads, 0, stream)
                                    .doit(segment_prefix_kernel<Capacities>, counts, offsets, cursors)))
  {
    return error;
  }
  if (max_deferred)
  {
    // The deferred count is not known on the host; the grid strides over it and never exceeds one block per
    // threads_per_block possible deferred segments.
    const unsigned threads_per_block = static_cast<unsigned>(tuning.threads_per_block);
    const unsigned grid_size =
      (::cuda::std::min) (static_cast<unsigned>(sm_count) * static_cast<unsigned>(tuning.grid_size_multiplier),
                          ::cuda::ceil_div(max_deferred, threads_per_block));
    if (const auto error = CubDebug(
          launcher_factory(grid_size, threads_per_block, 0, stream)
            .doit(compact_scatter_kernel<Capacities, BeginIterator, EndIterator, PartitionPolicySelector>,
                  begins,
                  ends,
                  deferred_count,
                  deferred_ids,
                  max_deferred,
                  cursors,
                  result.segment_ids)))
    {
      return error;
    }
  }
  if (const auto error = CubDebug(::cudaPeekAtLastError()))
  {
    return error;
  }
  return CubDebug(_CUB::detail::DebugSyncStream(stream));
}

// Configure shared scratch for the first bin_count bins and size the grid for one sorting kernel. Neither depends on
// the input, so one call covers every later launch of this kernel in the current context.
// The kernel strides over its work, so the grid is one wave of resident blocks on sm_count SMs, capped by the policy
// multiplier. More blocks cannot run at the same time, and each one would only rebuild the bin prefix.
template <typename Kernel,
          SortOrder Order,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename PolicyGetter,
          typename KernelLauncherFactory>
_CCCL_HOST_API cudaError_t configure_sort_kernel(
  unsigned& grid_size, int sm_count, int bin_count, KernelLauncherFactory launcher_factory, PolicyGetter)
{
  constexpr auto kernel                = sort_kernel<Kernel, Order, Key, BeginIterator, EndIterator>;
  using implementation_t _CCCL_NODEBUG = typename Kernel::template implementation_t<PolicyGetter>;
  constexpr auto tuning                = implementation_t::policy;
  const size_t dynamic_smem_bytes      = implementation_t::template scratch_bytes<Key>(bin_count);
  // Explicit opt-in is required by the larger merge kernels. Infeasible tunings fail.
  if (const auto error = CubDebug(::cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dynamic_smem_bytes))))
  {
    return error;
  }
  int occupancy = 0;
  if (const auto error = CubDebug(launcher_factory.MaxSmOccupancy(
        occupancy, kernel, tuning.threads_per_block, static_cast<int>(dynamic_smem_bytes))))
  {
    return error;
  }
  // Zero resident blocks means this kernel cannot execute with the requested resources.
  if (occupancy <= 0)
  {
    return cudaErrorInvalidConfiguration;
  }
  grid_size = static_cast<unsigned>(sm_count)
            * static_cast<unsigned>((::cuda::std::min) (occupancy, int{tuning.grid_size_multiplier}));
  return cudaSuccess;
}

// Launch one configured sorting kernel with the grid that configure_sort_kernel sized. It requests the scratch for the
// first bin_count bins, which must be the configured bin count.
template <typename Kernel,
          SortOrder Order,
          typename PolicyGetter,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename KernelLauncherFactory>
_CCCL_HOST_API cudaError_t launch_sort_kernel(
  partition_result bins,
  BeginIterator begins,
  EndIterator ends,
  const Key* in,
  Key* out,
  unsigned grid_size,
  int bin_count,
  cudaStream_t stream,
  KernelLauncherFactory launcher_factory,
  PolicyGetter)
{
  constexpr auto kernel                = sort_kernel<Kernel, Order, Key, BeginIterator, EndIterator>;
  using implementation_t _CCCL_NODEBUG = typename Kernel::template implementation_t<PolicyGetter>;
  constexpr auto tuning                = implementation_t::policy;
  const size_t dynamic_smem_bytes      = implementation_t::template scratch_bytes<Key>(bin_count);
  if (const auto error = CubDebug(launcher_factory(grid_size, tuning.threads_per_block, dynamic_smem_bytes, stream)
                                    .doit(kernel, bins, begins, ends, in, out)))
  {
    return error;
  }
  if (const auto error = CubDebug(::cudaPeekAtLastError()))
  {
    return error;
  }
  return CubDebug(_CUB::detail::DebugSyncStream(stream));
}

// Find the first bin that radix must sort because the device cannot provide its shared scratch. Only the last kernel
// can exceed a device: it sorts the longest segments and requests the most scratch. Its scratch never shrinks when a
// bin is added, so trailing bins are dropped until the request fits. The result is the bounded bin count when every
// bin fits.
template <typename Kernels,
          SortOrder Order,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename PolicyGetter,
          typename KernelLauncherFactory>
_CCCL_HOST_API cudaError_t
find_first_radix_bin(int& first_radix_bin, KernelLauncherFactory launcher_factory, PolicyGetter)
{
  constexpr int last_kernel_idx        = Kernels::size - 1;
  using kernel_t _CCCL_NODEBUG         = typename Kernels::template kernel_t<last_kernel_idx>;
  using policy_getter_t _CCCL_NODEBUG  = typename kernel_t::template selected_policy_getter<PolicyGetter>;
  using implementation_t _CCCL_NODEBUG = typename kernel_t::template implementation_t<policy_getter_t>;
  constexpr auto kernel                = sort_kernel<kernel_t, Order, Key, BeginIterator, EndIterator>;
  int max_dynamic_smem_bytes           = 0;
  if (const auto error = CubDebug(launcher_factory.max_dynamic_smem_size_for(max_dynamic_smem_bytes, kernel)))
  {
    return error;
  }
  const size_t budget_bytes = static_cast<size_t>((::cuda::std::max) (max_dynamic_smem_bytes, 0));
  int bin_count             = kernel_t::template capacities_t<policy_getter_t>::size;
  while (bin_count > 0 && implementation_t::template scratch_bytes<Key>(bin_count) > budget_bytes)
  {
    --bin_count;
  }
  first_radix_bin = Kernels::template kernel_bin_begin_idx<PolicyGetter>(last_kernel_idx) + bin_count;
  return cudaSuccess;
}

// Leave every bin from first_radix_bin on to radix. The ID queue stores those bins directly before the overflow IDs.
// Moving the begin of each later bin and of the overflow range to the begin of first_radix_bin therefore empties these
// bins for their sorting kernel and prepends their IDs to the overflow range. The overflow end does not change.
// Nothing is copied when every bin fits.
template <typename KernelLauncherFactory>
_CCCL_HOST_API cudaError_t extend_radix_overflow(
  unsigned* bin_offsets, int first_radix_bin, int num_bins, cudaStream_t stream, KernelLauncherFactory launcher_factory)
{
  for (int bin = first_radix_bin + 1; bin <= num_bins; ++bin)
  {
    if (const auto error = CubDebug(launcher_factory.MemcpyAsync(
          bin_offsets + bin, bin_offsets + first_radix_bin, sizeof(unsigned), cudaMemcpyDeviceToDevice, stream)))
    {
      return error;
    }
  }
  return cudaSuccess;
}

// Configure every kernel in the list that sorts a bin before first_radix_bin, and size their grids from the SM count.
// Dispatch calls this once, before the first window, so that no window repeats these host calls and a failure occurs
// before any output write. The last kernel is not configured when radix sorts all of its bins.
template <typename Kernels,
          SortOrder Order,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename PolicyGetter,
          typename KernelLauncherFactory,
          ::cuda::std::size_t... KernelIndices>
_CCCL_HOST_API cudaError_t configure_sort_kernel_list(
  ::cuda::std::array<unsigned, Kernels::size>& grid_sizes,
  int first_radix_bin,
  KernelLauncherFactory launcher_factory,
  ::cuda::std::index_sequence<KernelIndices...>,
  PolicyGetter)
{
  int sm_count = 0;
  if (const auto error = CubDebug(launcher_factory.MultiProcessorCount(sm_count)))
  {
    return error;
  }
  cudaError_t error = cudaSuccess;
  ((error =
      error == cudaSuccess && Kernels::template kernel_bin_begin_idx<PolicyGetter>(KernelIndices) < first_radix_bin
        ? _CUB::detail::segmented_sort_lrb::configure_sort_kernel<typename Kernels::template kernel_t<KernelIndices>,
                                                                  Order,
                                                                  Key,
                                                                  BeginIterator,
                                                                  EndIterator>(
            grid_sizes[KernelIndices],
            sm_count,
            (::cuda::std::min) (Kernels::template kernel_bin_begin_idx<PolicyGetter>(KernelIndices + 1), first_radix_bin)
              - Kernels::template kernel_bin_begin_idx<PolicyGetter>(KernelIndices),
            launcher_factory,
            typename Kernels::template kernel_t<KernelIndices>::template selected_policy_getter<PolicyGetter>{})
        : error),
   ...);
  return error;
}

// Launch each configured kernel in order, shifting its offset view while retaining the shared ID queue.
// The index sequence enumerates kernel types at compile time. Each kernel sorts its bins before first_radix_bin; the
// last kernel is not launched when radix sorts all of its bins.
template <typename Kernels,
          SortOrder Order,
          typename PolicyGetter,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename KernelLauncherFactory,
          ::cuda::std::size_t... KernelIndices>
_CCCL_HOST_API cudaError_t launch_sort_kernel_list(
  partition_result bins,
  BeginIterator begins,
  EndIterator ends,
  const Key* in,
  Key* out,
  const ::cuda::std::array<unsigned, Kernels::size>& grid_sizes,
  int first_radix_bin,
  cudaStream_t stream,
  KernelLauncherFactory launcher_factory,
  ::cuda::std::index_sequence<KernelIndices...>,
  PolicyGetter)
{
  cudaError_t error = cudaSuccess;
  ((error =
      error == cudaSuccess && Kernels::template kernel_bin_begin_idx<PolicyGetter>(KernelIndices) < first_radix_bin
        ? _CUB::detail::segmented_sort_lrb::launch_sort_kernel<typename Kernels::template kernel_t<KernelIndices>, Order>(
            {bins.bin_offsets + Kernels::template kernel_bin_begin_idx<PolicyGetter>(KernelIndices), bins.segment_ids},
            begins,
            ends,
            in,
            out,
            grid_sizes[KernelIndices],
            (::cuda::std::min) (Kernels::template kernel_bin_begin_idx<PolicyGetter>(KernelIndices + 1), first_radix_bin)
              - Kernels::template kernel_bin_begin_idx<PolicyGetter>(KernelIndices),
            stream,
            launcher_factory,
            typename Kernels::template kernel_t<KernelIndices>::template selected_policy_getter<PolicyGetter>{})
        : error),
   ...);
  return error;
}

// Sort the overflow ID range with the same per-segment radix kernel as DeviceSegmentedSort.
template <SortOrder Order, typename Key, typename BeginIterator, typename EndIterator, typename KernelLauncherFactory>
_CCCL_HOST_API cudaError_t launch_radix_overflow(
  const unsigned* segment_ids,
  const unsigned* offsets,
  BeginIterator begins,
  EndIterator ends,
  const Key* in,
  Key* out,
  device_double_buffer<Key> radix_buffers,
  int threads_per_block,
  cudaStream_t stream,
  KernelLauncherFactory launcher_factory)
{
  unsigned bounds[2];
  if (const auto error =
        CubDebug(launcher_factory.MemcpyAsync(bounds, offsets, sizeof(bounds), cudaMemcpyDeviceToHost, stream)))
  {
    return error;
  }
  if (const auto error = CubDebug(_CUB::SyncStream(stream)))
  {
    return error;
  }
  using selector_t _CCCL_NODEBUG = segmented_sort::policy_selector_from_types<Key, NullType>;
  using offset_t _CCCL_NODEBUG   = choose_signed_offset_t<common_iterator_value_t<BeginIterator, EndIterator>>;
  constexpr auto kernel          = segmented_sort::
    DeviceSegmentedSortKernelLarge<Order, selector_t, Key, NullType, BeginIterator, EndIterator, offset_t>;
  for (unsigned i = bounds[0]; i < bounds[1];)
  {
    const unsigned grid_size = (::cuda::std::min) (bounds[1] - i, unsigned{(::cuda::std::numeric_limits<int>::max)()});
    if (const auto error = CubDebug(
          launcher_factory(grid_size, threads_per_block, 0, stream)
            .doit(kernel,
                  segment_ids + i,
                  in,
                  out,
                  radix_buffers,
                  static_cast<const NullType*>(nullptr),
                  static_cast<NullType*>(nullptr),
                  device_double_buffer<NullType>(nullptr, nullptr),
                  begins,
                  ends)))
    {
      return error;
    }
    if (const auto error = CubDebug(::cudaPeekAtLastError()))
    {
      return error;
    }
    i += grid_size;
  }
  return CubDebug(_CUB::detail::DebugSyncStream(stream));
}

// Sort each segment with one block of the same fallback kernel as DeviceSegmentedSort. The kernel reads the segment
// length and selects the sub-warp merge sort, the radix sort in shared memory, or the radix sort in global memory.
// Nothing is partitioned and nothing is read back, so the host does not wait for the device.
template <SortOrder Order, typename Key, typename BeginIterator, typename EndIterator, typename KernelLauncherFactory>
_CCCL_HOST_API cudaError_t launch_fallback(
  BeginIterator begins,
  EndIterator ends,
  unsigned num_segments,
  const Key* in,
  Key* out,
  device_double_buffer<Key> radix_buffers,
  int threads_per_block,
  cudaStream_t stream,
  KernelLauncherFactory launcher_factory)
{
  using selector_t _CCCL_NODEBUG = segmented_sort::policy_selector_from_types<Key, NullType>;
  using offset_t _CCCL_NODEBUG   = choose_signed_offset_t<common_iterator_value_t<BeginIterator, EndIterator>>;
  constexpr auto kernel          = segmented_sort::
    DeviceSegmentedSortFallbackKernel<Order, selector_t, Key, NullType, BeginIterator, EndIterator, offset_t>;
  if (const auto error = CubDebug(
        launcher_factory(num_segments, threads_per_block, 0, stream)
          .doit(kernel,
                in,
                out,
                radix_buffers,
                static_cast<const NullType*>(nullptr),
                static_cast<NullType*>(nullptr),
                device_double_buffer<NullType>(nullptr, nullptr),
                begins,
                ends)))
  {
    return error;
  }
  if (const auto error = CubDebug(::cudaPeekAtLastError()))
  {
    return error;
  }
  return CubDebug(_CUB::detail::DebugSyncStream(stream));
}

// Host-launched keys-only backend. GroupMerge handles bounded bins and radix handles overflow. Radix also handles the
// bins of the last sorting kernel whose shared scratch the device cannot provide.
// num_items is the size of both key buffers and must cover every exclusive end offset because radix passes use the same
// offsets in scratch. Dispatch reads the overflow range back to the host and synchronizes the stream, which prevents
// graph capture.
// A sort of at most lrb_policy::partitioning_threshold segments does none of this, like DeviceSegmentedSort at or below
// its threshold: it reserves no partition storage, launches only the fallback kernel, and does not synchronize.
// num_items also bounds the ID buffers, so segments must not overlap and must lie within the num_items keys.
template <SortOrder Order,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY,
          typename PolicySelector        = policy_selector<Key>>
_CCCL_HOST_API cudaError_t dispatch(
  void* temp_storage,
  size_t& temp_storage_bytes,
  BeginIterator begins,
  EndIterator ends,
  segmented_sort::global_segment_offset_t num_segments,
  ::cuda::std::int64_t num_items,
  DoubleBuffer<Key>& keys,
  bool is_overwrite_okay,
  partition_result& result,
  cudaStream_t stream                    = 0,
  KernelLauncherFactory launcher_factory = {})
{
  if (num_segments < 0 || num_items < 0)
  {
    return cudaErrorInvalidValue;
  }
  ::cuda::compute_capability cc{};
  if (const auto error = CubDebug(launcher_factory.PtxComputeCap(cc)))
  {
    return error;
  }
  return _CUB::detail::dispatch_compute_cap(PolicySelector{}, cc, [&](auto policy_getter) -> cudaError_t {
    using policy_getter_t _CCCL_NODEBUG = decltype(policy_getter);
    using kernels_t _CCCL_NODEBUG       = group_merge_sort_kernels_t<Key, PolicySelector>;
    using capacities_t _CCCL_NODEBUG    = typename kernels_t::template capacities_t<policy_getter_t>;
    static_assert(capacities_t::bounds[0] >= tiny_walk_constants::inline_cutoff,
                  "The first sorting bin must start at the tiny-walk cutoff; shorter bins would stay empty");
    // The walk sorts tiny segments into the final buffer, so select that buffer before partitioning.
    const auto policy        = segmented_sort::policy_selector_from_types<Key, NullType>{}(cc).large_segment;
    const int passes         = ::cuda::ceil_div(int{sizeof(Key) * 8}, policy.radix_bits);
    const int final_selector = (keys.selector + (is_overwrite_okay ? passes : 1)) % 2;
    Key* out                 = keys.d_buffers[final_selector];
    // One invocation handles at most INT_MAX segments, like the other segmented dispatches.
    const auto window_size = [](segmented_sort::global_segment_offset_t remaining) {
      constexpr auto max_num_segments_per_invocation =
        static_cast<segmented_sort::global_segment_offset_t>((::cuda::std::numeric_limits<int>::max)());
      return static_cast<unsigned>((::cuda::std::min) (remaining, max_num_segments_per_invocation));
    };
    const auto partition =
      [&](void* storage, size_t& bytes, BeginIterator current_begins, EndIterator current_ends, unsigned count) {
        return _CUB::detail::segmented_sort_lrb::
          dispatch_tiny_sort_and_partition<capacities_t, Order, partition_subpolicy_selector<PolicySelector>>(
            storage,
            bytes,
            current_begins,
            current_ends,
            count,
            num_items,
            keys.Current(),
            out,
            result,
            stream,
            launcher_factory,
            policy_getter().partition);
      };
    // Partitioning does not pay off for a few segments.
    const bool partition_segments = num_segments > policy_getter().partitioning_threshold;
    // An empty input never fills the ID queue, so its query must not reserve a full window of IDs.
    const unsigned query_num_segments = num_items != 0 ? window_size(num_segments) : 0u;
    size_t partition_bytes            = 0;
    if (partition_segments)
    {
      if (const auto error = partition(nullptr, partition_bytes, begins, ends, query_num_segments))
      {
        return error;
      }
    }
    // Like the existing segmented sort, reserve the alternate key buffer whenever the caller's buffers must survive.
    const size_t sizes[] = {partition_bytes, is_overwrite_okay ? 0 : static_cast<size_t>(num_items) * sizeof(Key)};
    void* allocations[2]{};
    if (const auto error =
          CubDebug(_CUB::detail::alias_temporaries(temp_storage, temp_storage_bytes, allocations, sizes)))
    {
      return error;
    }
    if (!temp_storage)
    {
      return cudaSuccess;
    }
    if (!num_segments || !num_items)
    {
      // Nothing to sort. Launch nothing, like the other CUB dispatches, and leave no views into the workspace.
      result = {};
      return cudaSuccess;
    }
    // The radix outputs alternate. Arrange them so the last pass, the walk, and GroupMerge write the same buffer.
    Key* other = is_overwrite_okay ? keys.d_buffers[1 - final_selector] : static_cast<Key*>(allocations[1]);
    const device_double_buffer<Key> radix_buffers(passes % 2 ? out : other, passes % 2 ? other : out);

    if (!partition_segments)
    {
      // Nothing is partitioned, so there are no views into the workspace. The threshold is an int, so the segment count
      // fits one launch.
      result = {};
      if (const auto error = _CUB::detail::segmented_sort_lrb::launch_fallback<Order>(
            begins,
            ends,
            static_cast<unsigned>(num_segments),
            keys.Current(),
            out,
            radix_buffers,
            policy.threads_per_block,
            stream,
            launcher_factory))
      {
        return error;
      }
      keys.selector = final_selector;
      return cudaSuccess;
    }

    // The device decides which bins the last kernel sorts: a bin whose scratch does not fit goes to radix with every
    // later bin.
    int first_radix_bin = 0;
    if (const auto error =
          _CUB::detail::segmented_sort_lrb::find_first_radix_bin<kernels_t, Order, Key, BeginIterator, EndIterator>(
            first_radix_bin, launcher_factory, policy_getter))
    {
      return error;
    }
    ::cuda::std::array<unsigned, kernels_t::size> grid_sizes{};
    if (const auto error =
          _CUB::detail::segmented_sort_lrb::configure_sort_kernel_list<kernels_t, Order, Key, BeginIterator, EndIterator>(
            grid_sizes,
            first_radix_bin,
            launcher_factory,
            ::cuda::std::make_index_sequence<kernels_t::size>{},
            policy_getter))
    {
      return error;
    }

    // IDs index the current offset iterators. The offsets themselves still index the full key buffers.
    for (segmented_sort::global_segment_offset_t current_seg_offset = 0; current_seg_offset < num_segments;)
    {
      const unsigned current_num_segments = window_size(num_segments - current_seg_offset);
      const auto current_begins           = begins + current_seg_offset;
      const auto current_ends             = ends + current_seg_offset;
      if (const auto error =
            partition(allocations[0], partition_bytes, current_begins, current_ends, current_num_segments))
      {
        return error;
      }
      // Both sorts read the offsets of this window, so the bins that radix takes over join its overflow range first.
      if (const auto error = _CUB::detail::segmented_sort_lrb::extend_radix_overflow(
            result.bin_offsets, first_radix_bin, capacities_t::size, stream, launcher_factory))
      {
        return error;
      }
      // The overflow range is known only on the device, so read it back instead of predicting it from num_items.
      if (const auto error = _CUB::detail::segmented_sort_lrb::launch_radix_overflow<Order>(
            result.segment_ids,
            result.bin_offsets + capacities_t::size,
            current_begins,
            current_ends,
            keys.Current(),
            out,
            radix_buffers,
            policy.threads_per_block,
            stream,
            launcher_factory))
      {
        return error;
      }
      if (const auto error = _CUB::detail::segmented_sort_lrb::launch_sort_kernel_list<kernels_t, Order>(
            result,
            current_begins,
            current_ends,
            keys.Current(),
            out,
            grid_sizes,
            first_radix_bin,
            stream,
            launcher_factory,
            ::cuda::std::make_index_sequence<kernels_t::size>{},
            policy_getter))
      {
        return error;
      }
      current_seg_offset += current_num_segments;
    }
    keys.selector = final_selector;
    return cudaSuccess;
  });
}

template <SortOrder Order,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY,
          typename PolicySelector        = policy_selector<Key>>
_CCCL_HOST_API cudaError_t dispatch(
  void* temp_storage,
  size_t& temp_storage_bytes,
  BeginIterator begins,
  EndIterator ends,
  segmented_sort::global_segment_offset_t num_segments,
  ::cuda::std::int64_t num_items,
  const Key* in,
  Key* out,
  partition_result& result,
  cudaStream_t stream                    = 0,
  KernelLauncherFactory launcher_factory = {})
{
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  DoubleBuffer<Key> keys(const_cast<Key*>(in), out);
  return _CUB::detail::segmented_sort_lrb::
    dispatch<Order, Key, BeginIterator, EndIterator, KernelLauncherFactory, PolicySelector>(
      temp_storage,
      temp_storage_bytes,
      begins,
      ends,
      num_segments,
      num_items,
      keys,
      false,
      result,
      stream,
      launcher_factory);
}

// dispatch runs only on the host. A caller that the compiler also builds for the device (DeviceSegmentedSort in a build
// with CUDA dynamic parallelism) can call dispatch only from its host branch. The device pass does not compile that
// branch, and a kernel that only the host branch names gets no device code: its launch then fails at run time.
// The device branch of such a caller calls reference_kernels, which takes the address of each kernel that dispatch can
// launch. Keep this list in step with the launches of dispatch.
template <SortOrder Order, typename Key, typename BeginIterator, typename EndIterator, typename PolicySelector>
struct kernel_references
{
  template <typename PolicyGetter>
  CUB_RUNTIME_FUNCTION cudaError_t operator()(PolicyGetter) const
  {
    using kernels_t _CCCL_NODEBUG            = group_merge_sort_kernels_t<Key, PolicySelector>;
    using capacities_t _CCCL_NODEBUG         = typename kernels_t::template capacities_t<PolicyGetter>;
    using partition_selector_t _CCCL_NODEBUG = partition_subpolicy_selector<PolicySelector>;
    using radix_selector_t _CCCL_NODEBUG     = segmented_sort::policy_selector_from_types<Key, NullType>;
    using radix_offset_t _CCCL_NODEBUG = choose_signed_offset_t<common_iterator_value_t<BeginIterator, EndIterator>>;
    static_assert(kernels_t::size == 3, "kernel_references must list each sorting kernel");
    const void* const kernels[] = {
      reinterpret_cast<const void*>(tiny_walk_kernel<capacities_t, Order, BeginIterator, EndIterator, Key>),
      reinterpret_cast<const void*>(segment_prefix_kernel<capacities_t>),
      reinterpret_cast<const void*>(
        compact_scatter_kernel<capacities_t, BeginIterator, EndIterator, partition_selector_t>),
      reinterpret_cast<const void*>(
        sort_kernel<typename kernels_t::template kernel_t<0>, Order, Key, BeginIterator, EndIterator>),
      reinterpret_cast<const void*>(
        sort_kernel<typename kernels_t::template kernel_t<1>, Order, Key, BeginIterator, EndIterator>),
      reinterpret_cast<const void*>(
        sort_kernel<typename kernels_t::template kernel_t<2>, Order, Key, BeginIterator, EndIterator>),
      reinterpret_cast<const void*>(
        segmented_sort::DeviceSegmentedSortKernelLarge<
          Order,
          radix_selector_t,
          Key,
          NullType,
          BeginIterator,
          EndIterator,
          radix_offset_t>),
      reinterpret_cast<const void*>(
        segmented_sort::DeviceSegmentedSortFallbackKernel<
          Order,
          radix_selector_t,
          Key,
          NullType,
          BeginIterator,
          EndIterator,
          radix_offset_t>)};
    (void) kernels;
    return cudaSuccess;
  }
};

template <SortOrder Order,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename PolicySelector = policy_selector<Key>>
CUB_RUNTIME_FUNCTION void reference_kernels()
{
  // The compute capability only selects which instantiation runs. The compiler instantiates all of them.
  (void) _CUB::detail::dispatch_compute_cap(
    PolicySelector{},
    ::cuda::__target_compute_capabilities()[0],
    kernel_references<Order, Key, BeginIterator, EndIterator, PolicySelector>{});
}
} // namespace detail::segmented_sort_lrb

CUB_NAMESPACE_END
