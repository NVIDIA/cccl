// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Assemble private sorting kernels, manage temporary storage, and launch the tiny-segment walk and partitioning
// followed by sorting.

#pragma once

#include <cub/config.cuh>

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
#include <cub/detail/device_double_buffer.cuh>
#include <cub/detail/double_buffer.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/segmented_sort_lrb.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/kernels/kernel_segmented_sort.cuh>
#include <cub/device/dispatch/kernels/kernel_segmented_sort_lrb.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_sort_group_merge.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_device.cuh>
#include <cub/util_temporary_storage.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__device/arch_traits.h>
#include <cuda/std/__algorithm/all_of.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_sort_lrb
{
// Static shared memory of a sorting kernel is below 256 bytes; reserve it next to the dynamic request.
inline constexpr ::cuda::std::size_t static_smem_reserve_bytes = 256;

// Key-width eligibility, plus a check that the large kernel's dynamic shared memory fits the opt-in limit of cc.
// Runtime shared-memory fallbacks are not implemented: an architecture that cannot hold the full request is
// unsupported.
template <typename Key, typename PolicySelector = policy_selector<Key>>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool can_use_lrb(::cuda::compute_capability cc)
{
  if constexpr (sizeof(Key) > 8)
  {
    return false;
  }
  else
  {
    const auto large_bytes = group_merge_scratch_bytes<Key>(PolicySelector{}(cc).group_merge.large);
    return large_bytes + static_smem_reserve_bytes <= ::cuda::arch_traits_for(cc).max_shared_memory_per_block_optin;
  }
}

// Compile-time backend selection for the public API: every architecture this translation unit compiles for must be
// able to run LRB. Otherwise the legacy backend is used, and LRB is not instantiated at all.
template <typename Key, typename PolicySelector = policy_selector<Key>>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool can_use_lrb_on_all_targets()
{
// Without an architecture list (for example under NVRTC, which defines neither macro), the target list falls back to
// every known architecture. LRB is not selected then, because the real targets are unknown.
#if _CCCL_CUDA_COMPILATION() && (defined(__CUDA_ARCH_LIST__) || defined(NV_TARGET_SM_INTEGER_LIST))
  constexpr auto target_ccs = ::cuda::__target_compute_capabilities();
  return ::cuda::std::all_of(target_ccs.begin(), target_ccs.end(), [](::cuda::compute_capability cc) {
    return can_use_lrb<Key, PolicySelector>(cc);
  });
#else // ^^^ known architecture list ^^^ / vvv no known architecture list vvv
  return false;
#endif // ^^^ no known architecture list ^^^
}

#ifdef CUB_WARN_SEGMENTED_SORT_LRB_FALLBACK
// Opt-in build-time diagnostic. Calling legacy_backend_selected() raises a deprecation warning that names the reason.
// It is instantiated only when a keys-only call with the default tuning uses the legacy backend because an
// architecture in the target list cannot hold the large kernel's shared memory.
// CUB headers are system headers, so the warning shows only when the build also defines _CCCL_NO_SYSTEM_HEADER.
struct lrb_fallback_note
{
  CCCL_DEPRECATED_BECAUSE("cub::DeviceSegmentedSort uses the legacy backend, not LRB: an architecture in the target "
                          "list has too little shared memory for the LRB large kernel. Build only for architectures "
                          "with at least 99 KB of opt-in shared memory per block (sm_80 and "
                          "newer).") static constexpr void
  legacy_backend_selected()
  {}
};
#endif // CUB_WARN_SEGMENTED_SORT_LRB_FALLBACK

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
  if (const auto error = CubDebug(alias_temporaries(temp_storage, temp_storage_bytes, allocations, sizes)))
  {
    return error;
  }
  if (!temp_storage)
  {
    return cudaSuccess;
  }
  auto* counts         = static_cast<unsigned*>(allocations[0]);
  auto* deferred_count = counts + total_bins;
  auto* offsets        = deferred_count + 1;
  auto* cursors        = offsets + total_bins + 1;
  auto* deferred_ids   = static_cast<unsigned*>(allocations[2]);
  result               = {offsets, static_cast<unsigned*>(allocations[1])};
  if (const auto error = CubDebug(cudaMemsetAsync(counts, 0, (total_bins + 1) * sizeof(unsigned), stream)))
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
    int sm_count = 0;
    if (const auto error = CubDebug(launcher_factory.MultiProcessorCount(sm_count)))
    {
      return error;
    }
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
  if (const auto error = CubDebug(cudaPeekAtLastError()))
  {
    return error;
  }
  return CubDebug(DebugSyncStream(stream));
}

// Configure shared scratch and validate occupancy for one sorting kernel. Neither depends on the input, so one call
// covers every later launch of this kernel in the current context.
template <typename Kernel,
          SortOrder Order,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename PolicyGetter,
          typename KernelLauncherFactory>
_CCCL_HOST_API cudaError_t configure_sort_kernel(KernelLauncherFactory launcher_factory, PolicyGetter)
{
  constexpr auto kernel               = sort_kernel<Kernel, Order, Key, BeginIterator, EndIterator>;
  using implementation_t              = typename Kernel::template implementation_t<PolicyGetter>;
  constexpr auto tuning               = implementation_t::policy;
  constexpr size_t dynamic_smem_bytes = implementation_t::template scratch_bytes<Key>();
  // Explicit opt-in is required by the larger merge kernels. Infeasible tunings fail.
  if (const auto error =
        CubDebug(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int{dynamic_smem_bytes})))
  {
    return error;
  }
  int occupancy = 0;
  if (const auto error =
        CubDebug(launcher_factory.MaxSmOccupancy(occupancy, kernel, tuning.threads_per_block, dynamic_smem_bytes)))
  {
    return error;
  }
  // Zero resident blocks means this kernel cannot execute with the requested resources.
  return occupancy ? cudaSuccess : cudaErrorInvalidConfiguration;
}

// Launch one configured sorting kernel with a policy-sized grid.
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
  int sm_count,
  cudaStream_t stream,
  KernelLauncherFactory launcher_factory,
  PolicyGetter)
{
  constexpr auto kernel               = sort_kernel<Kernel, Order, Key, BeginIterator, EndIterator>;
  using implementation_t              = typename Kernel::template implementation_t<PolicyGetter>;
  constexpr auto tuning               = implementation_t::policy;
  constexpr size_t dynamic_smem_bytes = implementation_t::template scratch_bytes<Key>();
  const unsigned long long grid_size  = static_cast<unsigned long long>(sm_count) * tuning.grid_size_multiplier;
  if (const auto error = CubDebug(
        launcher_factory(static_cast<unsigned>(grid_size), tuning.threads_per_block, dynamic_smem_bytes, stream)
          .doit(kernel, bins, begins, ends, in, out)))
  {
    return error;
  }
  if (const auto error = CubDebug(cudaPeekAtLastError()))
  {
    return error;
  }
  return CubDebug(DebugSyncStream(stream));
}

// Configure every kernel in the list and read the SM count that sizes their grids. Dispatch calls this once, before
// the first window, so that no window repeats these host calls and a failure occurs before any output write.
template <typename Kernels,
          SortOrder Order,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename PolicyGetter,
          typename KernelLauncherFactory,
          ::cuda::std::size_t... KernelIndices>
_CCCL_HOST_API cudaError_t configure_sort_kernel_list(
  int& sm_count, KernelLauncherFactory launcher_factory, ::cuda::std::index_sequence<KernelIndices...>, PolicyGetter)
{
  if (const auto error = CubDebug(launcher_factory.MultiProcessorCount(sm_count)))
  {
    return error;
  }
  cudaError_t error = cudaSuccess;
  ((error =
      error == cudaSuccess
        ? configure_sort_kernel<typename Kernels::template kernel_t<KernelIndices>, Order, Key, BeginIterator, EndIterator>(
            launcher_factory,
            typename Kernels::template kernel_t<KernelIndices>::template selected_policy_getter<PolicyGetter>{})
        : error),
   ...);
  return error;
}

// Launch each configured kernel in order, shifting its offset view while retaining the shared ID queue.
// The index sequence enumerates kernel types at compile time.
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
  int sm_count,
  cudaStream_t stream,
  KernelLauncherFactory launcher_factory,
  ::cuda::std::index_sequence<KernelIndices...>,
  PolicyGetter)
{
  cudaError_t error = cudaSuccess;
  ((error =
      error == cudaSuccess
        ? launch_sort_kernel<typename Kernels::template kernel_t<KernelIndices>, Order>(
            {bins.bin_offsets + Kernels::template kernel_bin_begin_idx<PolicyGetter>(KernelIndices), bins.segment_ids},
            begins,
            ends,
            in,
            out,
            sm_count,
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
  using selector_t      = segmented_sort::policy_selector_from_types<Key, NullType>;
  using offset_t        = choose_signed_offset_t<common_iterator_value_t<BeginIterator, EndIterator>>;
  constexpr auto kernel = segmented_sort::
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
    if (const auto error = CubDebug(cudaPeekAtLastError()))
    {
      return error;
    }
    i += grid_size;
  }
  return CubDebug(DebugSyncStream(stream));
}

// Host-launched keys-only backend. GroupMerge handles bounded bins and radix handles overflow.
// num_items is the size of both key buffers and must cover every exclusive end offset because radix passes use the same
// offsets in scratch. Dispatch reads the overflow range back to the host and synchronizes the stream, which prevents
// graph capture.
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
  KernelLauncherFactory launcher_factory = {},
  int max_segments_per_invocation        = (::cuda::std::numeric_limits<int>::max)())
{
  if (num_segments < 0 || num_items < 0 || max_segments_per_invocation <= 0)
  {
    return cudaErrorInvalidValue;
  }
  ::cuda::compute_capability cc{};
  if (const auto error = CubDebug(launcher_factory.PtxComputeCap(cc)))
  {
    return error;
  }
  if constexpr (sizeof(Key) > 8)
  {
    return cudaErrorNotSupported;
  }
  else
  {
    if (!can_use_lrb<Key, PolicySelector>(cc))
    {
      return cudaErrorNotSupported;
    }
    return dispatch_compute_cap(PolicySelector{}, cc, [&](auto policy_getter) -> cudaError_t {
      using policy_getter_t  = decltype(policy_getter);
      using kernels_t        = group_merge_sort_kernels_t<Key, PolicySelector>;
      using capacities_t     = typename kernels_t::template capacities_t<policy_getter_t>;
      const auto window_size = [&](segmented_sort::global_segment_offset_t remaining) {
        return static_cast<unsigned>(
          (::cuda::std::min) (remaining, segmented_sort::global_segment_offset_t{max_segments_per_invocation}));
      };
      static_assert(capacities_t::bounds[0] >= tiny_walk_constants::inline_cutoff,
                    "The first sorting bin must start at the tiny-walk cutoff; shorter bins would stay empty");
      // The walk sorts tiny segments into the final buffer, so select that buffer before partitioning.
      const auto policy        = segmented_sort::policy_selector_from_types<Key, NullType>{}(cc).large_segment;
      const int passes         = ::cuda::ceil_div(int{sizeof(Key) * 8}, policy.radix_bits);
      const int final_selector = (keys.selector + (is_overwrite_okay ? passes : 1)) % 2;
      Key* out                 = keys.d_buffers[final_selector];
      const auto partition =
        [&](void* storage, size_t& bytes, BeginIterator current_begins, EndIterator current_ends, unsigned count) {
          return dispatch_tiny_sort_and_partition<capacities_t, Order, partition_subpolicy_selector<PolicySelector>>(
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
      // An empty input never fills the ID queue, so its query must not reserve a full window of IDs.
      const unsigned query_num_segments = num_items != 0 ? window_size(num_segments) : 0u;
      size_t partition_bytes            = 0;
      if (const auto error = partition(nullptr, partition_bytes, begins, ends, query_num_segments))
      {
        return error;
      }
      // Like the existing segmented sort, reserve the alternate key buffer whenever the caller's buffers must survive.
      const size_t sizes[] = {partition_bytes, is_overwrite_okay ? 0 : static_cast<size_t>(num_items) * sizeof(Key)};
      void* allocations[2]{};
      if (const auto error = CubDebug(alias_temporaries(temp_storage, temp_storage_bytes, allocations, sizes)))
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

      int sm_count = 0;
      if (const auto error = configure_sort_kernel_list<kernels_t, Order, Key, BeginIterator, EndIterator>(
            sm_count, launcher_factory, ::cuda::std::make_index_sequence<kernels_t::size>{}, policy_getter))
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
        // The overflow range is known only on the device, so read it back instead of predicting it from num_items.
        if (const auto error = launch_radix_overflow<Order>(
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
        if (const auto error = launch_sort_kernel_list<kernels_t, Order>(
              result,
              current_begins,
              current_ends,
              keys.Current(),
              out,
              sm_count,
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
  return dispatch<Order, Key, BeginIterator, EndIterator, KernelLauncherFactory, PolicySelector>(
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
// The LRB dispatch runs only on the host. Code that can also run on the device (the public API) must not compile
// it for the device, but the device pass still has to instantiate every kernel that the host path launches: kernels
// that are referenced only from a host branch have no device code, and their launch fails at run time.
// This function takes the address of each of those kernels for the device pass and reports that LRB cannot be used
// from device code. Keep its list in sync with the kernels launched by dispatch().
template <typename Key, typename BeginIterator, typename EndIterator, SortOrder Order, typename PolicySelector>
struct device_unsupported
{
  template <typename PolicyGetter>
  CUB_RUNTIME_FUNCTION cudaError_t operator()(PolicyGetter) const
  {
    using kernels_t            = group_merge_sort_kernels_t<Key, PolicySelector>;
    using capacities_t         = typename kernels_t::template capacities_t<PolicyGetter>;
    using partition_selector_t = partition_subpolicy_selector<PolicySelector>;
    using radix_selector_t     = segmented_sort::policy_selector_from_types<Key, NullType>;
    using radix_offset_t       = choose_signed_offset_t<common_iterator_value_t<BeginIterator, EndIterator>>;
    const void* const referenced_kernels[] = {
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
          radix_offset_t>)};
    (void) referenced_kernels;
    return cudaErrorNotSupported;
  }
};

template <SortOrder Order,
          typename Key,
          typename BeginIterator,
          typename EndIterator,
          typename PolicySelector = policy_selector<Key>>
CUB_RUNTIME_FUNCTION cudaError_t dispatch_from_device()
{
  // The compute capability only selects which instantiation runs; all of them are instantiated.
  const auto cc = ::cuda::__target_compute_capabilities()[0];
  (void) dispatch_compute_cap(
    PolicySelector{}, cc, device_unsupported<Key, BeginIterator, EndIterator, Order, PolicySelector>{});
  return cudaErrorNotSupported;
}
} // namespace detail::segmented_sort_lrb

CUB_NAMESPACE_END
