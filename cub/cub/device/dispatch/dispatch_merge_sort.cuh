// SPDX-FileCopyrightText: Copyright (c) 2011-2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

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
#include <cub/detail/check_streams_device_is_current.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/logging.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/ptx_version.cuh>
#include <cub/detail/sync_stream.cuh>
#include <cub/device/dispatch/kernels/kernel_merge_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_merge_sort.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_macro.cuh>
#include <cub/util_namespace.cuh>
#include <cub/util_temporary_storage.cuh>
#include <cub/util_vsmem.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__cmath/ilog.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::merge_sort
{
template <typename PolicySelectorT,
          typename KeyInputIteratorT,
          typename ValueInputIteratorT,
          typename KeyIteratorT,
          typename ValueIteratorT,
          typename OffsetT,
          typename CompareOpT>
struct DeviceMergeSortKernelSource
{
#if _CCCL_HAS_CONCEPTS()
  static_assert(detail::merge_sort::merge_sort_policy_selector<PolicySelectorT>);
#endif // _CCCL_HAS_CONCEPTS()

  using KeyT   = cub::detail::it_value_t<KeyIteratorT>;
  using ValueT = cub::detail::it_value_t<ValueIteratorT>;

  CUB_DEFINE_KERNEL_GETTER(
    MergeSortBlockSortKernel,
    DeviceMergeSortBlockSortKernel<
      PolicySelectorT,
      KeyInputIteratorT,
      ValueInputIteratorT,
      KeyIteratorT,
      ValueIteratorT,
      OffsetT,
      CompareOpT,
      KeyT,
      ValueT>);

  CUB_DEFINE_KERNEL_GETTER(MergeSortPartitionKernel,
                           DeviceMergeSortPartitionKernel<KeyIteratorT, OffsetT, CompareOpT, KeyT>);

  CUB_DEFINE_KERNEL_GETTER(
    MergeSortMergeKernel,
    DeviceMergeSortMergeKernel<PolicySelectorT,
                               KeyInputIteratorT,
                               ValueInputIteratorT,
                               KeyIteratorT,
                               ValueIteratorT,
                               OffsetT,
                               CompareOpT,
                               KeyT,
                               ValueT>);

  CUB_RUNTIME_FUNCTION static constexpr size_t KeySize()
  {
    return sizeof(KeyT);
  }

  CUB_RUNTIME_FUNCTION static constexpr size_t ValueSize()
  {
    return sizeof(ValueT);
  }
};
} // namespace detail::merge_sort

/*******************************************************************************
 * Policy
 ******************************************************************************/

// TODO(bgruber): remove in CCCL 4.0
//! Deprecated [Since 3.5]
template <typename KeyInputIteratorT,
          typename ValueInputIteratorT,
          typename KeyIteratorT,
          typename ValueIteratorT,
          typename OffsetT,
          typename CompareOpT,
          typename PolicyHub    = detail::merge_sort::policy_hub<KeyIteratorT>,
          typename KernelSource = detail::merge_sort::DeviceMergeSortKernelSource<
            detail::merge_sort::policy_selector_from_hub<PolicyHub>,
            KeyInputIteratorT,
            ValueInputIteratorT,
            KeyIteratorT,
            ValueIteratorT,
            OffsetT,
            CompareOpT>,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY,
          typename KeyT                  = cub::detail::it_value_t<KeyIteratorT>,
          typename ValueT                = cub::detail::it_value_t<ValueIteratorT>>
struct CCCL_DEPRECATED_BECAUSE("Use the tuning API for DeviceMergeSort") DispatchMergeSort
{
  /// Whether or not there are values to be trucked along with keys
  static constexpr bool KEYS_ONLY = ::cuda::std::is_same_v<ValueT, NullType>;

  // Problem state

  /// Device-accessible allocation of temporary storage. When nullptr, the required
  /// allocation size is written to \p temp_storage_bytes and no work is done.
  void* d_temp_storage;

  /// Reference to size in bytes of \p d_temp_storage allocation
  size_t& temp_storage_bytes;

  /// Pointer to the input sequence of unsorted input keys
  KeyInputIteratorT d_input_keys;

  /// Pointer to the input sequence of unsorted input values
  ValueInputIteratorT d_input_items;

  /// Pointer to the output sequence of sorted input keys
  KeyIteratorT d_output_keys;

  /// Pointer to the output sequence of sorted input values
  ValueIteratorT d_output_items;

  /// Number of items to sort
  OffsetT num_items;

  /// Comparison function object which returns true if the first argument is
  /// ordered before the second
  CompareOpT compare_op;

  /// CUDA stream to launch kernels within. Default is stream<sub>0</sub>.
  cudaStream_t stream;

  int ptx_version;

  KernelSource kernel_source;

  KernelLauncherFactory launcher_factory;

  // Constructor
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE DispatchMergeSort(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyInputIteratorT d_input_keys,
    ValueInputIteratorT d_input_items,
    KeyIteratorT d_output_keys,
    ValueIteratorT d_output_items,
    OffsetT num_items,
    CompareOpT compare_op,
    cudaStream_t stream,
    int ptx_version,
    KernelSource kernel_source             = {},
    KernelLauncherFactory launcher_factory = {})
      : d_temp_storage(d_temp_storage)
      , temp_storage_bytes(temp_storage_bytes)
      , d_input_keys(d_input_keys)
      , d_input_items(d_input_items)
      , d_output_keys(d_output_keys)
      , d_output_items(d_output_items)
      , num_items(num_items)
      , compare_op(compare_op)
      , stream(stream)
      , ptx_version(ptx_version)
      , kernel_source(kernel_source)
      , launcher_factory(launcher_factory)
  {}

private:
  template <typename ActivePolicyT>
  struct policy_getter
  {
    _CCCL_HOST_DEVICE_API constexpr auto operator()() -> MergeSortPolicy
    {
      using mp = typename ActivePolicyT::MergeSortPolicy;
      return {mp::BLOCK_THREADS, mp::ITEMS_PER_THREAD, mp::LOAD_ALGORITHM, mp::LOAD_MODIFIER, mp::STORE_ALGORITHM};
    }
  };

public:
  // Invocation
  template <typename ActivePolicyT>
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t Invoke([[maybe_unused]] ActivePolicyT = {})
  {
    if (num_items == 0)
    {
      if (d_temp_storage == nullptr)
      {
        temp_storage_bytes = 1;
      }
      return cudaSuccess;
    }

    static constexpr auto policy = detail::merge_sort::merge_sort_vsmem_helper_t<
      policy_getter<ActivePolicyT>,
      KeyInputIteratorT,
      ValueInputIteratorT,
      KeyIteratorT,
      ValueIteratorT,
      OffsetT,
      CompareOpT,
      KeyT,
      ValueT>::policy;
    static_assert(1 <= policy.threads_per_block && policy.threads_per_block <= 1024,
                  "Number of threads per block need to be inside [1;1024]");
    static_assert(1 <= policy.items_per_thread, "Number of items per thread needs to be at least 1");
    constexpr auto tile_size = policy.threads_per_block * policy.items_per_thread;
    const auto num_tiles     = ::cuda::ceil_div(num_items, tile_size);

    const auto merge_partitions_size         = static_cast<size_t>(1 + num_tiles) * sizeof(OffsetT);
    const auto temporary_keys_storage_size   = static_cast<size_t>(num_items * kernel_source.KeySize());
    const auto temporary_values_storage_size = static_cast<size_t>(num_items * kernel_source.ValueSize()) * !KEYS_ONLY;

    /**
     * Merge sort supports large types, which can lead to excessive shared memory size requirements. In these cases,
     * merge sort allocates virtual shared memory that resides in global memory.
     */

    using merge_sort_vsmem_t = detail::merge_sort::merge_sort_vsmem_helper_t<
      policy_getter<ActivePolicyT>,
      KeyInputIteratorT,
      ValueInputIteratorT,
      KeyIteratorT,
      ValueIteratorT,
      OffsetT,
      CompareOpT,
      KeyT,
      ValueT>;
    const ::cuda::std::size_t block_sort_smem_size =
      num_tiles * detail::vsmem_helper_impl<typename merge_sort_vsmem_t::block_sort_agent_t>::vsmem_per_block;
    const ::cuda::std::size_t merge_smem_size =
      num_tiles * detail::vsmem_helper_impl<typename merge_sort_vsmem_t::merge_agent_t>::vsmem_per_block;
    const ::cuda::std::size_t virtual_shared_memory_size = (::cuda::std::max) (block_sort_smem_size, merge_smem_size);

    void* allocations[4]             = {nullptr, nullptr, nullptr, nullptr};
    const size_t allocation_sizes[4] = {
      merge_partitions_size, temporary_keys_storage_size, temporary_values_storage_size, virtual_shared_memory_size};

    if (const auto error =
          CubDebug(_CUB::detail::alias_temporaries(d_temp_storage, temp_storage_bytes, allocations, allocation_sizes)))
    {
      return error;
    }

    if (d_temp_storage == nullptr)
    {
      // Return if the caller is simply requesting the size of the storage allocation
      return cudaSuccess;
    }

    const int num_passes = ::cuda::ceil_ilog2(num_tiles);

    /*
     * The algorithm consists of stages. At each stage, there are input and output arrays. There are two pairs of
     * arrays allocated (keys and items). One pair is from function arguments and another from temporary storage. Ping
     * is a helper variable that controls which of these two pairs of arrays is an input and which is an output for a
     * current stage. If the ping is true - the current stage stores its result in the temporary storage. The
     * temporary storage acts as input data otherwise.
     *
     * Block sort is executed before the main loop. It stores its result in  the pair of arrays that will be an input
     * of the next stage. The initial value of the ping variable is selected so that the result of the final stage is
     * stored in the input arrays.
     */
    bool ping = num_passes % 2 == 0;

    auto merge_partitions = static_cast<OffsetT*>(allocations[0]);
    auto keys_buffer      = static_cast<KeyT*>(allocations[1]);
    auto items_buffer     = static_cast<ValueT*>(allocations[2]);

    const int threads_per_block = policy.threads_per_block;

    // Invoke DeviceMergeSortBlockSortKernel
    if (const auto error = CubDebug(
          launcher_factory(
            static_cast<int>(num_tiles), threads_per_block, 0, stream, /* dependent launch */ ptx_version >= 900)
            .doit(kernel_source.MergeSortBlockSortKernel(),
                  ping,
                  d_input_keys,
                  d_input_items,
                  d_output_keys,
                  d_output_items,
                  num_items,
                  keys_buffer,
                  items_buffer,
                  compare_op,
                  cub::detail::vsmem_t{allocations[3]})))
    {
      return error;
    }

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(cudaPeekAtLastError()))
    {
      return error;
    }

    const OffsetT num_partitions              = num_tiles + 1;
    constexpr int threads_per_partition_block = 256;
    const int partition_grid_size = static_cast<int>(::cuda::ceil_div(num_partitions, threads_per_partition_block));

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(cudaPeekAtLastError()))
    {
      return error;
    }

    for (int pass = 0; pass < num_passes; ++pass, ping = !ping)
    {
      const OffsetT target_merged_tiles_number = OffsetT(2) << pass;

      // Partition
      if (const auto error = CubDebug(
            launcher_factory(
              partition_grid_size, threads_per_partition_block, 0, stream, /* dependent launch */ ptx_version >= 900)
              .doit(kernel_source.MergeSortPartitionKernel(),
                    ping,
                    d_output_keys,
                    keys_buffer,
                    num_items,
                    num_partitions,
                    merge_partitions,
                    compare_op,
                    target_merged_tiles_number,
                    tile_size)))
      {
        return error;
      }

      if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
      {
        return error;
      }

      // Check for failure to launch
      if (const auto error = CubDebug(cudaPeekAtLastError()))
      {
        return error;
      }

      // Merge
      if (const auto error = CubDebug(
            launcher_factory(
              static_cast<int>(num_tiles), threads_per_block, 0, stream, /* dependent launch */ ptx_version >= 900)
              .doit(kernel_source.MergeSortMergeKernel(),
                    ping,
                    d_output_keys,
                    d_output_items,
                    num_items,
                    keys_buffer,
                    items_buffer,
                    compare_op,
                    merge_partitions,
                    target_merged_tiles_number,
                    cub::detail::vsmem_t{allocations[3]})))
      {
        return error;
      }

      if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
      {
        return error;
      }

      // Check for failure to launch
      if (const auto error = CubDebug(cudaPeekAtLastError()))
      {
        return error;
      }
    }

    return cudaSuccess;
  }

  template <typename MaxPolicyT = typename PolicyHub::MaxPolicy>
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE static cudaError_t Dispatch(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyInputIteratorT d_input_keys,
    ValueInputIteratorT d_input_items,
    KeyIteratorT d_output_keys,
    ValueIteratorT d_output_items,
    OffsetT num_items,
    CompareOpT compare_op,
    cudaStream_t stream,
    KernelSource kernel_source             = {},
    KernelLauncherFactory launcher_factory = {},
    MaxPolicyT max_policy                  = {})
  {
    if (const auto error = CubDebug(detail::check_streams_device_is_current(stream)))
    {
      return error;
    }

    // Get PTX version
    int ptx_version = 0;
    if (const auto error = CubDebug(launcher_factory.PtxVersion(ptx_version)))
    {
      return error;
    }

    // Create dispatch functor
    DispatchMergeSort dispatch(
      d_temp_storage,
      temp_storage_bytes,
      d_input_keys,
      d_input_items,
      d_output_keys,
      d_output_items,
      num_items,
      compare_op,
      stream,
      ptx_version,
      kernel_source,
      launcher_factory);

    // Dispatch to chained policy
    if (const auto error = CubDebug(max_policy.Invoke(ptx_version, dispatch)))
    {
      return error;
    }

    return cudaSuccess;
  }
};

namespace detail::merge_sort
{
template <typename KeyInputIteratorT,
          typename ValueInputIteratorT,
          typename KeyIteratorT,
          typename ValueIteratorT,
          typename OffsetT,
          typename CompareOpT,
          typename PolicySelector        = policy_selector_from_types<KeyIteratorT>,
          typename KernelSource          = DeviceMergeSortKernelSource<PolicySelector,
                                                                       KeyInputIteratorT,
                                                                       ValueInputIteratorT,
                                                                       KeyIteratorT,
                                                                       ValueIteratorT,
                                                                       OffsetT,
                                                                       CompareOpT>,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY,
          typename KeyT                  = it_value_t<KeyIteratorT>,
          typename ValueT                = it_value_t<ValueIteratorT>>
#if _CCCL_HAS_CONCEPTS()
  requires merge_sort_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE auto dispatch(
  void* d_temp_storage,
  size_t& temp_storage_bytes,
  KeyInputIteratorT d_input_keys,
  ValueInputIteratorT d_input_items,
  KeyIteratorT d_output_keys,
  ValueIteratorT d_output_items,
  OffsetT num_items,
  CompareOpT compare_op,
  cudaStream_t stream,
  PolicySelector policy_selector         = {},
  KernelSource kernel_source             = {},
  KernelLauncherFactory launcher_factory = {},
  KeyT*                                  = nullptr /* for CCCL.C */,
  ValueT*                                = nullptr /* for CCCL.C */) -> cudaError_t
{
  if (const auto error = CubDebug(detail::check_streams_device_is_current(stream)))
  {
    return error;
  }

  [[maybe_unused]] constexpr bool keys_only = ::cuda::std::is_same_v<ValueT, NullType>;

  if (num_items == 0)
  {
    if (d_temp_storage == nullptr)
    {
      temp_storage_bytes = 1;
    }
    return cudaSuccess;
  }

  ::cuda::compute_capability cc{};
  if (const auto error = CubDebug(launcher_factory.PtxComputeCap(cc)))
  {
    return error;
  }

  return _CUB::detail::dispatch_compute_cap(policy_selector, cc, [&](auto policy_getter) -> cudaError_t {
#ifdef CUB_DEFINE_RUNTIME_POLICIES
    const MergeSortPolicy active_policy = policy_getter();
#else // CUB_DEFINE_RUNTIME_POLICIES
    using vsmem_adapted_agents = merge_sort_vsmem_helper_t<
      decltype(policy_getter),
      KeyInputIteratorT,
      ValueInputIteratorT,
      KeyIteratorT,
      ValueIteratorT,
      OffsetT,
      CompareOpT,
      KeyT,
      ValueT>;
  constexpr MergeSortPolicy active_policy = vsmem_adapted_agents::policy;
#endif // CUB_DEFINE_RUNTIME_POLICIES

    _CUB::detail::log_dispatch("DeviceMergeSort", cc, active_policy);

    _CCCL_ASSERT(1 <= active_policy.threads_per_block && active_policy.threads_per_block <= 1024,
                 "Number of threads per block need to be inside [1;1024]");
    _CCCL_ASSERT(1 <= active_policy.items_per_thread, "Number of items per thread needs to be at least 1");
    const auto tile_size = active_policy.threads_per_block * active_policy.items_per_thread;
    const auto num_tiles = ::cuda::ceil_div(num_items, tile_size);

    const auto merge_partitions_size         = static_cast<size_t>(1 + num_tiles) * sizeof(OffsetT);
    const auto temporary_keys_storage_size   = static_cast<size_t>(num_items * kernel_source.KeySize());
    const auto temporary_values_storage_size = static_cast<size_t>(num_items * kernel_source.ValueSize()) * !keys_only;

#ifdef CUB_DEFINE_RUNTIME_POLICIES
    const ::cuda::std::size_t block_sort_smem_size = 0;
    const ::cuda::std::size_t merge_smem_size      = 0;
#else // CUB_DEFINE_RUNTIME_POLICIES
    const ::cuda::std::size_t block_sort_smem_size =
      num_tiles * vsmem_helper_impl<typename vsmem_adapted_agents::block_sort_agent_t>::vsmem_per_block;
    const ::cuda::std::size_t merge_smem_size = num_tiles * vsmem_helper_impl<typename vsmem_adapted_agents::merge_agent_t>::vsmem_per_block;
#endif // CUB_DEFINE_RUNTIME_POLICIES
    const ::cuda::std::size_t virtual_shared_memory_size = (::cuda::std::max) (block_sort_smem_size, merge_smem_size);

    void* allocations[4]             = {nullptr, nullptr, nullptr, nullptr};
    const size_t allocation_sizes[4] = {
      merge_partitions_size, temporary_keys_storage_size, temporary_values_storage_size, virtual_shared_memory_size};

    if (const auto error =
          CubDebug(_CUB::detail::alias_temporaries(d_temp_storage, temp_storage_bytes, allocations, allocation_sizes)))
    {
      return error;
    }

    if (d_temp_storage == nullptr)
    {
      return cudaSuccess;
    }

    const int num_passes = ::cuda::ceil_ilog2(num_tiles);
    bool ping            = num_passes % 2 == 0;

    auto merge_partitions = static_cast<OffsetT*>(allocations[0]);
    auto keys_buffer      = static_cast<KeyT*>(allocations[1]);
    auto items_buffer     = static_cast<ValueT*>(allocations[2]);

    if (const auto error = CubDebug(
          launcher_factory(static_cast<int>(num_tiles),
                           active_policy.threads_per_block,
                           0,
                           stream,
                           /* dependent launch */ cc >= ::cuda::compute_capability{9, 0})
            .doit(kernel_source.MergeSortBlockSortKernel(),
                  ping,
                  d_input_keys,
                  d_input_items,
                  d_output_keys,
                  d_output_items,
                  num_items,
                  keys_buffer,
                  items_buffer,
                  compare_op,
                  cub::detail::vsmem_t{allocations[3]})))
    {
      return error;
    }
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }
    if (const auto error = CubDebug(cudaPeekAtLastError()))
    {
      return error;
    }

    const OffsetT num_partitions              = num_tiles + 1;
    constexpr int threads_per_partition_block = 256;
    const int partition_grid_size = static_cast<int>(::cuda::ceil_div(num_partitions, threads_per_partition_block));

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }
    if (const auto error = CubDebug(cudaPeekAtLastError()))
    {
      return error;
    }

    for (int pass = 0; pass < num_passes; ++pass, ping = !ping)
    {
      const OffsetT target_merged_tiles_number = OffsetT(2) << pass;

      if (const auto error = CubDebug(
            launcher_factory(partition_grid_size,
                             threads_per_partition_block,
                             0,
                             stream,
                             /* dependent launch */ cc >= ::cuda::compute_capability{9, 0})
              .doit(kernel_source.MergeSortPartitionKernel(),
                    ping,
                    d_output_keys,
                    keys_buffer,
                    num_items,
                    num_partitions,
                    merge_partitions,
                    compare_op,
                    target_merged_tiles_number,
                    tile_size)))
      {
        return error;
      }
      if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
      {
        return error;
      }
      if (const auto error = CubDebug(cudaPeekAtLastError()))
      {
        return error;
      }
      if (const auto error = CubDebug(
            launcher_factory(static_cast<int>(num_tiles),
                             active_policy.threads_per_block,
                             0,
                             stream,
                             /* dependent launch */ cc >= ::cuda::compute_capability{9, 0})
              .doit(kernel_source.MergeSortMergeKernel(),
                    ping,
                    d_output_keys,
                    d_output_items,
                    num_items,
                    keys_buffer,
                    items_buffer,
                    compare_op,
                    merge_partitions,
                    target_merged_tiles_number,
                    cub::detail::vsmem_t{allocations[3]})))
      {
        return error;
      }
      if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
      {
        return error;
      }
      if (const auto error = CubDebug(cudaPeekAtLastError()))
      {
        return error;
      }
    }

    return cudaSuccess;
  });
}
} // namespace detail::merge_sort

CUB_NAMESPACE_END
