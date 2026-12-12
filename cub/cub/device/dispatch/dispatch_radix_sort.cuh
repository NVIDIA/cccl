// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

/**
 * @file
 * cub::DeviceRadixSort provides device-wide, parallel operations for computing a radix sort across
 * a sequence of data items residing within device-accessible memory.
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

#include <cub/block/radix_rank_sort_operations.cuh>
#include <cub/detail/cc_dispatch.cuh>
#include <cub/detail/deferred_parameter.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/double_buffer.cuh>
#include <cub/detail/has_uva.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/logging.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/ptx_version.cuh>
#include <cub/detail/sync_stream.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/kernels/kernel_radix_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_radix_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_scan.cuh>
#include <cub/grid/grid_even_share.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_macro.cuh>
#include <cub/util_namespace.cuh>
#include <cub/util_runs_on.cuh>
#include <cub/util_temporary_storage.cuh>

#include <cuda/__argument/argument.h>
#include <cuda/__cmath/ceil_div.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/__numeric/mul_overflow.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_empty.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

// TODO(bgruber): included for backward compatibility, remove in CCCL 4.0
#include <cub/device/dispatch/dispatch_segmented_radix_sort.cuh> // IWYU pragma: export

// suppress warnings triggered by #pragma unroll:
// "warning: loop not unrolled: the optimizer was unable to perform the requested transformation; the transformation
// might be disabled or specified as part of an unsupported transformation ordering [-Wpass-failed=transform-warning]"
_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_CLANG("-Wpass-failed")

CUB_NAMESPACE_BEGIN

namespace detail::radix_sort
{
// KernelNumItemsT is OffsetT for an immediate number of items. For a deferred number of items, it is the type of the
// kernel argument from which the kernels read the number of items.
template <typename PolicySelector,
          SortOrder Order,
          typename KeyT,
          typename ValueT,
          typename OffsetT,
          typename DecomposerT,
          typename KernelNumItemsT = OffsetT>
struct DeviceRadixSortKernelSource
{
  // PolicySelector must be stateless, so we can pass the type to the kernel
  static_assert(::cuda::std::is_empty_v<PolicySelector>);

  // The number of items of a onesweep portion. For a deferred number of items, the kernel computes it on the device.
  using onesweep_num_items_t =
    ::cuda::std::conditional_t<::cuda::std::is_same_v<KernelNumItemsT, OffsetT>,
                               int,
                               deferred_portion_num_items<KernelNumItemsT, OffsetT, int>>;

  CUB_DEFINE_KERNEL_GETTER(
    RadixSortSingleTileKernel,
    DeviceRadixSortSingleTileKernel<PolicySelector, Order, KeyT, ValueT, OffsetT, DecomposerT, KernelNumItemsT>);

  CUB_DEFINE_KERNEL_GETTER(RadixSortUpsweepKernel,
                           DeviceRadixSortUpsweepKernel<PolicySelector, false, Order, KeyT, OffsetT, DecomposerT>);

  CUB_DEFINE_KERNEL_GETTER(RadixSortAltUpsweepKernel,
                           DeviceRadixSortUpsweepKernel<PolicySelector, true, Order, KeyT, OffsetT, DecomposerT>);

  CUB_DEFINE_KERNEL_GETTER(DeviceRadixSortScanBinsKernel, RadixSortScanBinsKernel<PolicySelector, OffsetT>);

  CUB_DEFINE_KERNEL_GETTER(
    RadixSortDownsweepKernel,
    DeviceRadixSortDownsweepKernel<PolicySelector, false, Order, KeyT, ValueT, OffsetT, DecomposerT>);

  CUB_DEFINE_KERNEL_GETTER(
    RadixSortAltDownsweepKernel,
    DeviceRadixSortDownsweepKernel<PolicySelector, true, Order, KeyT, ValueT, OffsetT, DecomposerT>);

  CUB_DEFINE_KERNEL_GETTER(
    RadixSortHistogramKernel,
    DeviceRadixSortHistogramKernel<PolicySelector, Order, KeyT, OffsetT, DecomposerT, KernelNumItemsT>);

  CUB_DEFINE_KERNEL_GETTER(RadixSortExclusiveSumKernel, DeviceRadixSortExclusiveSumKernel<PolicySelector, OffsetT>);

  CUB_DEFINE_KERNEL_GETTER(RadixSortInitBinsAndCountersKernel, DeviceRadixSortInitKernel<PolicySelector, int, OffsetT>);

  CUB_DEFINE_KERNEL_GETTER(RadixSortInitLookbackKernel, DeviceRadixSortInitKernel<PolicySelector, int, int>);

  CUB_DEFINE_KERNEL_GETTER(
    RadixSortOnesweepKernel,
    DeviceRadixSortOnesweepKernel<PolicySelector, Order, KeyT, ValueT, OffsetT, int, int, DecomposerT, onesweep_num_items_t>);

  // Only used for a deferred number of items
  CUB_DEFINE_KERNEL_GETTER(RadixSortCopyKernel, DeviceRadixSortCopyKernel<KeyT, ValueT, OffsetT, KernelNumItemsT>);

  CUB_RUNTIME_FUNCTION static constexpr size_t KeySize()
  {
    return sizeof(KeyT);
  }

  CUB_RUNTIME_FUNCTION static constexpr size_t ValueSize()
  {
    return sizeof(ValueT);
  }

  CUB_RUNTIME_FUNCTION static constexpr KeyT* AdvanceKeys(KeyT* ptr, OffsetT offset)
  {
    return ptr + offset;
  }

  CUB_RUNTIME_FUNCTION static constexpr ValueT* AdvanceValues(ValueT* ptr, OffsetT offset)
  {
    return ptr + offset;
  }
};
} // namespace detail::radix_sort

/******************************************************************************
 * Single-problem dispatch
 ******************************************************************************/

/**
 * Utility class for dispatching the appropriately-tuned kernels for device-wide radix sort
 *
 * Deprecated [Since 3.5]
 *
 * @tparam SortOrder
 *   Whether to sort in ascending or descending order
 *
 * @tparam KeyT
 *   Key type
 *
 * @tparam ValueT
 *   Value type
 *
 * @tparam OffsetT
 *   Signed integer type for global offsets
 *
 * @tparam DecomposerT
 *   Implementation detail, do not specify directly, requirements on the
 *   content of this type are subject to breaking change.
 */
template <SortOrder Order,
          typename KeyT,
          typename ValueT,
          typename OffsetT,
          typename DecomposerT  = detail::identity_decomposer_t,
          typename PolicyHub    = detail::radix_sort::policy_hub<KeyT, ValueT, OffsetT>,
          typename KernelSource = detail::radix_sort::DeviceRadixSortKernelSource<
            detail::radix_sort::policy_selector_from_hub<PolicyHub>,
            Order,
            KeyT,
            ValueT,
            OffsetT,
            DecomposerT>,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
struct CCCL_DEPRECATED_BECAUSE("Use the tuning API for DeviceRadixSort") DispatchRadixSort
{
  //------------------------------------------------------------------------------
  // Constants
  //------------------------------------------------------------------------------

  // Whether this is a keys-only (or key-value) sort
  static constexpr bool KEYS_ONLY = ::cuda::std::is_same_v<ValueT, NullType>;

  //------------------------------------------------------------------------------
  // Problem state
  //------------------------------------------------------------------------------

  /// Device-accessible allocation of temporary storage.
  //  When nullptr, the required allocation size is written to `temp_storage_bytes` and no work is
  //  done.
  void* d_temp_storage;

  /// Reference to size in bytes of `d_temp_storage` allocation
  size_t& temp_storage_bytes;

  /// Double-buffer whose current buffer contains the unsorted input keys and, upon return, is
  /// updated to point to the sorted output keys
  DoubleBuffer<KeyT>& d_keys;

  /// Double-buffer whose current buffer contains the unsorted input values and, upon return, is
  /// updated to point to the sorted output values
  DoubleBuffer<ValueT>& d_values;

  /// Number of items to sort
  OffsetT num_items;

  /// The beginning (least-significant) bit index needed for key comparison
  int begin_bit;

  /// The past-the-end (most-significant) bit index needed for key comparison
  int end_bit;

  /// CUDA stream to launch kernels within.  Default is stream<sub>0</sub>.
  cudaStream_t stream;

  /// PTX version
  int ptx_version;

  /// Whether is okay to overwrite source buffers
  bool is_overwrite_okay;

  DecomposerT decomposer;

  KernelSource kernel_source;

  KernelLauncherFactory launcher_factory;

  //------------------------------------------------------------------------------
  // Constructor
  //------------------------------------------------------------------------------

  // TODO(bgruber): Remove in CCCL 4.0
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE DispatchRadixSort(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    DoubleBuffer<KeyT>& d_keys,
    DoubleBuffer<ValueT>& d_values,
    OffsetT num_items,
    int begin_bit,
    int end_bit,
    bool is_overwrite_okay,
    cudaStream_t stream,
    int ptx_version,
    DecomposerT decomposer                 = {},
    KernelSource kernel_source             = {},
    KernelLauncherFactory launcher_factory = {})
      : d_temp_storage(d_temp_storage)
      , temp_storage_bytes(temp_storage_bytes)
      , d_keys(d_keys)
      , d_values(d_values)
      , num_items(num_items)
      , begin_bit(begin_bit)
      , end_bit(end_bit)
      , stream(stream)
      , ptx_version(ptx_version)
      , is_overwrite_okay(is_overwrite_okay)
      , decomposer(decomposer)
      , kernel_source(kernel_source)
      , launcher_factory(launcher_factory)
  {}

  //------------------------------------------------------------------------------
  // Small-problem (single tile) invocation
  //------------------------------------------------------------------------------

  /**
   * @brief Invoke a single block to sort in-core
   *
   * @tparam ActivePolicyT
   *   Umbrella policy active for the target device
   *
   * @tparam SingleTileKernelT
   *   Function type of cub::DeviceRadixSortSingleTileKernel
   *
   * @param[in] single_tile_kernel
   *   Kernel function pointer to parameterization of cub::DeviceRadixSortSingleTileKernel
   */
  // TODO(bgruber): Remove in CCCL 4.0
  template <typename ActivePolicyT, typename SingleTileKernelT>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t
  InvokeSingleTile(SingleTileKernelT single_tile_kernel, ActivePolicyT policy = {})
  {
    return __invoke_single_tile(single_tile_kernel, _CUB::detail::radix_sort::convert_policy(policy).single_tile);
  }

private:
  template <typename SingleTileKernelT>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t
  __invoke_single_tile(SingleTileKernelT single_tile_kernel, RadixSortDownsweepPolicy policy)
  {
    // Return if the caller is simply requesting the size of the storage allocation
    if (d_temp_storage == nullptr)
    {
      temp_storage_bytes = 1;
      return cudaSuccess;
    }

    // Log single_tile_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "single_tile_kernel",
      1,
      1,
      1,
      policy.threads_per_block,
      0,
      stream,
      ", current bit: %d, bit_grain: %d",
      begin_bit,
      policy.radix_bits);

    // Invoke upsweep_kernel with same grid size as downsweep_kernel
    if (const auto error = CubDebug(
          launcher_factory(1, policy.threads_per_block, 0, stream)
            .doit(single_tile_kernel,
                  d_keys.Current(),
                  d_keys.Alternate(),
                  d_values.Current(),
                  d_values.Alternate(),
                  num_items,
                  begin_bit,
                  end_bit,
                  decomposer)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(::cudaPeekAtLastError()))
    {
      return error;
    }

    // Sync the stream if specified to flush runtime errors
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Update selector
    d_keys.selector ^= 1;
    d_values.selector ^= 1;

    return cudaSuccess;
  }

public:
  //------------------------------------------------------------------------------
  // Normal problem size invocation
  //------------------------------------------------------------------------------

  /**
   * Invoke a three-kernel sorting pass at the current bit.
   */
  // TODO(bgruber): Remove in CCCL 4.0
  template <typename PassConfigT>
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t InvokePass(
    const KeyT* d_keys_in,
    KeyT* d_keys_out,
    const ValueT* d_values_in,
    ValueT* d_values_out,
    OffsetT* d_spine,
    int /*spine_length*/,
    int& current_bit,
    PassConfigT& pass_config)
  {
    const int pass_bits = (::cuda::std::min) (pass_config.radix_bits, end_bit - current_bit);

    // Log upsweep_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "upsweep_kernel",
      pass_config.even_share.grid_size,
      1,
      1,
      pass_config.upsweep_config.threads_per_block,
      0,
      stream,
      ", SM occupancy: %d, current bit: %d, bit_grain: %d",
      pass_config.upsweep_config.sm_occupancy,
      current_bit,
      pass_bits);

    // Spine length written by the upsweep kernel in the current pass.
    const int pass_spine_length = pass_config.even_share.grid_size * pass_config.radix_digits;

    // Invoke upsweep_kernel with same grid size as downsweep_kernel
    if (const auto error = CubDebug(
          launcher_factory(pass_config.even_share.grid_size, pass_config.upsweep_config.threads_per_block, 0, stream)
            .doit(pass_config.upsweep_kernel,
                  d_keys_in,
                  d_spine,
                  num_items,
                  current_bit,
                  pass_bits,
                  pass_config.even_share,
                  decomposer)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(::cudaPeekAtLastError()))
    {
      return error;
    }

    // Sync the stream if specified to flush runtime errors
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Log scan_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH("scan_kernel", 1, 1, 1, pass_config.scan_config.threads_per_block, 0, stream, "");

    // Invoke scan_kernel
    if (const auto error = CubDebug(launcher_factory(1, pass_config.scan_config.threads_per_block, 0, stream)
                                      .doit(pass_config.scan_kernel, d_spine, pass_spine_length)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(::cudaPeekAtLastError()))
    {
      return error;
    }

    // Sync the stream if specified to flush runtime errors
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Log downsweep_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "downsweep_kernel",
      pass_config.even_share.grid_size,
      1,
      1,
      pass_config.downsweep_config.threads_per_block,
      0,
      stream,
      ", SM occupancy: %d",
      pass_config.downsweep_config.sm_occupancy);

    // Invoke downsweep_kernel
    if (const auto error = CubDebug(
          launcher_factory(pass_config.even_share.grid_size, pass_config.downsweep_config.threads_per_block, 0, stream)
            .doit(pass_config.downsweep_kernel,
                  d_keys_in,
                  d_keys_out,
                  d_values_in,
                  d_values_out,
                  d_spine,
                  num_items,
                  current_bit,
                  pass_bits,
                  pass_config.even_share,
                  decomposer)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(::cudaPeekAtLastError()))
    {
      return error;
    }

    // Sync the stream if specified to flush runtime errors
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Update current bit
    current_bit += pass_bits;

    return cudaSuccess;
  }

  // TODO(bgruber): Remove in CCCL 4.0
  /// Pass configuration structure
  template <typename UpsweepKernelT, typename ScanKernelT, typename DownsweepKernelT>
  struct PassConfig
  {
    UpsweepKernelT upsweep_kernel{};
    detail::KernelConfig upsweep_config;
    ScanKernelT scan_kernel{};
    detail::KernelConfig scan_config;
    DownsweepKernelT downsweep_kernel{};
    detail::KernelConfig downsweep_config;
    int radix_bits{};
    int radix_digits{};
    int max_downsweep_grid_size{};
    GridEvenShare<OffsetT> even_share;

    // TODO(bgruber): Remove in CCCL 4.0
    /// Initialize pass configuration
    template <typename ActivePolicyT, typename UpsweepPolicyT, typename ScanPolicyT, typename DownsweepPolicyT>
    CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t InitPassConfig(
      UpsweepKernelT upsweep_kernel,
      ScanKernelT scan_kernel,
      DownsweepKernelT downsweep_kernel,
      int /*ptx_version*/,
      int sm_count,
      OffsetT num_items,
      ActivePolicyT policy                   = {},
      UpsweepPolicyT upsweep_policy          = {},
      ScanPolicyT scan_policy                = {},
      DownsweepPolicyT downsweep_policy      = {},
      KernelLauncherFactory launcher_factory = {})
    {
      // FIXME(bgruber): we should actually convert upsweep_policy, scan_policy, and downsweep_policy, since they could
      // be different from those inside policy. But this is already so far out of any supported scenario that I am
      // willing to cut this corner.
      const auto p = _CUB::detail::radix_sort::convert_policy(policy);
      return __init_pass_config(
        upsweep_kernel,
        scan_kernel,
        downsweep_kernel,
        sm_count,
        num_items,
        p.downsweep.radix_bits,
        p.upsweep,
        p.scan,
        p.downsweep,
        launcher_factory);
    }

    CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t __init_pass_config(
      UpsweepKernelT upsweep_kern,
      ScanKernelT scan_kern,
      DownsweepKernelT downsweep_kern,
      int sm_count,
      OffsetT num_items,
      int pass_radix_bits,
      RadixSortUpsweepPolicy upsweep_policy,
      ScanPolicy scan_policy,
      RadixSortDownsweepPolicy downsweep_policy,
      KernelLauncherFactory launcher_factory)
    {
      this->upsweep_kernel   = upsweep_kern;
      this->scan_kernel      = scan_kern;
      this->downsweep_kernel = downsweep_kern;
      this->radix_bits       = pass_radix_bits;
      radix_digits           = 1 << radix_bits;

      if (const auto error = CubDebug(upsweep_config.__init(upsweep_kernel, upsweep_policy, launcher_factory)))
      {
        return error;
      }

      if (const auto error = CubDebug(scan_config.__init(scan_kernel, scan_policy.lookback, launcher_factory)))
      {
        return error;
      }

      if (const auto error = CubDebug(downsweep_config.__init(downsweep_kernel, downsweep_policy, launcher_factory)))
      {
        return error;
      }

      max_downsweep_grid_size = (downsweep_config.sm_occupancy * sm_count) * detail::subscription_factor;

      even_share.DispatchInit(
        num_items, max_downsweep_grid_size, (::cuda::std::max) (downsweep_config.tile_size, upsweep_config.tile_size));

      return cudaSuccess;
    }
  };

  // TODO(bgruber): Remove in CCCL 4.0
  template <typename ActivePolicyT>
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t InvokeOnesweep(ActivePolicyT policy = {})
  {
    return __invoke_onesweep(_CUB::detail::radix_sort::convert_policy(policy));
  }

private:
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t __invoke_onesweep(RadixSortPolicy policy)
  {
    // PortionOffsetT is used for offsets within a portion, and must be signed.
    using PortionOffsetT = int;
    using AtomicOffsetT  = PortionOffsetT;

    // compute temporary storage size
    const int RADIX_BITS                = policy.onesweep.radix_bits;
    const int RADIX_DIGITS              = 1 << RADIX_BITS;
    const int ONESWEEP_ITEMS_PER_THREAD = policy.onesweep.items_per_thread;
    const int ONESWEEP_BLOCK_THREADS    = policy.onesweep.threads_per_block;
    const int ONESWEEP_TILE_ITEMS       = ONESWEEP_ITEMS_PER_THREAD * ONESWEEP_BLOCK_THREADS;
    // portions handle inputs with >=2**30 elements, due to the way lookback works
    // for testing purposes, one portion is <= 2**28 elements
    const PortionOffsetT PORTION_SIZE = ((1 << 28) - 1) / ONESWEEP_TILE_ITEMS * ONESWEEP_TILE_ITEMS;
    int num_passes                    = ::cuda::ceil_div(end_bit - begin_bit, RADIX_BITS);
    OffsetT num_portions              = static_cast<OffsetT>(::cuda::ceil_div(num_items, PORTION_SIZE));
    PortionOffsetT max_num_blocks     = ::cuda::ceil_div(
      static_cast<int>((::cuda::std::min) (num_items, static_cast<OffsetT>(PORTION_SIZE))), ONESWEEP_TILE_ITEMS);

    size_t value_size         = KEYS_ONLY ? 0 : kernel_source.ValueSize();
    size_t allocation_sizes[] = {
      // bins
      num_portions * num_passes * RADIX_DIGITS * sizeof(OffsetT),
      // lookback
      max_num_blocks * RADIX_DIGITS * sizeof(AtomicOffsetT),
      // extra key buffer
      is_overwrite_okay || num_passes <= 1 ? 0 : num_items * kernel_source.KeySize(),
      // extra value buffer
      is_overwrite_okay || num_passes <= 1 ? 0 : num_items * value_size,
      // counters
      num_portions * num_passes * sizeof(AtomicOffsetT),
    };
    constexpr int NUM_ALLOCATIONS      = sizeof(allocation_sizes) / sizeof(allocation_sizes[0]);
    void* allocations[NUM_ALLOCATIONS] = {};
    if (const auto error = _CUB::detail::alias_temporaries<NUM_ALLOCATIONS>(
          d_temp_storage, temp_storage_bytes, allocations, allocation_sizes))
    {
      return error;
    }

    // just return if no temporary storage is provided
    if (d_temp_storage == nullptr)
    {
      return cudaSuccess;
    }

    OffsetT* d_bins           = (OffsetT*) allocations[0];
    AtomicOffsetT* d_lookback = (AtomicOffsetT*) allocations[1];
    KeyT* d_keys_tmp2         = (KeyT*) allocations[2];
    ValueT* d_values_tmp2     = (ValueT*) allocations[3];
    AtomicOffsetT* d_ctrs     = (AtomicOffsetT*) allocations[4];

    ::cuda::compute_capability cc{};
    if (const auto error = CubDebug(launcher_factory.PtxComputeCap(cc)))
    {
      return error;
    }
    constexpr OffsetT pdl_max_items = static_cast<OffsetT>(1) << 24;
    const bool use_pdl              = num_items <= pdl_max_items && cc >= ::cuda::compute_capability{9, 0};

    const size_t num_counter_items = static_cast<size_t>(num_portions) * num_passes;
    const size_t num_bin_items     = static_cast<size_t>(num_passes) * RADIX_DIGITS;
    int device                     = -1;
    int num_sms                    = 0;

    if (const auto error = CubDebug(::cudaGetDevice(&device)))
    {
      return error;
    }

    if (const auto error = CubDebug(::cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device)))
    {
      return error;
    }

    const int HISTO_BLOCK_THREADS = policy.histogram.threads_per_block;
    int histo_blocks_per_sm       = 1;
    auto histogram_kernel         = kernel_source.RadixSortHistogramKernel();

    if (const auto error =
          CubDebug(launcher_factory.MaxSmOccupancy(histo_blocks_per_sm, histogram_kernel, HISTO_BLOCK_THREADS, 0)))
    {
      return error;
    }

    // log histogram_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "histogram_kernel",
      histo_blocks_per_sm * num_sms,
      1,
      1,
      HISTO_BLOCK_THREADS,
      0,
      stream,
      ", SM occupancy: %d, bit_grain: %d",
      histo_blocks_per_sm,
      policy.histogram.radix_bits);

    // exclusive sums to determine starts
    const int SCAN_BLOCK_THREADS = policy.exclusive_sum.threads_per_block;

    // log exclusive_sum_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "exclusive_sum_kernel",
      num_passes,
      1,
      1,
      SCAN_BLOCK_THREADS,
      0,
      stream,
      ", bit_grain: %d",
      policy.exclusive_sum.radix_bits);

    // Initialization is intentionally adjacent to the histogram launch. For the PDL path, this avoids consuming the
    // short init kernel's runtime in host-side launch setup work before the dependent histogram is submitted.
    {
      constexpr int init_startup_threads = 256;
      const size_t num_init_items        = (::cuda::std::max) (num_counter_items, num_bin_items);
      const int init_startup_blocks =
        static_cast<int>(::cuda::ceil_div(num_init_items, static_cast<size_t>(init_startup_threads)));

      _CUB_LOG_KERNEL_LAUNCH(
        "init_bins_and_counters_kernel", init_startup_blocks, 1, 1, init_startup_threads, 0, stream, "");

      if (const auto error = CubDebug(
            launcher_factory(init_startup_blocks, init_startup_threads, 0, stream, use_pdl)
              .doit(
                kernel_source.RadixSortInitBinsAndCountersKernel(), d_ctrs, num_counter_items, d_bins, num_bin_items)))
      {
        return error;
      }
    }

    if (const auto error = CubDebug(
          launcher_factory(histo_blocks_per_sm * num_sms, HISTO_BLOCK_THREADS, 0, stream, use_pdl)
            .doit(histogram_kernel, d_bins, d_keys.Current(), num_items, begin_bit, end_bit, decomposer)))
    {
      return error;
    }

    if (const auto error = CubDebug(launcher_factory(num_passes, SCAN_BLOCK_THREADS, 0, stream, use_pdl)
                                      .doit(kernel_source.RadixSortExclusiveSumKernel(), d_bins)))
    {
      return error;
    }

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // use the other buffer if no overwrite is allowed
    KeyT* d_keys_tmp     = d_keys.Alternate();
    ValueT* d_values_tmp = d_values.Alternate();
    if (!is_overwrite_okay && num_passes % 2 == 0)
    {
      d_keys.d_buffers[1]   = d_keys_tmp2;
      d_values.d_buffers[1] = d_values_tmp2;
    }

    for (int current_bit = begin_bit, pass = 0; current_bit < end_bit; current_bit += RADIX_BITS, ++pass)
    {
      int num_bits = (::cuda::std::min) (end_bit - current_bit, RADIX_BITS);
      for (OffsetT portion = 0; portion < num_portions; ++portion)
      {
        PortionOffsetT portion_num_items = static_cast<PortionOffsetT>(
          (::cuda::std::min) (num_items - (portion * PORTION_SIZE), static_cast<OffsetT>(PORTION_SIZE)));

        PortionOffsetT num_blocks       = ::cuda::ceil_div(portion_num_items, ONESWEEP_TILE_ITEMS);
        const size_t num_lookback_items = static_cast<size_t>(num_blocks) * RADIX_DIGITS;

        if (use_pdl)
        {
          constexpr int init_lookback_threads = 256;
          const int init_lookback_blocks =
            static_cast<int>(::cuda::ceil_div(num_lookback_items, static_cast<size_t>(init_lookback_threads)));

          if (const auto error = CubDebug(
                launcher_factory(init_lookback_blocks, init_lookback_threads, 0, stream, use_pdl)
                  .doit(
                    kernel_source.RadixSortInitLookbackKernel(), d_lookback, num_lookback_items, d_lookback, size_t{0})))
          {
            return error;
          }
        }
        else
        {
          if (const auto error =
                CubDebug(::cudaMemsetAsync(d_lookback, 0, num_lookback_items * sizeof(AtomicOffsetT), stream)))
          {
            return error;
          }
        }

        // log onesweep_kernel configuration
        _CUB_LOG_KERNEL_LAUNCH(
          "onesweep_kernel",
          num_blocks,
          1,
          1,
          ONESWEEP_BLOCK_THREADS,
          0,
          stream,
          ", current bit: %d, bit_grain: %d, portion: %d/%d",
          current_bit,
          num_bits,
          static_cast<int>(portion),
          static_cast<int>(num_portions));

        auto onesweep_kernel = kernel_source.RadixSortOnesweepKernel();

        if (const auto error = CubDebug(
              launcher_factory(num_blocks, ONESWEEP_BLOCK_THREADS, 0, stream, use_pdl)
                .doit(
                  onesweep_kernel,
                  d_lookback,
                  d_ctrs + (portion * num_passes) + pass,
                  portion < num_portions - 1 ? d_bins + ((((portion + 1) * num_passes) + pass) * RADIX_DIGITS) : nullptr,
                  d_bins + (((portion * num_passes) + pass) * RADIX_DIGITS),
                  d_keys.Alternate(),
                  kernel_source.AdvanceKeys(d_keys.Current(), portion * PORTION_SIZE),
                  d_values.Alternate(),
                  kernel_source.AdvanceValues(d_values.Current(), portion * PORTION_SIZE),
                  portion_num_items,
                  current_bit,
                  num_bits,
                  decomposer)))
        {
          return error;
        }

        if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
        {
          return error;
        }
      }

      // use the temporary buffers if no overwrite is allowed
      if (!is_overwrite_okay && pass == 0)
      {
        d_keys   = num_passes % 2 == 0 ? DoubleBuffer<KeyT>(d_keys_tmp, d_keys_tmp2)
                                       : DoubleBuffer<KeyT>(d_keys_tmp2, d_keys_tmp);
        d_values = num_passes % 2 == 0 ? DoubleBuffer<ValueT>(d_values_tmp, d_values_tmp2)
                                       : DoubleBuffer<ValueT>(d_values_tmp2, d_values_tmp);
      }
      d_keys.selector ^= 1;
      d_values.selector ^= 1;
    }

    return cudaSuccess;
  }

public:
  /**
   * @brief Invocation (run multiple digit passes)
   *
   * @tparam ActivePolicyT
   *   Umbrella policy active for the target device
   *
   * @tparam UpsweepKernelT
   *   Function type of cub::DeviceRadixSortUpsweepKernel
   *
   * @tparam ScanKernelT
   *   Function type of cub::SpineScanKernel
   *
   * @tparam DownsweepKernelT
   *   Function type of cub::DeviceRadixSortDownsweepKernel
   *
   * @param[in] upsweep_kernel
   *   Kernel function pointer to parameterization of cub::DeviceRadixSortUpsweepKernel
   *
   * @param[in] alt_upsweep_kernel
   *   Alternate kernel function pointer to parameterization of cub::DeviceRadixSortUpsweepKernel
   *
   * @param[in] scan_kernel
   *   Kernel function pointer to parameterization of cub::SpineScanKernel
   *
   * @param[in] downsweep_kernel
   *   Kernel function pointer to parameterization of cub::DeviceRadixSortDownsweepKernel
   *
   * @param[in] alt_downsweep_kernel
   *   Alternate kernel function pointer to parameterization of
   *   cub::DeviceRadixSortDownsweepKernel
   */
  // TODO(bgruber): Remove in CCCL 4.0
  template <typename ActivePolicyT, typename UpsweepKernelT, typename ScanKernelT, typename DownsweepKernelT>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t InvokePasses(
    UpsweepKernelT upsweep_kernel,
    UpsweepKernelT alt_upsweep_kernel,
    ScanKernelT scan_kernel,
    DownsweepKernelT downsweep_kernel,
    DownsweepKernelT alt_downsweep_kernel,
    ActivePolicyT policy = {})
  {
    return __invoke_passes(
      upsweep_kernel,
      alt_downsweep_kernel,
      scan_kernel,
      downsweep_kernel,
      alt_downsweep_kernel,
      _CUB::detail::radix_sort::convert_policy(policy));
  }

private:
  template <typename UpsweepKernelT, typename ScanKernelT, typename DownsweepKernelT>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t __invoke_passes(
    UpsweepKernelT upsweep_kernel,
    UpsweepKernelT alt_upsweep_kernel,
    ScanKernelT scan_kernel,
    DownsweepKernelT downsweep_kernel,
    DownsweepKernelT alt_downsweep_kernel,
    const RadixSortPolicy& policy)
  {
    // Get device ordinal
    int device_ordinal;
    if (const auto error = CubDebug(::cudaGetDevice(&device_ordinal)))
    {
      return error;
    }

    // Get SM count
    int sm_count;
    if (const auto error =
          CubDebug(::cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_ordinal)))
    {
      return error;
    }

    // Init regular and alternate-digit kernel configurations
    PassConfig<UpsweepKernelT, ScanKernelT, DownsweepKernelT> pass_config;
    PassConfig<UpsweepKernelT, ScanKernelT, DownsweepKernelT> alt_pass_config;
    if (const auto error = pass_config.__init_pass_config(
          upsweep_kernel,
          scan_kernel,
          downsweep_kernel,
          sm_count,
          num_items,
          policy.downsweep.radix_bits,
          policy.upsweep,
          policy.scan,
          policy.downsweep,
          launcher_factory))
    {
      return error;
    }

    if (const auto error = alt_pass_config.__init_pass_config(
          alt_upsweep_kernel,
          scan_kernel,
          alt_downsweep_kernel,
          sm_count,
          num_items,
          policy.alt_downsweep.radix_bits,
          policy.alt_upsweep,
          policy.scan,
          policy.alt_downsweep,
          launcher_factory))
    {
      return error;
    }

    // Get maximum spine length
    const int max_grid_size =
      (::cuda::std::max) (pass_config.max_downsweep_grid_size, alt_pass_config.max_downsweep_grid_size);
    const int spine_length = (max_grid_size * pass_config.radix_digits) + pass_config.scan_config.tile_size;

    // Temporary storage allocation requirements
    void* allocations[3]             = {};
    const size_t allocation_sizes[3] = {
      // bytes needed for privatized block digit histograms
      spine_length * sizeof(OffsetT),

      // bytes needed for 3rd keys buffer
      (is_overwrite_okay) ? 0 : num_items * kernel_source.KeySize(),

      // bytes needed for 3rd values buffer
      (is_overwrite_okay || KEYS_ONLY) ? 0 : num_items * kernel_source.ValueSize(),
    };

    // Alias the temporary allocations from the single storage blob (or compute the necessary size of the blob)
    if (const auto error =
          CubDebug(_CUB::detail::alias_temporaries(d_temp_storage, temp_storage_bytes, allocations, allocation_sizes)))
    {
      return error;
    }

    // Return if the caller is simply requesting the size of the storage allocation
    if (d_temp_storage == nullptr)
    {
      return cudaSuccess;
    }

    // Pass planning.  Run passes of the alternate digit-size configuration until we have an even multiple of our
    // preferred digit size
    const int num_bits           = end_bit - begin_bit;
    int num_passes               = ::cuda::ceil_div(num_bits, pass_config.radix_bits);
    const bool is_num_passes_odd = num_passes & 1;
    const int max_alt_passes     = (num_passes * pass_config.radix_bits) - num_bits;
    const int alt_end_bit = (::cuda::std::min) (end_bit, begin_bit + (max_alt_passes * alt_pass_config.radix_bits));

    // Alias the temporary storage allocations
    OffsetT* d_spine = static_cast<OffsetT*>(allocations[0]);

    DoubleBuffer<KeyT> d_keys_remaining_passes(
      (is_overwrite_okay || is_num_passes_odd) ? d_keys.Alternate() : static_cast<KeyT*>(allocations[1]),
      (is_overwrite_okay) ? d_keys.Current()
      : is_num_passes_odd ? static_cast<KeyT*>(allocations[1])
                          : d_keys.Alternate());

    DoubleBuffer<ValueT> d_values_remaining_passes(
      (is_overwrite_okay || is_num_passes_odd) ? d_values.Alternate() : static_cast<ValueT*>(allocations[2]),
      (is_overwrite_okay) ? d_values.Current()
      : is_num_passes_odd ? static_cast<ValueT*>(allocations[2])
                          : d_values.Alternate());

    // Run first pass, consuming from the input's current buffers
    int current_bit = begin_bit;
    if (const auto error = CubDebug(InvokePass(
          d_keys.Current(),
          d_keys_remaining_passes.Current(),
          d_values.Current(),
          d_values_remaining_passes.Current(),
          d_spine,
          spine_length,
          current_bit,
          (current_bit < alt_end_bit) ? alt_pass_config : pass_config)))
    {
      return error;
    }

    // Run remaining passes
    while (current_bit < end_bit)
    {
      if (const auto error = CubDebug(InvokePass(
            d_keys_remaining_passes.d_buffers[d_keys_remaining_passes.selector],
            d_keys_remaining_passes.d_buffers[d_keys_remaining_passes.selector ^ 1],
            d_values_remaining_passes.d_buffers[d_keys_remaining_passes.selector],
            d_values_remaining_passes.d_buffers[d_keys_remaining_passes.selector ^ 1],
            d_spine,
            spine_length,
            current_bit,
            (current_bit < alt_end_bit) ? alt_pass_config : pass_config)))
      {
        return error;
      }

      // Invert selectors
      d_keys_remaining_passes.selector ^= 1;
      d_values_remaining_passes.selector ^= 1;
    }

    // Update selector
    if (!is_overwrite_okay)
    {
      num_passes = 1; // Sorted data always ends up in the other vector
    }

    d_keys.selector   = (d_keys.selector + num_passes) & 1;
    d_values.selector = (d_values.selector + num_passes) & 1;

    return cudaSuccess;
  }

public:
  // TODO(bgruber): Remove in CCCL 4.0
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t InvokeCopy()
  {
    // is_overwrite_okay == false here
    // Return the number of temporary bytes if requested
    if (d_temp_storage == nullptr)
    {
      temp_storage_bytes = 1;
      return cudaSuccess;
    }

    // Copy keys
#ifdef CUB_DEBUG_LOG
    _CubLog("Invoking async copy of %lld keys on stream %lld\n", (long long) num_items, (long long) stream);
#else // CUB_DEBUG_LOG
    _CUB::detail::log("Invoking async copy of %lld keys on stream %lld\n", (long long) num_items, (long long) stream);
#endif // CUB_DEBUG_LOG
    if (const auto error = CubDebug(::cudaMemcpyAsync(
          d_keys.Alternate(), d_keys.Current(), num_items * kernel_source.KeySize(), cudaMemcpyDefault, stream)))
    {
      return error;
    }

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }
    d_keys.selector ^= 1;

    // Copy values if necessary
    if constexpr (!KEYS_ONLY)
    {
#ifdef CUB_DEBUG_LOG
      _CubLog("Invoking async copy of %lld values on stream %lld\n", (long long) num_items, (long long) stream);
#else // CUB_DEBUG_LOG
      _CUB::detail::log(
        "Invoking async copy of %lld values on stream %lld\n", (long long) num_items, (long long) stream);
#endif // CUB_DEBUG_LOG
      if (const auto error = CubDebug(::cudaMemcpyAsync(
            d_values.Alternate(), d_values.Current(), num_items * kernel_source.ValueSize(), cudaMemcpyDefault, stream)))
      {
        return error;
      }

      if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
      {
        return error;
      }
    }
    d_values.selector ^= 1;

    return cudaSuccess;
  }

  // TODO(bgruber): Remove in CCCL 4.0
  /// Invocation
  template <typename ActivePolicyT>
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t Invoke(ActivePolicyT = {})
  {
    struct policy_getter
    {
      _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE constexpr auto operator()() const
      {
        return _CUB::detail::radix_sort::convert_policy<ActivePolicyT>();
      }
    };
    return __invoke(policy_getter{});
  }

  template <typename PolicyGetter>
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t __invoke(PolicyGetter policy_getter)
  {
    CUB_DETAIL_CONSTEXPR_ISH auto policy = policy_getter();

    // Return if empty problem, or if no bits to sort and double-buffering is used
    if (num_items == 0 || (begin_bit == end_bit && is_overwrite_okay))
    {
      if (d_temp_storage == nullptr)
      {
        temp_storage_bytes = 1;
      }
      return cudaSuccess;
    }

    // Check if simple copy suffices (is_overwrite_okay == false at this point)
    if (begin_bit == end_bit)
    {
      bool has_uva = false;
      if (const auto error = _CUB::detail::HasUVA(has_uva))
      {
        return error;
      }
      if (has_uva)
      {
        return InvokeCopy();
      }
    }

    // Older GCCs choke on using policy in a constexpr expression even if it is constexpr itself
#if defined(CUB_DEFINE_RUNTIME_POLICIES) || _CCCL_COMPILER(GCC, <, 10)
    const auto tile_items =
      static_cast<OffsetT>(policy.single_tile.threads_per_block * policy.single_tile.items_per_thread);
#else // ^^^ runtime tile items ^^^ / vvv constexpr tile items vvv
    constexpr auto tile_items = OffsetT{policy.single_tile.threads_per_block * policy.single_tile.items_per_thread};
#endif // ^^^ true constexpr tile_items ^^^

    // Force kernel code-generation in all compiler passes
    if (num_items <= tile_items)
    {
      // Small, single tile size
      return __invoke_single_tile(kernel_source.RadixSortSingleTileKernel(), policy.single_tile);
    }

#if _CCCL_COMPILER(GCC, <, 10)
    // gcc 7-9 fail to use `policy` in a constant expression, so we just compute it again inplace
    if CUB_DETAIL_CONSTEXPR_ISH (PolicyGetter{}().algorithm == RadixSortAlgorithm::onesweep)
#else // _CCCL_COMPILER(GCC, <, 8)
    if CUB_DETAIL_CONSTEXPR_ISH (policy.algorithm == RadixSortAlgorithm::onesweep)
#endif // _CCCL_COMPILER(GCC, <, 8)
    {
      return __invoke_onesweep(policy);
    }
    else
    {
      return __invoke_passes(
        kernel_source.RadixSortUpsweepKernel(),
        kernel_source.RadixSortAltUpsweepKernel(),
        kernel_source.DeviceRadixSortScanBinsKernel(),
        kernel_source.RadixSortDownsweepKernel(),
        kernel_source.RadixSortAltDownsweepKernel(),
        policy);
    }
  }

  //------------------------------------------------------------------------------
  // Dispatch entrypoints
  //------------------------------------------------------------------------------

  /**
   * @brief Internal dispatch routine
   *
   * @param[in] d_temp_storage
   *   Device-accessible allocation of temporary storage. When nullptr, the required
   *   allocation size is written to `temp_storage_bytes` and no work is done.
   *
   * @param[in,out] temp_storage_bytes
   *   Reference to size in bytes of `d_temp_storage` allocation
   *
   * @param[in,out] d_keys
   *   Double-buffer whose current buffer contains the unsorted input keys and,
   *   upon return, is updated to point to the sorted output keys
   *
   * @param[in,out] d_values
   *   Double-buffer whose current buffer contains the unsorted input values and,
   *   upon return, is updated to point to the sorted output values
   *
   * @param[in] num_items
   *   Number of items to sort
   *
   * @param[in] begin_bit
   *   The beginning (least-significant) bit index needed for key comparison
   *
   * @param[in] end_bit
   *   The past-the-end (most-significant) bit index needed for key comparison
   *
   * @param[in] is_overwrite_okay
   *   Whether is okay to overwrite source buffers
   *
   * @param[in] stream
   *   CUDA stream to launch kernels within. Default is stream<sub>0</sub>.
   */
  // TODO(bgruber): Remove in CCCL 4.0
  template <typename MaxPolicyT = typename PolicyHub::MaxPolicy>
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE static cudaError_t Dispatch(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    DoubleBuffer<KeyT>& d_keys,
    DoubleBuffer<ValueT>& d_values,
    OffsetT num_items,
    int begin_bit,
    int end_bit,
    bool is_overwrite_okay,
    cudaStream_t stream,
    DecomposerT decomposer                 = {},
    KernelSource kernel_source             = {},
    KernelLauncherFactory launcher_factory = {},
    MaxPolicyT max_policy                  = {})
  {
    // Get PTX version
    int ptx_version = 0;
    if (const auto error = CubDebug(launcher_factory.PtxVersion(ptx_version)))
    {
      return error;
    }

    // Create dispatch functor
    DispatchRadixSort dispatch(
      d_temp_storage,
      temp_storage_bytes,
      d_keys,
      d_values,
      num_items,
      begin_bit,
      end_bit,
      is_overwrite_okay,
      stream,
      ptx_version,
      decomposer,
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

namespace detail::radix_sort
{
template <typename UpsweepKernelT, typename ScanKernelT, typename DownsweepKernelT, typename OffsetT>
struct pass_config
{
  UpsweepKernelT upsweep_kernel{};
  KernelConfig upsweep_config;
  ScanKernelT scan_kernel{};
  KernelConfig scan_config;
  DownsweepKernelT downsweep_kernel{};
  KernelConfig downsweep_config;
  int radix_bits{};
  int radix_digits{};
  int max_downsweep_grid_size{};
  GridEvenShare<OffsetT> even_share;

  template <typename KernelLauncherFactory>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t init(
    UpsweepKernelT upsweep_kern,
    ScanKernelT scan_kern,
    DownsweepKernelT downsweep_kern,
    const experimental::DeviceDescription& device_descr,
    const void* d_temp_storage,
    OffsetT num_items,
    int pass_radix_bits,
    RadixSortUpsweepPolicy upsweep_policy,
    ScanPolicy scan_policy,
    RadixSortDownsweepPolicy downsweep_policy,
    KernelLauncherFactory launcher_factory)
  {
    this->upsweep_kernel   = upsweep_kern;
    this->scan_kernel      = scan_kern;
    this->downsweep_kernel = downsweep_kern;
    this->radix_bits       = pass_radix_bits;
    radix_digits           = 1 << radix_bits;

    if (const auto error = CubDebug(
          upsweep_config.__init(upsweep_kernel, upsweep_policy, launcher_factory, device_descr, d_temp_storage)))
    {
      return error;
    }

    if (const auto error = CubDebug(
          scan_config.__init(scan_kernel, scan_policy.lookback, launcher_factory, device_descr, d_temp_storage)))
    {
      return error;
    }

    if (const auto error = CubDebug(
          downsweep_config.__init(downsweep_kernel, downsweep_policy, launcher_factory, device_descr, d_temp_storage)))
    {
      return error;
    }

    max_downsweep_grid_size =
      (downsweep_config.sm_occupancy * static_cast<int>(device_descr.__max_sm_count())) * detail::subscription_factor;

    even_share.DispatchInit(
      num_items, max_downsweep_grid_size, (::cuda::std::max) (downsweep_config.tile_size, upsweep_config.tile_size));

    return cudaSuccess;
  }
};

// Not initialized intentionally. This requires callers to pass every value.
template <typename KeyT,
          typename ValueT,
          typename OffsetT,
          typename DecomposerT,
          typename KernelSource,
          typename KernelLauncherFactory,
          typename KernelNumItemsT = OffsetT>
struct dispatch_impl // NOLINT(cppcoreguidelines-pro-type-member-init)
{
  static constexpr bool keys_only = ::cuda::std::is_same_v<ValueT, NullType>;

  // The host cannot read a deferred number of items. It uses the upper bound for the temporary storage size and the
  // grid sizes. The kernels read the number of items, and blocks without items return immediately.
  static constexpr bool is_num_items_deferred = !::cuda::std::is_same_v<KernelNumItemsT, OffsetT>;

  void* d_temp_storage;
  size_t& temp_storage_bytes;
  DoubleBuffer<KeyT>& d_keys; // current buffer holds unsorted input keys, updated before returning to caller
  DoubleBuffer<ValueT>& d_values; // current buffer holds unsorted input keys, updated before returning to caller
  OffsetT num_items; // for a deferred number of items: the upper bound
  KernelNumItemsT kernel_num_items; // for an immediate number of items: equal to num_items
  int begin_bit; // the beginning least-significant bit index for key comparison
  int end_bit; // the one-past-the-end least-significant bit index for key comparison
  bool can_overwrite_source_buffer;
  cudaStream_t stream;
  DecomposerT decomposer;
  KernelSource kernel_source;
  KernelLauncherFactory launcher_factory;
  const experimental::DeviceDescription& device_descr;

  template <typename SingleTileKernelT>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t
  invoke_single_tile(SingleTileKernelT single_tile_kernel, RadixSortDownsweepPolicy policy)
  {
    // Return if the caller is simply requesting the size of the storage allocation
    if (d_temp_storage == nullptr)
    {
      temp_storage_bytes = 1;
      return cudaSuccess;
    }

    // Log single_tile_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "single_tile_kernel",
      1,
      1,
      1,
      policy.threads_per_block,
      0,
      stream,
      ", current bit: %d, bit_grain: %d",
      begin_bit,
      policy.radix_bits);

    // Invoke upsweep_kernel with same grid size as downsweep_kernel
    if (const auto error = CubDebug(
          launcher_factory(1, policy.threads_per_block, 0, stream)
            .doit(single_tile_kernel,
                  d_keys.Current(),
                  d_keys.Alternate(),
                  d_values.Current(),
                  d_values.Alternate(),
                  kernel_num_items,
                  begin_bit,
                  end_bit,
                  decomposer)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(::cudaPeekAtLastError()))
    {
      return error;
    }

    // Sync the stream if specified to flush runtime errors
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Update selector
    d_keys.selector ^= 1;
    d_values.selector ^= 1;

    return cudaSuccess;
  }

  // Copies a deferred number of items on the device. The host only knows the upper bound.
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t invoke_deferred_copy()
  {
    // can_overwrite_source_buffer == false here
    // Return the number of temporary bytes if requested
    if (d_temp_storage == nullptr)
    {
      temp_storage_bytes = 1;
      return cudaSuccess;
    }

    constexpr int copy_block_threads = 256;
    // Launch sufficient blocks to copy the upper bound of items in one sweep, but not more than the device can run at
    // the same time. The threads of all blocks stride over the actual items.
    constexpr int max_copy_blocks_per_sm = 8;
    const int max_copy_blocks            = max_copy_blocks_per_sm * static_cast<int>(device_descr.__max_sm_count());
    const int copy_blocks                = static_cast<int>(
      (::cuda::std::min) (::cuda::ceil_div(num_items, static_cast<OffsetT>(copy_block_threads)),
                          static_cast<OffsetT>(max_copy_blocks)));

    _CUB_LOG_KERNEL_LAUNCH("copy_kernel", copy_blocks, 1, 1, copy_block_threads, 0, stream, "");

    if (const auto error = CubDebug(
          launcher_factory(copy_blocks, copy_block_threads, 0, stream)
            .doit(kernel_source.RadixSortCopyKernel(),
                  d_keys.Current(),
                  d_keys.Alternate(),
                  d_values.Current(),
                  d_values.Alternate(),
                  kernel_num_items)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(cudaPeekAtLastError()))
    {
      return error;
    }

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    d_keys.selector ^= 1;
    d_values.selector ^= 1;

    return cudaSuccess;
  }

  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t invoke_copy()
  {
    // can_overwrite_source_buffer == false here
    // Return the number of temporary bytes if requested
    if (d_temp_storage == nullptr)
    {
      temp_storage_bytes = 1;
      return cudaSuccess;
    }

    // Copy keys
#ifdef CUB_DEBUG_LOG
    _CubLog("Invoking async copy of %lld keys on stream %lld\n", (long long) num_items, (long long) stream);
#else // CUB_DEBUG_LOG
    _CUB::detail::log("Invoking async copy of %lld keys on stream %lld\n", (long long) num_items, (long long) stream);
#endif // CUB_DEBUG_LOG
    if (const auto error = CubDebug(::cudaMemcpyAsync(
          d_keys.Alternate(), d_keys.Current(), num_items * kernel_source.KeySize(), cudaMemcpyDefault, stream)))
    {
      return error;
    }

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }
    d_keys.selector ^= 1;

    // Copy values if necessary
    if constexpr (!keys_only)
    {
#ifdef CUB_DEBUG_LOG
      _CubLog("Invoking async copy of %lld values on stream %lld\n", (long long) num_items, (long long) stream);
#else // CUB_DEBUG_LOG
      _CUB::detail::log(
        "Invoking async copy of %lld values on stream %lld\n", (long long) num_items, (long long) stream);
#endif // CUB_DEBUG_LOG
      if (const auto error = CubDebug(::cudaMemcpyAsync(
            d_values.Alternate(), d_values.Current(), num_items * kernel_source.ValueSize(), cudaMemcpyDefault, stream)))
      {
        return error;
      }

      if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
      {
        return error;
      }
    }
    d_values.selector ^= 1;

    return cudaSuccess;
  }

  template <typename PassConfigT>
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t invoke_pass(
    const KeyT* d_keys_in,
    KeyT* d_keys_out,
    const ValueT* d_values_in,
    ValueT* d_values_out,
    OffsetT* d_spine,
    int /*spine_length*/,
    int& current_bit,
    PassConfigT& pass_config)
  {
    const int pass_bits = (::cuda::std::min) (pass_config.radix_bits, end_bit - current_bit);

    // Log upsweep_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "upsweep_kernel",
      pass_config.even_share.grid_size,
      1,
      1,
      pass_config.upsweep_config.threads_per_block,
      0,
      stream,
      ", SM occupancy: %d, current bit: %d, bit_grain: %d",
      pass_config.upsweep_config.sm_occupancy,
      current_bit,
      pass_bits);

    // Spine length written by the upsweep kernel in the current pass.
    const int pass_spine_length = pass_config.even_share.grid_size * pass_config.radix_digits;

    // Invoke upsweep_kernel with same grid size as downsweep_kernel
    if (const auto error = CubDebug(
          launcher_factory(pass_config.even_share.grid_size, pass_config.upsweep_config.threads_per_block, 0, stream)
            .doit(pass_config.upsweep_kernel,
                  d_keys_in,
                  d_spine,
                  num_items,
                  current_bit,
                  pass_bits,
                  pass_config.even_share,
                  decomposer)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(::cudaPeekAtLastError()))
    {
      return error;
    }

    // Sync the stream if specified to flush runtime errors
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Log scan_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH("scan_kernel", 1, 1, 1, pass_config.scan_config.threads_per_block, 0, stream, "");

    // Invoke scan_kernel
    if (const auto error = CubDebug(launcher_factory(1, pass_config.scan_config.threads_per_block, 0, stream)
                                      .doit(pass_config.scan_kernel, d_spine, pass_spine_length)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(::cudaPeekAtLastError()))
    {
      return error;
    }

    // Sync the stream if specified to flush runtime errors
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Log downsweep_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "downsweep_kernel",
      pass_config.even_share.grid_size,
      1,
      1,
      pass_config.downsweep_config.threads_per_block,
      0,
      stream,
      ", SM occupancy: %d",
      pass_config.downsweep_config.sm_occupancy);

    // Invoke downsweep_kernel
    if (const auto error = CubDebug(
          launcher_factory(pass_config.even_share.grid_size, pass_config.downsweep_config.threads_per_block, 0, stream)
            .doit(pass_config.downsweep_kernel,
                  d_keys_in,
                  d_keys_out,
                  d_values_in,
                  d_values_out,
                  d_spine,
                  num_items,
                  current_bit,
                  pass_bits,
                  pass_config.even_share,
                  decomposer)))
    {
      return error;
    }

    // Check for failure to launch
    if (const auto error = CubDebug(::cudaPeekAtLastError()))
    {
      return error;
    }

    // Sync the stream if specified to flush runtime errors
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // Update current bit
    current_bit += pass_bits;

    return cudaSuccess;
  }

  template <typename UpsweepKernelT, typename ScanKernelT, typename DownsweepKernelT>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t invoke_passes(
    UpsweepKernelT upsweep_kernel,
    UpsweepKernelT alt_upsweep_kernel,
    ScanKernelT scan_kernel,
    DownsweepKernelT downsweep_kernel,
    DownsweepKernelT alt_downsweep_kernel,
    const RadixSortPolicy& policy)
  {
    // Init regular and alternate-digit kernel configurations
    pass_config<UpsweepKernelT, ScanKernelT, DownsweepKernelT, OffsetT> pc;
    pass_config<UpsweepKernelT, ScanKernelT, DownsweepKernelT, OffsetT> alt_pc;
    if (const auto error = pc.init(
          upsweep_kernel,
          scan_kernel,
          downsweep_kernel,
          device_descr,
          d_temp_storage,
          num_items,
          policy.downsweep.radix_bits,
          policy.upsweep,
          policy.scan,
          policy.downsweep,
          launcher_factory))
    {
      return error;
    }

    if (const auto error = alt_pc.init(
          alt_upsweep_kernel,
          scan_kernel,
          alt_downsweep_kernel,
          device_descr,
          d_temp_storage,
          num_items,
          policy.alt_downsweep.radix_bits,
          policy.alt_upsweep,
          policy.scan,
          policy.alt_downsweep,
          launcher_factory))
    {
      return error;
    }

    // Get maximum spine length
    const int max_grid_size = (::cuda::std::max) (pc.max_downsweep_grid_size, alt_pc.max_downsweep_grid_size);
    const int spine_length  = (max_grid_size * pc.radix_digits) + pc.scan_config.tile_size;

    // Temporary storage allocation requirements
    void* allocations[3]             = {};
    const size_t allocation_sizes[3] = {
      // bytes needed for privatized block digit histograms
      spine_length * sizeof(OffsetT),

      // bytes needed for 3rd keys buffer
      (can_overwrite_source_buffer) ? 0 : num_items * kernel_source.KeySize(),

      // bytes needed for 3rd values buffer
      (can_overwrite_source_buffer || keys_only) ? 0 : num_items * kernel_source.ValueSize(),
    };

    // Alias the temporary allocations from the single storage blob (or compute the necessary size of the blob)
    if (const auto error =
          CubDebug(_CUB::detail::alias_temporaries(d_temp_storage, temp_storage_bytes, allocations, allocation_sizes)))
    {
      return error;
    }

    // Return if the caller is simply requesting the size of the storage allocation
    if (d_temp_storage == nullptr)
    {
      return cudaSuccess;
    }

    // Pass planning.  Run passes of the alternate digit-size configuration until we have an even multiple of our
    // preferred digit size
    const int num_bits           = end_bit - begin_bit;
    int num_passes               = ::cuda::ceil_div(num_bits, pc.radix_bits);
    const bool is_num_passes_odd = num_passes & 1;
    const int max_alt_passes     = (num_passes * pc.radix_bits) - num_bits;
    const int alt_end_bit        = (::cuda::std::min) (end_bit, begin_bit + (max_alt_passes * alt_pc.radix_bits));

    // Alias the temporary storage allocations
    OffsetT* d_spine = static_cast<OffsetT*>(allocations[0]);

    DoubleBuffer<KeyT> d_keys_remaining_passes(
      (can_overwrite_source_buffer || is_num_passes_odd) ? d_keys.Alternate() : static_cast<KeyT*>(allocations[1]),
      (can_overwrite_source_buffer) ? d_keys.Current()
      : is_num_passes_odd           ? static_cast<KeyT*>(allocations[1])
                                    : d_keys.Alternate());

    DoubleBuffer<ValueT> d_values_remaining_passes(
      (can_overwrite_source_buffer || is_num_passes_odd) ? d_values.Alternate() : static_cast<ValueT*>(allocations[2]),
      (can_overwrite_source_buffer) ? d_values.Current()
      : is_num_passes_odd           ? static_cast<ValueT*>(allocations[2])
                                    : d_values.Alternate());

    // Run first pass, consuming from the input's current buffers
    int current_bit = begin_bit;
    if (const auto error = CubDebug(invoke_pass(
          d_keys.Current(),
          d_keys_remaining_passes.Current(),
          d_values.Current(),
          d_values_remaining_passes.Current(),
          d_spine,
          spine_length,
          current_bit,
          (current_bit < alt_end_bit) ? alt_pc : pc)))
    {
      return error;
    }

    // Run remaining passes
    while (current_bit < end_bit)
    {
      if (const auto error = CubDebug(invoke_pass(
            d_keys_remaining_passes.d_buffers[d_keys_remaining_passes.selector],
            d_keys_remaining_passes.d_buffers[d_keys_remaining_passes.selector ^ 1],
            d_values_remaining_passes.d_buffers[d_keys_remaining_passes.selector],
            d_values_remaining_passes.d_buffers[d_keys_remaining_passes.selector ^ 1],
            d_spine,
            spine_length,
            current_bit,
            (current_bit < alt_end_bit) ? alt_pc : pc)))
      {
        return error;
      }

      // Invert selectors
      d_keys_remaining_passes.selector ^= 1;
      d_values_remaining_passes.selector ^= 1;
    }

    // Update selector
    if (!can_overwrite_source_buffer)
    {
      num_passes = 1; // Sorted data always ends up in the other vector
    }

    d_keys.selector   = (d_keys.selector + num_passes) & 1;
    d_values.selector = (d_values.selector + num_passes) & 1;

    return cudaSuccess;
  }

  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t invoke_onesweep(RadixSortPolicy policy)
  {
    // PortionOffsetT is used for offsets within a portion, and must be signed.
    using PortionOffsetT = int;
    using AtomicOffsetT  = PortionOffsetT;

    // compute temporary storage size
    const int radix_bits                = policy.onesweep.radix_bits;
    const int radix_digits              = 1 << radix_bits;
    const int onesweep_items_per_thread = policy.onesweep.items_per_thread;
    const int onesweep_block_threads    = policy.onesweep.threads_per_block;
    const int onesweep_tile_items       = onesweep_items_per_thread * onesweep_block_threads;
    // portions handle inputs with >=2**30 elements, due to the way lookback works
    // for testing purposes, one portion is <= 2**28 elements
    const PortionOffsetT portion_size   = ((1 << 28) - 1) / onesweep_tile_items * onesweep_tile_items;
    const int num_passes                = ::cuda::ceil_div(end_bit - begin_bit, radix_bits);
    OffsetT num_portions                = static_cast<OffsetT>(::cuda::ceil_div(num_items, portion_size));
    const PortionOffsetT max_num_blocks = ::cuda::ceil_div(
      static_cast<int>((::cuda::std::min) (num_items, static_cast<OffsetT>(portion_size))), onesweep_tile_items);

    const size_t value_size = keys_only ? 0 : kernel_source.ValueSize();

    // No input limits the upper bound of a deferred number of items, so the sizes below can overflow. The limit for
    // each size also keeps their sum representable.
    constexpr size_t max_allocation_size = (::cuda::std::numeric_limits<size_t>::max)() / 8;
    bool are_sizes_representable         = true;
    const auto checked_mul               = [&](size_t lhs, size_t rhs) -> size_t {
      const auto product      = ::cuda::mul_overflow(lhs, rhs);
      are_sizes_representable = are_sizes_representable && !product.overflow && product.value <= max_allocation_size;
      return product.value;
    };
    const size_t num_counters    = checked_mul(static_cast<size_t>(num_portions), static_cast<size_t>(num_passes));
    const size_t num_extra_items = can_overwrite_source_buffer || num_passes <= 1 ? 0 : static_cast<size_t>(num_items);

    const size_t allocation_sizes[] = {
      // bins
      checked_mul(checked_mul(num_counters, static_cast<size_t>(radix_digits)), sizeof(OffsetT)),
      // lookback
      static_cast<size_t>(max_num_blocks) * radix_digits * sizeof(AtomicOffsetT),
      // extra key buffer
      checked_mul(num_extra_items, kernel_source.KeySize()),
      // extra value buffer
      checked_mul(num_extra_items, value_size),
      // counters
      checked_mul(num_counters, sizeof(AtomicOffsetT)),
    };
    if (!are_sizes_representable)
    {
      return CubDebug(cudaErrorInvalidValue);
    }
    constexpr int num_allocations      = sizeof(allocation_sizes) / sizeof(allocation_sizes[0]);
    void* allocations[num_allocations] = {};
    if (const auto error = _CUB::detail::alias_temporaries<num_allocations>(
          d_temp_storage, temp_storage_bytes, allocations, allocation_sizes))
    {
      return error;
    }

    // just return if no temporary storage is provided
    if (d_temp_storage == nullptr)
    {
      return cudaSuccess;
    }

    OffsetT* d_bins           = (OffsetT*) allocations[0]; // NOLINT(misc-const-correctness)
    AtomicOffsetT* d_lookback = (AtomicOffsetT*) allocations[1];
    KeyT* d_keys_tmp2         = (KeyT*) allocations[2];
    ValueT* d_values_tmp2     = (ValueT*) allocations[3];
    AtomicOffsetT* d_ctrs     = (AtomicOffsetT*) allocations[4]; // NOLINT(misc-const-correctness)

    constexpr OffsetT pdl_max_items = static_cast<OffsetT>(1) << 24;
    const bool use_pdl =
      num_items <= pdl_max_items && device_descr.__compute_capability() >= ::cuda::compute_capability{9, 0};

    const size_t num_counter_items = static_cast<size_t>(num_portions) * num_passes;
    const size_t num_bin_items     = static_cast<size_t>(num_passes) * radix_digits;
    const int num_sms              = static_cast<int>(device_descr.__max_sm_count());
    const int histo_block_threads  = policy.histogram.threads_per_block;
    int histo_blocks_per_sm        = 1;
    auto histogram_kernel          = kernel_source.RadixSortHistogramKernel();

    if (const auto error = CubDebug(device_descr.__occupancy(
          histogram_kernel, launcher_factory, d_temp_storage, histo_block_threads, 0, histo_blocks_per_sm)))
    {
      return error;
    }

    // log histogram_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "histogram_kernel",
      histo_blocks_per_sm * num_sms,
      1,
      1,
      histo_block_threads,
      0,
      stream,
      ", SM occupancy: %d, bit_grain: %d",
      histo_blocks_per_sm,
      policy.histogram.radix_bits);

    // exclusive sums to determine starts
    const int scan_block_threads = policy.exclusive_sum.threads_per_block;

    // log exclusive_sum_kernel configuration
    _CUB_LOG_KERNEL_LAUNCH(
      "exclusive_sum_kernel",
      num_passes,
      1,
      1,
      scan_block_threads,
      0,
      stream,
      ", bit_grain: %d",
      policy.exclusive_sum.radix_bits);

    // Initialization is intentionally adjacent to the histogram launch. For the PDL path, this avoids consuming the
    // short init kernel's runtime in host-side launch setup work before the dependent histogram is submitted.
    {
      constexpr int init_startup_threads = 256;
      const size_t num_init_items        = (::cuda::std::max) (num_counter_items, num_bin_items);
      const int init_startup_blocks =
        static_cast<int>(::cuda::ceil_div(num_init_items, static_cast<size_t>(init_startup_threads)));

      _CUB_LOG_KERNEL_LAUNCH(
        "init_bins_and_counters_kernel", init_startup_blocks, 1, 1, init_startup_threads, 0, stream, "");

      if (const auto error = CubDebug(
            launcher_factory(init_startup_blocks, init_startup_threads, 0, stream, use_pdl)
              .doit(
                kernel_source.RadixSortInitBinsAndCountersKernel(), d_ctrs, num_counter_items, d_bins, num_bin_items)))
      {
        return error;
      }
    }

    if (const auto error = CubDebug(
          launcher_factory(histo_blocks_per_sm * num_sms, histo_block_threads, 0, stream, use_pdl)
            .doit(histogram_kernel, d_bins, d_keys.Current(), kernel_num_items, begin_bit, end_bit, decomposer)))
    {
      return error;
    }

    if (const auto error = CubDebug(launcher_factory(num_passes, scan_block_threads, 0, stream, use_pdl)
                                      .doit(kernel_source.RadixSortExclusiveSumKernel(), d_bins)))
    {
      return error;
    }

    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }

    // use the other buffer if no overwrite is allowed
    KeyT* d_keys_tmp     = d_keys.Alternate();
    ValueT* d_values_tmp = d_values.Alternate();
    if (!can_overwrite_source_buffer && num_passes % 2 == 0)
    {
      d_keys.d_buffers[1]   = d_keys_tmp2;
      d_values.d_buffers[1] = d_values_tmp2;
    }

    for (int current_bit = begin_bit, pass = 0; current_bit < end_bit; current_bit += radix_bits, ++pass)
    {
      const int num_bits = (::cuda::std::min) (end_bit - current_bit, radix_bits);
      for (OffsetT portion = 0; portion < num_portions; ++portion)
      {
        const PortionOffsetT portion_num_items = static_cast<PortionOffsetT>(
          (::cuda::std::min) (num_items - (portion * portion_size), static_cast<OffsetT>(portion_size)));

        const PortionOffsetT num_blocks = ::cuda::ceil_div(portion_num_items, onesweep_tile_items);
        const size_t num_lookback_items = static_cast<size_t>(num_blocks) * radix_digits;

        if (use_pdl)
        {
          constexpr int init_lookback_threads = 256;
          const int init_lookback_blocks =
            static_cast<int>(::cuda::ceil_div(num_lookback_items, static_cast<size_t>(init_lookback_threads)));

          if (const auto error = CubDebug(
                launcher_factory(init_lookback_blocks, init_lookback_threads, 0, stream, use_pdl)
                  .doit(
                    kernel_source.RadixSortInitLookbackKernel(), d_lookback, num_lookback_items, d_lookback, size_t{0})))
          {
            return error;
          }
        }
        else
        {
          if (const auto error =
                CubDebug(::cudaMemsetAsync(d_lookback, 0, num_lookback_items * sizeof(AtomicOffsetT), stream)))
          {
            return error;
          }
        }

        // log onesweep_kernel configuration
        _CUB_LOG_KERNEL_LAUNCH(
          "onesweep_kernel",
          num_blocks,
          1,
          1,
          onesweep_block_threads,
          0,
          stream,
          ", current bit: %d, bit_grain: %d, portion: %d/%d",
          current_bit,
          num_bits,
          static_cast<int>(portion),
          static_cast<int>(num_portions));

        auto onesweep_kernel = kernel_source.RadixSortOnesweepKernel();

        // For a deferred number of items, portion_num_items and num_blocks are upper bounds. The kernel computes the
        // number of items in the portion, and blocks without items return immediately. The portion can start after
        // the end of the input, so the kernel advances the input pointers only if the portion has items.
        const auto kernel_portion_num_items = [&] {
          if constexpr (is_num_items_deferred)
          {
            return deferred_portion_num_items<KernelNumItemsT, OffsetT, PortionOffsetT>{
              kernel_num_items, static_cast<OffsetT>(portion * portion_size), portion_num_items};
          }
          else
          {
            return portion_num_items;
          }
        }();
        const OffsetT input_offset = [&]() -> OffsetT {
          if constexpr (is_num_items_deferred)
          {
            return 0;
          }
          else
          {
            return portion * portion_size;
          }
        }();

        if (const auto error = CubDebug(
              launcher_factory(num_blocks, onesweep_block_threads, 0, stream, use_pdl)
                .doit(
                  onesweep_kernel,
                  d_lookback,
                  d_ctrs + (portion * num_passes) + pass,
                  portion < num_portions - 1 ? d_bins + ((((portion + 1) * num_passes) + pass) * radix_digits) : nullptr,
                  d_bins + (((portion * num_passes) + pass) * radix_digits),
                  d_keys.Alternate(),
                  kernel_source.AdvanceKeys(d_keys.Current(), input_offset),
                  d_values.Alternate(),
                  kernel_source.AdvanceValues(d_values.Current(), input_offset),
                  kernel_portion_num_items,
                  current_bit,
                  num_bits,
                  decomposer)))
        {
          return error;
        }

        if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
        {
          return error;
        }
      }

      // use the temporary buffers if no overwrite is allowed
      if (!can_overwrite_source_buffer && pass == 0)
      {
        d_keys   = num_passes % 2 == 0 ? DoubleBuffer<KeyT>(d_keys_tmp, d_keys_tmp2)
                                       : DoubleBuffer<KeyT>(d_keys_tmp2, d_keys_tmp);
        d_values = num_passes % 2 == 0 ? DoubleBuffer<ValueT>(d_values_tmp, d_values_tmp2)
                                       : DoubleBuffer<ValueT>(d_values_tmp2, d_values_tmp);
      }
      d_keys.selector ^= 1;
      d_values.selector ^= 1;
    }

    return cudaSuccess;
  }

  template <typename PolicyGetter>
  CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t invoke(PolicyGetter policy_getter)
  {
    CUB_DETAIL_CONSTEXPR_ISH auto policy = policy_getter();

    // Return if empty problem, or if no bits to sort and double-buffering is used
    if (num_items == 0 || (begin_bit == end_bit && can_overwrite_source_buffer))
    {
      if (d_temp_storage == nullptr)
      {
        temp_storage_bytes = 1;
      }
      return cudaSuccess;
    }

    // Check if simple copy suffices (can_overwrite_source_buffer == false at this point)
    if (begin_bit == end_bit)
    {
      if constexpr (is_num_items_deferred)
      {
        return invoke_deferred_copy();
      }
      else
      {
        bool has_uva = false;
        if (const auto error = _CUB::detail::HasUVA(has_uva))
        {
          return error;
        }
        if (has_uva)
        {
          return invoke_copy();
        }
      }
    }

    // Force kernel code-generation in all compiler passes
    if (num_items <= (static_cast<OffsetT>(policy.single_tile.threads_per_block) * policy.single_tile.items_per_thread))
    {
      // Small, single tile size
      return invoke_single_tile(kernel_source.RadixSortSingleTileKernel(), policy.single_tile);
    }

    // Only onesweep supports a deferred number of items. The upsweep and downsweep kernels need the number of items
    // on the host to divide the items between their blocks. This is a compile-time check, so it also applies if the
    // upper bound uses the single-tile path above.
    if constexpr (is_num_items_deferred)
    {
      static_assert(PolicyGetter{}().algorithm == RadixSortAlgorithm::onesweep,
                    "cub::DeviceRadixSort with a deferred num_items requires a tuning policy selecting "
                    "cub::RadixSortAlgorithm::onesweep");
    }

#if _CCCL_COMPILER(GCC, <, 10)
    // gcc 7-9 fail to use `policy` in a constant expression, so we just compute it again inplace
    if CUB_DETAIL_CONSTEXPR_ISH (PolicyGetter{}().algorithm == RadixSortAlgorithm::onesweep)
    {
      CUB_DETAIL_STATIC_ISH_ASSERT(PolicyGetter{}().onesweep.min_blocks_per_sm >= 0,
                                   "RadixSortPolicy: onesweep.min_blocks_per_sm must be nonnegative");
      return invoke_onesweep(policy);
    }
#else // _CCCL_COMPILER(GCC, <, 10)
    if CUB_DETAIL_CONSTEXPR_ISH (policy.algorithm == RadixSortAlgorithm::onesweep)
    {
      CUB_DETAIL_STATIC_ISH_ASSERT(
        policy.onesweep.min_blocks_per_sm >= 0, "RadixSortPolicy: onesweep.min_blocks_per_sm must be nonnegative");
      return invoke_onesweep(policy);
    }
#endif // _CCCL_COMPILER(GCC, <, 10)
    else
    {
      return invoke_passes(
        kernel_source.RadixSortUpsweepKernel(),
        kernel_source.RadixSortAltUpsweepKernel(),
        kernel_source.DeviceRadixSortScanBinsKernel(),
        kernel_source.RadixSortDownsweepKernel(),
        kernel_source.RadixSortAltDownsweepKernel(),
        policy);
    }
  }
};

// NumItemsT is the offset type, or a cuda::args::deferred that wraps the source of the number of items
template <SortOrder Order,
          typename KeyT,
          typename ValueT,
          typename NumItemsT,
          typename DecomposerT    = identity_decomposer_t,
          typename PolicySelector = policy_selector_from_types<KeyT,
                                                               ValueT,
                                                               _CUB::detail::num_items_offset_t<NumItemsT>,
                                                               ::cuda::args::__is_deferred_v<NumItemsT>>,
          typename KernelSource   = DeviceRadixSortKernelSource<
            PolicySelector,
            Order,
            KeyT,
            ValueT,
            _CUB::detail::num_items_offset_t<NumItemsT>,
            DecomposerT,
            _CUB::detail::parameter_from_host_t<_CUB::detail::num_items_offset_t<NumItemsT>, NumItemsT>>,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t dispatch(
  void* d_temp_storage,
  size_t& temp_storage_bytes,
  DoubleBuffer<KeyT>& d_keys,
  DoubleBuffer<ValueT>& d_values,
  NumItemsT num_items,
  int begin_bit,
  int end_bit,
  bool can_overwrite_source_buffer,
  cudaStream_t stream,
  const experimental::RunsOn& runs_on,
  DecomposerT decomposer                 = {},
  PolicySelector policy_selector         = {},
  KernelSource kernel_source             = {},
  KernelLauncherFactory launcher_factory = {})
{
  using offset_t           = _CUB::detail::num_items_offset_t<NumItemsT>;
  using kernel_num_items_t = _CUB::detail::parameter_from_host_t<offset_t, NumItemsT>;

  // The host computes the temporary storage size and the grid sizes. It cannot read a deferred number of items.
  static_assert(!::cuda::args::__is_deferred_v<NumItemsT> || ::cuda::args::__traits<NumItemsT>::has_bounds,
                "cub::DeviceRadixSort requires an upper bound for a deferred num_items, for example: "
                "cuda::args::deferred{d_num_items, cuda::args::bounds(min_num_items, max_num_items)}");

  experimental::DeviceDescription description;

  if (const auto error = CubDebug(runs_on.concrete_description(launcher_factory, d_temp_storage, description)))
  {
    return error;
  }

  const auto cc = description.__compute_capability();

  _CUB::detail::log_dispatch("DeviceRadixSort", cc, policy_selector(cc));

  const kernel_num_items_t kernel_num_items = _CUB::detail::make_num_items_kernel_arg(num_items);

  dispatch_impl<KeyT, ValueT, offset_t, DecomposerT, KernelSource, KernelLauncherFactory, kernel_num_items_t> impl{
    d_temp_storage,
    temp_storage_bytes,
    d_keys,
    d_values,
    _CUB::detail::num_items_upper_bound(num_items),
    kernel_num_items,
    begin_bit,
    end_bit,
    can_overwrite_source_buffer,
    stream,
    decomposer,
    kernel_source,
    launcher_factory,
    description};

  return _CUB::detail::dispatch_compute_cap(policy_selector, cc, [&](auto policy_getter) {
    return impl.invoke(policy_getter);
  });
}
} // namespace detail::radix_sort

CUB_NAMESPACE_END

_CCCL_DIAG_POP
