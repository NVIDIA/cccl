// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/agent/agent_radix_sort_downsweep.cuh>
#include <cub/agent/agent_radix_sort_histogram.cuh>
#include <cub/agent/agent_radix_sort_onesweep.cuh>
#include <cub/agent/agent_radix_sort_upsweep.cuh>
#include <cub/agent/agent_scan.cuh>
#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_radix_rank.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/radix_rank_sort_operations.cuh>
#include <cub/detail/constant.cuh>
#include <cub/detail/deferred_parameter.cuh>
#include <cub/detail/delay_constructor.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/tuning/tuning_radix_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_scan.cuh>
#include <cub/grid/grid_even_share.cuh>
#include <cub/grid/grid_mapping.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_macro.cuh> // suppresses kernel visibility warnings
#include <cub/util_namespace.cuh>

#include <cuda/__warp/warp_shuffle.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__type_traits/is_same.h>

CUB_NAMESPACE_BEGIN

/******************************************************************************
 * Kernel entry points
 *****************************************************************************/

namespace detail::radix_sort
{
/**
 * @brief Upsweep digit-counting kernel entry point (multi-block).
 *        Computes privatized digit histograms, one per block.
 *
 * @tparam AltDigitBits
 *   Whether or not to use the alternate (lower-bits) policy
 *
 * @tparam SortOrder
 *   Whether to sort in ascending or descending order
 *
 * @tparam KeyT
 *   Key type
 *
 * @tparam OffsetT
 *   Signed integer type for global offsets
 *
 * @param[in] d_keys
 *   Input keys buffer
 *
 * @param[out] d_spine
 *   Privatized (per block) digit histograms (striped, i.e., 0s counts from each block,
 *   then 1s counts from each block, etc.)
 *
 * @param[in] num_items
 *   Total number of input data items
 *
 * @param[in] current_bit
 *   Bit position of current radix digit
 *
 * @param[in] num_bits
 *   Number of bits of current radix digit
 *
 * @param[in] even_share
 *   Even-share descriptor for mapan equal number of tiles onto each thread block
 */
template <typename PolicySelector,
          bool AltDigitBits,
          SortOrder Order,
          typename KeyT,
          typename OffsetT,
          typename DecomposerT = detail::identity_decomposer_t>
__launch_bounds__(int(AltDigitBits ? _CUB::detail::current_policy<PolicySelector>().alt_upsweep.threads_per_block
                                   : _CUB::detail::current_policy<PolicySelector>().upsweep.threads_per_block))
  _CCCL_KERNEL_ATTRIBUTES void DeviceRadixSortUpsweepKernel(
    const KeyT* const d_keys,
    OffsetT* const d_spine,
    const OffsetT /*num_items*/,
    const int current_bit,
    const int num_bits,
    GridEvenShare<OffsetT> even_share,
    const DecomposerT decomposer = {})
{
  static constexpr RadixSortPolicy policy                       = _CUB::detail::current_policy<PolicySelector>();
  static constexpr RadixSortUpsweepPolicy active_upsweep_policy = AltDigitBits ? policy.alt_upsweep : policy.upsweep;
  static constexpr RadixSortDownsweepPolicy active_downsweep_policy =
    AltDigitBits ? policy.alt_downsweep : policy.downsweep;

  // The digit counts written to the spine must use the digit layout the downsweep kernel of the same pass expects
  static_assert(active_upsweep_policy.radix_bits == active_downsweep_policy.radix_bits,
                "RadixSortPolicy: upsweep.radix_bits must equal downsweep.radix_bits and alt_upsweep.radix_bits must "
                "equal alt_downsweep.radix_bits");

  static constexpr int TILE_ITEMS =
    (::cuda::std::max) (active_upsweep_policy.threads_per_block * active_upsweep_policy.items_per_thread,
                        active_downsweep_policy.threads_per_block * active_downsweep_policy.items_per_thread);

  using ActiveUpsweepPolicyT = detail::agent_radix_sort_upsweep_policy<
    active_upsweep_policy.threads_per_block,
    active_upsweep_policy.items_per_thread,
    void,
    active_upsweep_policy.load_modifier,
    active_upsweep_policy.radix_bits,
    NoScaling<active_upsweep_policy.threads_per_block, active_upsweep_policy.items_per_thread>>;

  // Parameterize AgentRadixSortUpsweep type for the current configuration
  using AgentRadixSortUpsweepT =
    detail::radix_sort::AgentRadixSortUpsweep<ActiveUpsweepPolicyT, KeyT, OffsetT, DecomposerT>;

  // Shared memory storage
  __shared__ typename AgentRadixSortUpsweepT::TempStorage temp_storage;

  // Initialize GRID_MAPPING_RAKE even-share descriptor for this thread block
  even_share.template BlockInit<TILE_ITEMS, GRID_MAPPING_RAKE>();

  AgentRadixSortUpsweepT upsweep(temp_storage, d_keys, current_bit, num_bits, decomposer);

  upsweep.ProcessRegion(even_share.block_offset, even_share.block_end);

  __syncthreads();

  // Write out digit counts (striped)
  upsweep.template ExtractCounts<Order == SortOrder::Descending>(d_spine, gridDim.x, blockIdx.x);
}

/**
 * @brief Spine scan kernel entry point (single-block).
 *        Computes an exclusive prefix sum over the privatized digit histograms
 *
 * @tparam OffsetT
 *   Signed integer type for global offsets
 *
 * @param[in,out] d_spine
 *   Privatized (per block) digit histograms (striped, i.e., 0s counts from each block,
 *   then 1s counts from each block, etc.)
 *
 * @param[in] num_counts
 *   Total number of bin-counts
 */
template <typename PolicySelector, typename OffsetT>
__launch_bounds__(_CUB::detail::current_policy<PolicySelector>().scan.lookback.threads_per_block, 1)
  _CCCL_KERNEL_ATTRIBUTES void RadixSortScanBinsKernel(OffsetT* const d_spine, const int num_counts)
{
  static constexpr ScanPolicy active_policy = _CUB::detail::current_policy<PolicySelector>().scan;
  static_assert(active_policy.algorithm == ScanAlgorithm::lookback);
  static constexpr ScanLookbackPolicy policy = active_policy.lookback;
  using ScanPolicy                           = agent_scan_policy<
    0,
    0,
    void,
    policy.load_algorithm,
    policy.load_modifier,
    policy.store_algorithm,
    policy.scan_algorithm,
    NoScaling<policy.threads_per_block, policy.items_per_thread>,
    delay_constructor_t<policy.lookback_delay.kind, policy.lookback_delay.delay, policy.lookback_delay.l2_write_latency>>;

  // Parameterize the AgentScan type for the current configuration
  using AgentScanT = scan::AgentScan<ScanPolicy, OffsetT*, OffsetT*, ::cuda::std::plus<>, OffsetT, OffsetT, OffsetT>;

  // Shared memory storage
  __shared__ typename AgentScanT::TempStorage temp_storage;

  // Block scan instance
  AgentScanT block_scan(temp_storage, d_spine, d_spine, ::cuda::std::plus<>{}, OffsetT(0));

  // Process full input tiles
  int block_offset = 0;
  BlockScanRunningPrefixOp<OffsetT, ::cuda::std::plus<>> prefix_op(0, ::cuda::std::plus<>{});
  while (block_offset + AgentScanT::TILE_ITEMS <= num_counts)
  {
    block_scan.template ConsumeTile<false, false>(block_offset, prefix_op);
    block_offset += AgentScanT::TILE_ITEMS;
  }

  // Process the remaining partial tile (if any).
  if (block_offset < num_counts)
  {
    block_scan.template ConsumeTile<false, true>(block_offset, prefix_op, num_counts - block_offset);
  }
}

/**
 * @brief Downsweep pass kernel entry point (multi-block).
 *        Scatters keys (and values) into corresponding bins for the current digit place.
 *
 * @tparam AltDigitBits
 *   Whether or not to use the alternate (lower-bits) policy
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
 * @param[in] d_keys_in
 *   Input keys buffer
 *
 * @param[in] d_keys_out
 *   Output keys buffer
 *
 * @param[in] d_values_in
 *   Input values buffer
 *
 * @param[in] d_values_out
 *   Output values buffer
 *
 * @param[in] d_spine
 *   Scan of privatized (per block) digit histograms (striped, i.e., 0s counts from each block,
 *   then 1s counts from each block, etc.)
 *
 * @param[in] num_items
 *   Total number of input data items
 *
 * @param[in] current_bit
 *   Bit position of current radix digit
 *
 * @param[in] num_bits
 *   Number of bits of current radix digit
 *
 * @param[in] even_share
 *   Even-share descriptor for mapan equal number of tiles onto each thread block
 */
template <typename PolicySelector,
          bool AltDigitBits,
          SortOrder Order,
          typename KeyT,
          typename ValueT,
          typename OffsetT,
          typename DecomposerT = detail::identity_decomposer_t>
__launch_bounds__(int(AltDigitBits ? _CUB::detail::current_policy<PolicySelector>().alt_downsweep.threads_per_block
                                   : _CUB::detail::current_policy<PolicySelector>().downsweep.threads_per_block))
  _CCCL_KERNEL_ATTRIBUTES void DeviceRadixSortDownsweepKernel(
    const KeyT* const d_keys_in,
    KeyT* const d_keys_out,
    const ValueT* const d_values_in,
    ValueT* const d_values_out,
    OffsetT* const d_spine,
    const OffsetT num_items,
    const int current_bit,
    const int num_bits,
    GridEvenShare<OffsetT> even_share,
    const DecomposerT decomposer = {})
{
  static constexpr RadixSortPolicy policy = _CUB::detail::current_policy<PolicySelector>();

  static constexpr RadixSortUpsweepPolicy active_upsweep_policy = AltDigitBits ? policy.alt_upsweep : policy.upsweep;
  static constexpr RadixSortDownsweepPolicy active_downsweep_policy =
    AltDigitBits ? policy.alt_downsweep : policy.downsweep;

  // The pass planning in the dispatch runs ceil(num_bits / downsweep.radix_bits) passes in total, using alternate
  // passes to sort the excess bits. This only adds up if each alternate pass sorts at most one bit less.
  static_assert(policy.alt_downsweep.radix_bits == policy.downsweep.radix_bits
                  || policy.alt_downsweep.radix_bits == policy.downsweep.radix_bits - 1,
                "RadixSortPolicy: alt_downsweep.radix_bits must equal downsweep.radix_bits or be one less");

  static constexpr int TILE_ITEMS =
    (::cuda::std::max) (active_upsweep_policy.threads_per_block * active_upsweep_policy.items_per_thread,
                        active_downsweep_policy.threads_per_block * active_downsweep_policy.items_per_thread);

  using ActiveDownsweepPolicyT = detail::agent_radix_sort_downsweep_policy<
    active_downsweep_policy.threads_per_block,
    active_downsweep_policy.items_per_thread,
    void,
    active_downsweep_policy.load_algorithm,
    active_downsweep_policy.load_modifier,
    active_downsweep_policy.rank_algorithm,
    active_downsweep_policy.scan_algorithm,
    active_downsweep_policy.radix_bits,
    NoScaling<active_downsweep_policy.threads_per_block, active_downsweep_policy.items_per_thread>>;

  // Parameterize AgentRadixSortDownsweep type for the current configuration
  using AgentRadixSortDownsweepT = radix_sort::
    AgentRadixSortDownsweep<ActiveDownsweepPolicyT, Order == SortOrder::Descending, KeyT, ValueT, OffsetT, DecomposerT>;

  // Shared memory storage
  __shared__ typename AgentRadixSortDownsweepT::TempStorage temp_storage;

  // Initialize even-share descriptor for this thread block
  even_share.template BlockInit<TILE_ITEMS, GRID_MAPPING_RAKE>();

  // Process input tiles
  AgentRadixSortDownsweepT(
    temp_storage, num_items, d_spine, d_keys_in, d_keys_out, d_values_in, d_values_out, current_bit, num_bits, decomposer)
    .ProcessRegion(even_share.block_offset, even_share.block_end);
}

/**
 * @brief Single pass kernel entry point (single-block).
 *        Fully sorts a tile of input.
 *
 * @tparam SortOrder
 *   Whether or not to use the alternate (lower-bits) policy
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
 * @param[in] d_keys_in
 *   Input keys buffer
 *
 * @param[in] d_keys_out
 *   Output keys buffer
 *
 * @param[in] d_values_in
 *   Input values buffer
 *
 * @param[in] d_values_out
 *   Output values buffer
 *
 * @param[in] kernel_num_items
 *   Total number of input data items, or the source of a deferred number of items that is read on the device
 *
 * @param[in] current_bit
 *   Bit position of current radix digit
 *
 * @param[in] end_bit
 *   The past-the-end (most-significant) bit index needed for key comparison
 */
template <typename PolicySelector,
          SortOrder Order,
          typename KeyT,
          typename ValueT,
          typename OffsetT,
          typename DecomposerT     = identity_decomposer_t,
          typename KernelNumItemsT = OffsetT>
__launch_bounds__(_CUB::detail::current_policy<PolicySelector>().single_tile.threads_per_block, 1)
  _CCCL_KERNEL_ATTRIBUTES void DeviceRadixSortSingleTileKernel(
    const KeyT* const d_keys_in,
    KeyT* const d_keys_out,
    const ValueT* const d_values_in,
    ValueT* const d_values_out,
    const KernelNumItemsT kernel_num_items,
    const int current_bit,
    const int end_bit,
    const DecomposerT decomposer = {})
{
  OffsetT num_items = _CUB::detail::parameter_from_device<OffsetT>(kernel_num_items);
  if constexpr (!::cuda::std::is_same_v<KernelNumItemsT, OffsetT>)
  {
    if (num_items == 0)
    {
      return;
    }
  }

  // Constants
  static constexpr RadixSortPolicy policy = _CUB::detail::current_policy<PolicySelector>();
  static constexpr int BLOCK_THREADS      = policy.single_tile.threads_per_block;
  static constexpr int ITEMS_PER_THREAD   = policy.single_tile.items_per_thread;
  static constexpr bool KEYS_ONLY         = ::cuda::std::is_same_v<ValueT, NullType>;

  // BlockRadixSort type
  using BlockRadixSortT =
    BlockRadixSort<KeyT,
                   BLOCK_THREADS,
                   ITEMS_PER_THREAD,
                   ValueT,
                   policy.single_tile.radix_bits,
                   (policy.single_tile.rank_algorithm == RADIX_RANK_MEMOIZE),
                   policy.single_tile.scan_algorithm>;

  // BlockRadixSort::SortBlockedToStriped only sorts stably if the items are loaded in a blocked arrangement
  static_assert(policy.single_tile.load_algorithm != BLOCK_LOAD_STRIPED,
                "RadixSortPolicy: single_tile.load_algorithm must not be BLOCK_LOAD_STRIPED, since sorting requires a "
                "blocked arrangement");

  // BlockLoad type (keys)
  using BlockLoadKeys = BlockLoad<KeyT, BLOCK_THREADS, ITEMS_PER_THREAD, policy.single_tile.load_algorithm>;

  // BlockLoad type (values)
  using BlockLoadValues = BlockLoad<ValueT, BLOCK_THREADS, ITEMS_PER_THREAD, policy.single_tile.load_algorithm>;

  // Unsigned word for key bits
  using traits           = detail::radix::traits_t<KeyT>;
  using bit_ordered_type = typename traits::bit_ordered_type;

  // Shared memory storage
  __shared__ union TempStorage
  {
    typename BlockRadixSortT::TempStorage sort;
    typename BlockLoadKeys::TempStorage load_keys;
    typename BlockLoadValues::TempStorage load_values;

  } temp_storage;

  // Keys and values for the block
  KeyT keys[ITEMS_PER_THREAD];
  ValueT values[ITEMS_PER_THREAD];

  // Get default (min/max) value for out-of-bounds keys
  bit_ordered_type default_key_bits =
    Order == SortOrder::Descending ? traits::min_raw_binary_key(decomposer) : traits::max_raw_binary_key(decomposer);

  KeyT default_key = reinterpret_cast<KeyT&>(default_key_bits);

  // Load keys
  BlockLoadKeys(temp_storage.load_keys).Load(d_keys_in, keys, num_items, default_key);

  __syncthreads();

  // Load values
  if (!KEYS_ONLY)
  {
    // Register pressure work-around: moving num_items through shfl prevents compiler
    // from reusing guards/addressing from prior guarded loads
    num_items = ::cuda::device::warp_shuffle_idx(num_items, 0);

    BlockLoadValues(temp_storage.load_values).Load(d_values_in, values, num_items);

    __syncthreads();
  }

  // Sort tile
  BlockRadixSortT(temp_storage.sort)
    .SortBlockedToStriped(
      keys,
      values,
      current_bit,
      end_bit,
      bool_constant_v<Order == SortOrder::Descending>,
      bool_constant_v<KEYS_ONLY>,
      decomposer);

  // Store keys and values
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int ITEM = 0; ITEM < ITEMS_PER_THREAD; ++ITEM)
  {
    const int item_offset = (ITEM * BLOCK_THREADS) + threadIdx.x;
    if (item_offset < num_items)
    {
      d_keys_out[item_offset] = keys[ITEM];
      if (!KEYS_ONLY)
      {
        d_values_out[item_offset] = values[ITEM];
      }
    }
  }
}

/******************************************************************************
 * Onesweep kernels
 ******************************************************************************/

/**
 * Kernel for computing multiple histograms
 */

/**
 * Histogram kernel
 */
template <typename PolicySelector,
          SortOrder Order,
          typename KeyT,
          typename OffsetT,
          typename DecomposerT     = identity_decomposer_t,
          typename KernelNumItemsT = OffsetT>
_CCCL_KERNEL_ATTRIBUTES __launch_bounds__(
  _CUB::detail::current_policy<PolicySelector>()
    .histogram.threads_per_block) void DeviceRadixSortHistogramKernel(OffsetT* const d_bins_out,
                                                                      const KeyT* const d_keys_in,
                                                                      const KernelNumItemsT kernel_num_items,
                                                                      const int start_bit,
                                                                      const int end_bit,
                                                                      const DecomposerT decomposer = {})
{
  static constexpr RadixSortHistogramPolicy policy = _CUB::detail::current_policy<PolicySelector>().histogram;
  // The grid size does not depend on the number of items, so there are no surplus blocks
  const OffsetT num_items = _CUB::detail::parameter_from_device<OffsetT>(kernel_num_items);

  using HistogramPolicyT = detail::agent_radix_sort_histogram_policy<
    policy.threads_per_block,
    policy.items_per_thread,
    policy.private_partitions,
    void,
    policy.radix_bits>;
  using AgentT = AgentRadixSortHistogram<HistogramPolicyT, Order == SortOrder::Descending, KeyT, OffsetT, DecomposerT>;
  __shared__ typename AgentT::TempStorage temp_storage;
  AgentT agent(temp_storage, d_bins_out, d_keys_in, num_items, start_bit, end_bit, decomposer);
  agent.Process();

  // Without items, the agent does not wait for the kernel that clears the bins. The next kernel only waits for this
  // kernel, so wait here. Only a deferred number of items can be zero here.
  if constexpr (!::cuda::std::is_same_v<KernelNumItemsT, OffsetT>)
  {
    if (num_items == 0)
    {
      _CCCL_PDL_GRID_DEPENDENCY_SYNC();
    }
  }
}

template <typename PolicySelector, typename InitT0, typename InitT1>
_CCCL_KERNEL_ATTRIBUTES void DeviceRadixSortInitKernel(
  InitT0* const d_items0, const size_t num_items0, InitT1* const d_items1, const size_t num_items1)
{
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();
  _CCCL_PDL_TRIGGER_NEXT_LAUNCH();

  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       idx < (::cuda::std::max) (num_items0, num_items1);
       idx += stride)
  {
    if (idx < num_items0)
    {
      d_items0[idx] = 0;
    }
    if (idx < num_items1)
    {
      d_items1[idx] = 0;
    }
  }
}

//! Kernel argument for the number of items of a onesweep portion when the total number of items is deferred. The
//! portion covers the items in ``[portion_offset, portion_offset + max_portion_num_items)`` that lie below the total
//! number of items, which is read on the device.
template <typename KernelNumItemsT, typename OffsetT, typename PortionOffsetT>
struct deferred_portion_num_items
{
  KernelNumItemsT kernel_num_items;
  OffsetT portion_offset;
  PortionOffsetT max_portion_num_items;
};

template <typename PortionOffsetT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE PortionOffsetT
portion_num_items_from_device(const PortionOffsetT portion_num_items) noexcept
{
  return portion_num_items;
}

template <typename PortionOffsetT, typename KernelNumItemsT, typename OffsetT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE PortionOffsetT portion_num_items_from_device(
  const deferred_portion_num_items<KernelNumItemsT, OffsetT, PortionOffsetT> portion) noexcept
{
  const OffsetT num_items = _CUB::detail::parameter_from_device<OffsetT>(portion.kernel_num_items);
  if (num_items <= portion.portion_offset)
  {
    return PortionOffsetT{0};
  }
  return static_cast<PortionOffsetT>(
    (::cuda::std::min) (num_items - portion.portion_offset, static_cast<OffsetT>(portion.max_portion_num_items)));
}

//! Returns the start of a onesweep portion in an input buffer. For an immediate number of items, the host passes the
//! start of the portion. For a deferred number of items, the host passes the start of the buffer, because it does not
//! know if the portion is in the buffer. Only a portion with items is in the buffer.
template <typename T, typename PortionOffsetT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE const T*
portion_begin_from_device(const T* const d_portion_in, PortionOffsetT, PortionOffsetT) noexcept
{
  return d_portion_in;
}

template <typename T, typename KernelNumItemsT, typename OffsetT, typename PortionOffsetT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE const T* portion_begin_from_device(
  const T* const d_in,
  const deferred_portion_num_items<KernelNumItemsT, OffsetT, PortionOffsetT> portion,
  const PortionOffsetT portion_num_items) noexcept
{
  // A keys-only sort passes a null pointer for the values. Do not advance it.
  if constexpr (::cuda::std::is_same_v<T, NullType>)
  {
    return d_in;
  }
  else
  {
    return portion_num_items > 0 ? d_in + portion.portion_offset : d_in;
  }
}

template <typename PolicySelector,
          SortOrder Order,
          typename KeyT,
          typename ValueT,
          typename OffsetT,
          typename PortionOffsetT,
          typename AtomicOffsetT   = PortionOffsetT,
          typename DecomposerT     = identity_decomposer_t,
          typename KernelNumItemsT = PortionOffsetT>
_CCCL_KERNEL_ATTRIBUTES void
__launch_bounds__(_CUB::detail::current_policy<PolicySelector>().onesweep.threads_per_block,
                  _CUB::detail::current_policy<PolicySelector>().onesweep.min_blocks_per_sm)
  DeviceRadixSortOnesweepKernel(
    AtomicOffsetT* const d_lookback,
    AtomicOffsetT* const d_ctrs,
    OffsetT* const d_bins_out,
    const OffsetT* const d_bins_in,
    KeyT* const d_keys_out,
    const KeyT* const d_keys_in,
    ValueT* const d_values_out,
    const ValueT* const d_values_in,
    const KernelNumItemsT kernel_num_items,
    const int current_bit,
    const int num_bits,
    const DecomposerT decomposer = {})
{
  const PortionOffsetT num_items =
    _CUB::detail::radix_sort::portion_num_items_from_device<PortionOffsetT>(kernel_num_items);
  static constexpr RadixSortOnesweepPolicy policy = _CUB::detail::current_policy<PolicySelector>().onesweep;
  // The digit offsets computed by the histogram and exclusive sum kernels must use the same digits as this kernel
  static_assert(policy.radix_bits == _CUB::detail::current_policy<PolicySelector>().histogram.radix_bits,
                "RadixSortPolicy: onesweep.radix_bits must equal histogram.radix_bits");
  using OnesweepPolicyT = detail::agent_radix_sort_onesweep_policy<
    0,
    0,
    void,
    policy.rank_private_partitions,
    policy.rank_algorithm,
    policy.scan_algorithm,
    policy.store_algorithm,
    policy.radix_bits,
    NoScaling<policy.threads_per_block, policy.items_per_thread>>;

  using AgentT =
    AgentRadixSortOnesweep<OnesweepPolicyT,
                           Order == SortOrder::Descending,
                           KeyT,
                           ValueT,
                           OffsetT,
                           PortionOffsetT,
                           DecomposerT>;
  __shared__ typename AgentT::TempStorage s;

  AgentT agent(
    s,
    d_lookback,
    d_ctrs,
    d_bins_out,
    d_bins_in,
    d_keys_out,
    _CUB::detail::radix_sort::portion_begin_from_device(d_keys_in, kernel_num_items, num_items),
    d_values_out,
    _CUB::detail::radix_sort::portion_begin_from_device(d_values_in, kernel_num_items, num_items),
    num_items,
    current_bit,
    num_bits,
    decomposer);

  // The grid size is for the upper bound of a deferred number of items. A surplus block has a tile after the end of
  // the portion and has no work. No other block waits for the lookback entries of such a tile.
  if constexpr (!::cuda::std::is_same_v<KernelNumItemsT, PortionOffsetT>)
  {
    if (agent.block_idx * AgentT::TILE_ITEMS >= num_items)
    {
      // If all blocks are surplus, no block waits for the kernel that clears the lookback entries. The next kernel
      // only waits for this kernel, so wait here.
      _CCCL_PDL_GRID_DEPENDENCY_SYNC();
      return;
    }
  }

  agent.Process();
}

//! Copies a deferred number of keys and values. A sort that keeps its input and has no bits to sort must copy the
//! input to the output. The host cannot copy a deferred number of items, so the copy runs on the device.
template <typename KeyT, typename ValueT, typename OffsetT, typename KernelNumItemsT>
_CCCL_KERNEL_ATTRIBUTES void DeviceRadixSortCopyKernel(
  const KeyT* const d_keys_in,
  KeyT* const d_keys_out,
  [[maybe_unused]] const ValueT* const d_values_in,
  [[maybe_unused]] ValueT* const d_values_out,
  const KernelNumItemsT kernel_num_items)
{
  const OffsetT num_items = _CUB::detail::parameter_from_device<OffsetT>(kernel_num_items);
  // A 32-bit index can wrap around for a number of items near the largest 32-bit value
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x; idx < num_items; idx += stride)
  {
    d_keys_out[idx] = d_keys_in[idx];
    if constexpr (!::cuda::std::is_same_v<ValueT, NullType>)
    {
      d_values_out[idx] = d_values_in[idx];
    }
  }
}

/**
 * Exclusive sum kernel
 */
template <typename PolicySelector, typename OffsetT>
_CCCL_KERNEL_ATTRIBUTES void DeviceRadixSortExclusiveSumKernel(OffsetT* const d_bins)
{
  static constexpr RadixSortExclusiveSumPolicy policy = _CUB::detail::current_policy<PolicySelector>().exclusive_sum;
  // The bins written by the histogram kernel must use the same digits as this kernel
  static_assert(policy.radix_bits == _CUB::detail::current_policy<PolicySelector>().histogram.radix_bits,
                "RadixSortPolicy: exclusive_sum.radix_bits must equal histogram.radix_bits");
  constexpr int RADIX_BITS      = policy.radix_bits;
  constexpr int RADIX_DIGITS    = 1 << RADIX_BITS;
  constexpr int BLOCK_THREADS   = policy.threads_per_block;
  constexpr int BINS_PER_THREAD = (RADIX_DIGITS + BLOCK_THREADS - 1) / BLOCK_THREADS;
  using BlockScan               = cub::BlockScan<OffsetT, BLOCK_THREADS>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  // Make sure the histograms are done
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();

  // load the bins
  OffsetT bins[BINS_PER_THREAD];
  const int bin_start = blockIdx.x * RADIX_DIGITS;

  _CCCL_PRAGMA_UNROLL_FULL()
  for (int u = 0; u < BINS_PER_THREAD; ++u)
  {
    const int bin = (threadIdx.x * BINS_PER_THREAD) + u;
    if (bin >= RADIX_DIGITS)
    {
      break;
    }
    bins[u] = d_bins[bin_start + bin];
  }

  // compute offsets
  BlockScan(temp_storage).ExclusiveSum(bins, bins);

  // store the offsets
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int u = 0; u < BINS_PER_THREAD; ++u)
  {
    const int bin = (threadIdx.x * BINS_PER_THREAD) + u;
    if (bin >= RADIX_DIGITS)
    {
      break;
    }
    d_bins[bin_start + bin] = bins[u];
  }
}
} // namespace detail::radix_sort

CUB_NAMESPACE_END
