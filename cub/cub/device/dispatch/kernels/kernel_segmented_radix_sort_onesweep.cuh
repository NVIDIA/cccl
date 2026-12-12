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

#include <cub/agent/agent_radix_sort_histogram.cuh>
#include <cub/agent/agent_radix_sort_onesweep.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/policy_selector.cuh>
#include <cub/device/dispatch/tuning/tuning_radix_sort.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_macro.cuh>
#include <cub/util_namespace.cuh>
#include <cub/util_type.cuh>

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_radix_sort::onesweep
{
struct queue_state
{
  unsigned int num_tiles;
  unsigned int num_histogram_tiles;
  unsigned int num_portions;
  unsigned int overflow;
};

struct segment_metadata
{
  ::cuda::std::int64_t begin;
  ::cuda::std::uint64_t length;
  unsigned int first_portion;
  unsigned int portion_count;
};

struct portion_metadata
{
  unsigned int segment;
  unsigned int index_in_segment;
  unsigned int offset_in_segment;
  unsigned int length;
  unsigned int tile_base;
  unsigned int tile_count;
};

struct tile_work
{
  unsigned int portion;
  unsigned int local_tile;
};

struct histogram_work
{
  unsigned int segment;
  unsigned int local_tile;
};

template <typename BeginOffsetIteratorT, typename EndOffsetIteratorT>
__launch_bounds__(256) _CCCL_KERNEL_ATTRIBUTES void build_metadata_kernel(
  BeginOffsetIteratorT begin_offsets,
  EndOffsetIteratorT end_offsets,
  unsigned int num_segments,
  ::cuda::std::int64_t num_items,
  unsigned int onesweep_tile_items,
  unsigned int histogram_tile_items,
  unsigned int portion_items,
  unsigned int tile_capacity,
  unsigned int histogram_tile_capacity,
  unsigned int portion_capacity,
  segment_metadata* segments,
  portion_metadata* portions,
  tile_work* tile_work_items,
  histogram_work* histogram_work_items,
  queue_state* state)
{
  const unsigned int segment = blockIdx.x;
  if (segment >= num_segments)
  {
    return;
  }

  __shared__ segment_metadata current_segment;
  __shared__ unsigned int first_tile;
  __shared__ unsigned int first_histogram_tile;

  if (threadIdx.x == 0)
  {
    current_segment      = segment_metadata{0, 0, 0U, 0U};
    first_tile           = 0U;
    first_histogram_tile = 0U;

    const ::cuda::std::int64_t begin = static_cast<::cuda::std::int64_t>(begin_offsets[segment]);
    const ::cuda::std::int64_t end   = static_cast<::cuda::std::int64_t>(end_offsets[segment]);
    if (begin < 0 || end < 0 || begin > num_items || end > num_items)
    {
      atomicExch(&state->overflow, 1U);
    }
    else if (end > begin)
    {
      const ::cuda::std::uint64_t length                 = static_cast<::cuda::std::uint64_t>(end - begin);
      const ::cuda::std::uint64_t tile_count64           = (length - 1U) / onesweep_tile_items + 1U;
      const ::cuda::std::uint64_t histogram_tile_count64 = (length - 1U) / histogram_tile_items + 1U;
      const ::cuda::std::uint64_t portion_count64        = (length - 1U) / portion_items + 1U;

      if (length > static_cast<::cuda::std::uint64_t>((::cuda::std::numeric_limits<int>::max)())
          || tile_count64 > (::cuda::std::numeric_limits<unsigned int>::max)()
          || histogram_tile_count64 > (::cuda::std::numeric_limits<unsigned int>::max)()
          || portion_count64 > (::cuda::std::numeric_limits<unsigned int>::max)())
      {
        atomicExch(&state->overflow, 1U);
      }
      else
      {
        const unsigned int tile_count           = static_cast<unsigned int>(tile_count64);
        const unsigned int histogram_tile_count = static_cast<unsigned int>(histogram_tile_count64);
        const unsigned int portion_count        = static_cast<unsigned int>(portion_count64);
        first_tile                              = atomicAdd(&state->num_tiles, tile_count);
        first_histogram_tile                    = atomicAdd(&state->num_histogram_tiles, histogram_tile_count);
        const unsigned int first_portion        = atomicAdd(&state->num_portions, portion_count);

        const bool tiles_fit           = first_tile <= tile_capacity && tile_count <= tile_capacity - first_tile;
        const bool histogram_tiles_fit = first_histogram_tile <= histogram_tile_capacity
                                      && histogram_tile_count <= histogram_tile_capacity - first_histogram_tile;
        const bool portions_fit =
          first_portion <= portion_capacity && portion_count <= portion_capacity - first_portion;
        if (tiles_fit && histogram_tiles_fit && portions_fit)
        {
          current_segment = segment_metadata{begin, length, first_portion, portion_count};
        }
        else
        {
          atomicExch(&state->overflow, 1U);
        }
      }
    }
    segments[segment] = current_segment;
  }
  __syncthreads();

  if (current_segment.portion_count == 0U)
  {
    return;
  }

  for (unsigned int local_tile = static_cast<unsigned int>(threadIdx.x);
       local_tile < static_cast<unsigned int>((current_segment.length - 1U) / histogram_tile_items + 1U);
       local_tile += static_cast<unsigned int>(blockDim.x))
  {
    histogram_work_items[first_histogram_tile + local_tile] = histogram_work{segment, local_tile};
  }

  for (unsigned int portion_index = static_cast<unsigned int>(threadIdx.x);
       portion_index < current_segment.portion_count;
       portion_index += static_cast<unsigned int>(blockDim.x))
  {
    const ::cuda::std::uint64_t portion_offset64 = static_cast<::cuda::std::uint64_t>(portion_index) * portion_items;
    const ::cuda::std::uint64_t remaining        = current_segment.length - portion_offset64;
    const unsigned int portion_length =
      static_cast<unsigned int>(remaining < portion_items ? remaining : portion_items);
    const unsigned int portion_tile_count = (portion_length - 1U) / onesweep_tile_items + 1U;
    const unsigned int portion_tile_base =
      first_tile + static_cast<unsigned int>(portion_offset64 / onesweep_tile_items);
    portions[current_segment.first_portion + portion_index] = portion_metadata{
      segment,
      portion_index,
      static_cast<unsigned int>(portion_offset64),
      portion_length,
      portion_tile_base,
      portion_tile_count};
  }
  __syncthreads();

  const unsigned int segment_tile_count =
    static_cast<unsigned int>((current_segment.length - 1U) / onesweep_tile_items + 1U);
  for (unsigned int local_segment_tile = static_cast<unsigned int>(threadIdx.x);
       local_segment_tile < segment_tile_count;
       local_segment_tile += static_cast<unsigned int>(blockDim.x))
  {
    const ::cuda::std::uint64_t item_offset =
      static_cast<::cuda::std::uint64_t>(local_segment_tile) * onesweep_tile_items;
    const unsigned int portion_index      = static_cast<unsigned int>(item_offset / portion_items);
    const unsigned int local_portion_tile = static_cast<unsigned int>(
      (item_offset - static_cast<::cuda::std::uint64_t>(portion_index) * portion_items) / onesweep_tile_items);
    tile_work_items[first_tile + local_segment_tile] =
      tile_work{current_segment.first_portion + portion_index, local_portion_tile};
  }
}

template <typename PolicySelector, bool Descending, typename KeyT, typename OffsetT>
__launch_bounds__(current_policy<PolicySelector>().histogram.threads_per_block)
  _CCCL_KERNEL_ATTRIBUTES void segmented_histogram_kernel(
    const KeyT* keys,
    int begin_bit,
    int end_bit,
    int num_passes,
    int radix_digits,
    const segment_metadata* segments,
    const histogram_work* work,
    const queue_state* state,
    OffsetT* bins)
{
  static constexpr auto policy = current_policy<PolicySelector>().histogram;
  using histogram_policy_t =
    agent_radix_sort_histogram_policy<policy.threads_per_block,
                                      policy.items_per_thread,
                                      policy.private_partitions,
                                      void,
                                      policy.radix_bits>;
  using agent_t = radix_sort::AgentRadixSortHistogram<histogram_policy_t, Descending, KeyT, OffsetT>;

  if (state->overflow != 0U || blockIdx.x >= state->num_histogram_tiles)
  {
    return;
  }

  const histogram_work current_work = work[blockIdx.x];
  const segment_metadata current    = segments[current_work.segment];
  const ::cuda::std::uint64_t tile_begin =
    static_cast<::cuda::std::uint64_t>(current_work.local_tile) * agent_t::TILE_ITEMS;
  const ::cuda::std::uint64_t remaining = current.length - tile_begin;
  const OffsetT valid_items             = static_cast<OffsetT>(
    remaining < static_cast<::cuda::std::uint64_t>(agent_t::TILE_ITEMS)
      ? remaining
      : static_cast<::cuda::std::uint64_t>(agent_t::TILE_ITEMS));

  __shared__ typename agent_t::TempStorage temp_storage;
  OffsetT* const segment_bins =
    bins + static_cast<::cuda::std::size_t>(current.first_portion) * num_passes * radix_digits;
  agent_t agent(
    temp_storage,
    segment_bins,
    keys + current.begin + static_cast<::cuda::std::int64_t>(tile_begin),
    valid_items,
    begin_bit,
    end_bit);

  agent.Init();
  typename agent_t::bit_ordered_type thread_keys[agent_t::ITEMS_PER_THREAD];
  agent.LoadTileKeys(OffsetT{0}, thread_keys);
  agent.AccumulateSharedHistograms(OffsetT{0}, thread_keys);
  __syncthreads();
  agent.AccumulateGlobalHistograms();
}

template <typename PolicySelector, typename OffsetT>
__launch_bounds__(current_policy<PolicySelector>().exclusive_sum.threads_per_block)
  _CCCL_KERNEL_ATTRIBUTES void segmented_exclusive_sum_kernel(
    const segment_metadata* segments, unsigned int num_segments, int num_passes, OffsetT* bins)
{
  static constexpr auto policy  = current_policy<PolicySelector>().exclusive_sum;
  constexpr int radix_digits    = 1 << policy.radix_bits;
  constexpr int bins_per_thread = (radix_digits + policy.threads_per_block - 1) / policy.threads_per_block;
  using block_scan_t            = BlockScan<OffsetT, policy.threads_per_block>;

  const unsigned int segment = blockIdx.x;
  const int pass             = static_cast<int>(blockIdx.y);
  if (segment >= num_segments || pass >= num_passes)
  {
    return;
  }
  const segment_metadata current = segments[segment];
  if (current.portion_count == 0U)
  {
    return;
  }

  __shared__ typename block_scan_t::TempStorage temp_storage;
  OffsetT thread_bins[bins_per_thread]{};
  const ::cuda::std::size_t bin_start =
    (static_cast<::cuda::std::size_t>(current.first_portion) * num_passes + pass) * radix_digits;

  _CCCL_PRAGMA_UNROLL_FULL()
  for (int item = 0; item < bins_per_thread; ++item)
  {
    const int digit = static_cast<int>(threadIdx.x) * bins_per_thread + item;
    if (digit < radix_digits)
    {
      thread_bins[item] = bins[bin_start + digit];
    }
  }
  block_scan_t(temp_storage).ExclusiveSum(thread_bins, thread_bins);
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int item = 0; item < bins_per_thread; ++item)
  {
    const int digit = static_cast<int>(threadIdx.x) * bins_per_thread + item;
    if (digit < radix_digits)
    {
      bins[bin_start + digit] = thread_bins[item];
    }
  }
}

template <typename PolicySelector, bool Descending, typename KeyT, typename ValueT, typename OffsetT>
__launch_bounds__(current_policy<PolicySelector>().onesweep.threads_per_block)
  _CCCL_KERNEL_ATTRIBUTES void segmented_onesweep_kernel(
    int* lookback,
    int* counters,
    OffsetT* bins,
    KeyT* keys_out,
    const KeyT* keys_in,
    ValueT* values_out,
    const ValueT* values_in,
    int current_bit,
    int pass_bits,
    int pass,
    int num_passes,
    int radix_digits,
    unsigned int portion_level,
    const segment_metadata* segments,
    const portion_metadata* portions,
    const tile_work* work,
    const queue_state* state)
{
  static constexpr auto policy = current_policy<PolicySelector>().onesweep;
  using onesweep_policy_t      = agent_radix_sort_onesweep_policy<
    0,
    0,
    void,
    policy.rank_private_partitions,
    policy.rank_algorithm,
    policy.scan_algorithm,
    policy.store_algorithm,
    policy.radix_bits,
    NoScaling<policy.threads_per_block, policy.items_per_thread>>;
  using agent_t = radix_sort::AgentRadixSortOnesweep<onesweep_policy_t, Descending, KeyT, ValueT, OffsetT, int>;

  if (state->overflow != 0U || blockIdx.x >= state->num_tiles)
  {
    return;
  }
  const tile_work current_work           = work[blockIdx.x];
  const portion_metadata current_portion = portions[current_work.portion];
  if (current_portion.index_in_segment != portion_level)
  {
    return;
  }
  const segment_metadata current_segment = segments[current_portion.segment];

  // The stock CUB agent remains unchanged. Rebase every data structure to the
  // current segment/portion and give the portion its own atomic counter. Its
  // block_idx is therefore local: local tile zero executes the existing empty
  // predecessor loop, while every other tile can only address this portion's
  // lookback slice. Prefixes between rare large-input portions are carried in
  // d_bins_out exactly as in CUB's DeviceRadixSort.
  int* const portion_lookback = lookback + static_cast<::cuda::std::size_t>(current_portion.tile_base) * radix_digits;
  int* const portion_counter  = counters + static_cast<::cuda::std::size_t>(current_work.portion) * num_passes + pass;
  OffsetT* const portion_bins =
    bins + (static_cast<::cuda::std::size_t>(current_work.portion) * num_passes + pass) * radix_digits;
  OffsetT* next_portion_bins = nullptr;
  if (current_portion.index_in_segment + 1U < current_segment.portion_count)
  {
    next_portion_bins =
      bins + (static_cast<::cuda::std::size_t>(current_work.portion + 1U) * num_passes + pass) * radix_digits;
  }

  const ::cuda::std::int64_t portion_input_offset = current_segment.begin + current_portion.offset_in_segment;
  const ValueT* portion_values_in                 = nullptr;
  ValueT* segment_values_out                      = nullptr;
  if constexpr (!::cuda::std::is_same_v<ValueT, NullType>)
  {
    portion_values_in  = values_in + portion_input_offset;
    segment_values_out = values_out + current_segment.begin;
  }

  __shared__ typename agent_t::TempStorage temp_storage;
  agent_t agent(
    temp_storage,
    portion_lookback,
    portion_counter,
    next_portion_bins,
    portion_bins,
    keys_out + current_segment.begin,
    keys_in + portion_input_offset,
    segment_values_out,
    portion_values_in,
    static_cast<int>(current_portion.length),
    current_bit,
    pass_bits);
  agent.Process();
}

template <typename KeyT, typename ValueT>
__launch_bounds__(256) _CCCL_KERNEL_ATTRIBUTES void copy_segments_kernel(
  const KeyT* keys_in,
  KeyT* keys_out,
  const ValueT* values_in,
  ValueT* values_out,
  unsigned int onesweep_tile_items,
  const segment_metadata* segments,
  const portion_metadata* portions,
  const tile_work* work,
  const queue_state* state)
{
  if (state->overflow != 0U || blockIdx.x >= state->num_tiles)
  {
    return;
  }
  const tile_work current_work           = work[blockIdx.x];
  const portion_metadata current_portion = portions[current_work.portion];
  const segment_metadata current_segment = segments[current_portion.segment];
  const unsigned int tile_begin          = current_work.local_tile * onesweep_tile_items;
  const unsigned int remaining           = current_portion.length - tile_begin;
  const unsigned int valid_items         = remaining < onesweep_tile_items ? remaining : onesweep_tile_items;
  const ::cuda::std::int64_t input_begin = current_segment.begin + current_portion.offset_in_segment + tile_begin;

  for (unsigned int item = static_cast<unsigned int>(threadIdx.x); item < valid_items;
       item += static_cast<unsigned int>(blockDim.x))
  {
    const ::cuda::std::int64_t offset = input_begin + item;
    keys_out[offset]                  = keys_in[offset];
    if constexpr (!::cuda::std::is_same_v<ValueT, NullType>)
    {
      values_out[offset] = values_in[offset];
    }
  }
}
} // namespace detail::segmented_radix_sort::onesweep

CUB_NAMESPACE_END
