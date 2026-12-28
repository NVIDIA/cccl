// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

#include <cub/agent/agent_reduce.cuh>
#include <cub/device/dispatch/kernels/kernel_reduce.cuh> // finalize_and_store_aggregate
#include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_reduce.cuh>
#include <cub/iterator/arg_index_input_iterator.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_macro.cuh> // suppresses kernel visibility warnings
#include <cub/util_namespace.cuh>

#include <cuda/__utility/in_range.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_reduce
{
/// Normalize input iterator to segment offset
template <typename T, typename OffsetT, typename IteratorT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void NormalizeReductionOutput(T& /*val*/, OffsetT /*base_offset*/, IteratorT /*itr*/)
{}

/// Normalize input iterator to segment offset (specialized for arg-index)
template <typename KeyValuePairT, typename OffsetT, typename WrappedIteratorT, typename OutputValueT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void NormalizeReductionOutput(
  KeyValuePairT& val, OffsetT base_offset, ArgIndexInputIterator<WrappedIteratorT, OffsetT, OutputValueT> /*itr*/)
{
  val.key -= base_offset;
}

// TODO(bgruber): remove this overload together with the deprecated cub::ArgIndexInputIterator
_CCCL_SUPPRESS_DEPRECATED_PUSH
/// Normalize input iterator to segment offset (specialized for the deprecated public arg-index iterator)
template <typename KeyValuePairT, typename OffsetT, typename WrappedIteratorT, typename OutputValueT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void NormalizeReductionOutput(
  KeyValuePairT& val, OffsetT base_offset, _CUB::ArgIndexInputIterator<WrappedIteratorT, OffsetT, OutputValueT> /*itr*/)
{
  val.key -= base_offset;
}
_CCCL_SUPPRESS_DEPRECATED_POP

/// Reduces the segments of a small or medium segment agent, one segment per logical warp
template <typename AgentWarpReduceT,
          int ThreadsPerWarp,
          int SegmentsPerBlock,
          typename OffsetT,
          typename AccumT,
          typename StorageT,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename BeginOffsetIteratorT,
          typename EndOffsetIteratorT,
          typename ReductionOpT,
          typename InitValueT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void small_medium_seg_reduction(
  StorageT& storage,
  const InputIteratorT& d_in,
  const OutputIteratorT& d_out,
  const BeginOffsetIteratorT& d_begin_offsets,
  const EndOffsetIteratorT& d_end_offsets,
  const int num_segments,
  ReductionOpT& reduction_op,
  const InitValueT& init,
  const int bid,
  const int tid)
{
  const int sid_within_block = tid / ThreadsPerWarp;
  const int lane_id          = tid % ThreadsPerWarp;
  // The dispatch limits the number of segments per invocation to a multiple of SegmentsPerBlock, so
  // the global segment id cannot overflow
  _CCCL_ASSERT((static_cast<::cuda::std::int64_t>(bid) * SegmentsPerBlock) + sid_within_block
                 <= (::cuda::std::numeric_limits<int>::max)(),
               "global segment id overflows int");
  const int global_segment_id = (bid * SegmentsPerBlock) + sid_within_block;

  if (global_segment_id < num_segments)
  {
    const auto segment_begin = static_cast<OffsetT>(d_begin_offsets[global_segment_id]);
    const auto segment_end   = static_cast<OffsetT>(d_end_offsets[global_segment_id]);

    if (segment_begin == segment_end)
    {
      if (lane_id == 0)
      {
        _CUB::detail::reduce::handle_empty_problem(d_out + global_segment_id, init);
      }
      return;
    }

    AccumT warp_aggregate =
      AgentWarpReduceT(storage[sid_within_block], d_in, reduction_op).ConsumeRange(segment_begin, segment_end);

    _CUB::detail::segmented_reduce::NormalizeReductionOutput(warp_aggregate, segment_begin, d_in);

    if (lane_id == 0)
    {
      _CUB::detail::reduce::finalize_and_store_aggregate(d_out + global_segment_id, reduction_op, init, warp_aggregate);
    }
  }
}

/**
 * Segmented reduction (one block per segment)
 * @tparam PolicySelector
 *   Policy selector
 *
 * @tparam InputIteratorT
 *   Random-access input iterator type for reading input items @iterator
 *
 * @tparam OutputIteratorT
 *   Output iterator type for recording the reduced aggregate @iterator
 *
 * @tparam BeginOffsetIteratorT
 *   Random-access input iterator type for reading segment beginning offsets
 *   @iterator
 *
 * @tparam EndOffsetIteratorT
 *   Random-access input iterator type for reading segment ending offsets
 *   @iterator
 *
 * @tparam OffsetT
 *   Signed integer type for global offsets
 *
 * @tparam ReductionOpT
 *   Binary reduction functor type having member
 *   `T operator()(const T &a, const U &b)`
 *
 * @tparam InitValueT
 *   Initial value type
 *
 * @param[in] d_in
 *   Pointer to the input sequence of data items
 *
 * @param[out] d_out
 *   Pointer to the output aggregate
 *
 * @param[in] d_begin_offsets
 *   Random-access input iterator to the sequence of beginning offsets of
 *   length `num_segments`, such that `d_begin_offsets[i]` is the first element
 *   of the *i*<sup>th</sup> data segment in `d_keys_*` and `d_values_*`
 *
 * @param[in] d_end_offsets
 *   Random-access input iterator to the sequence of ending offsets of length
 *   `num_segments`, such that `d_end_offsets[i] - 1` is the last element of
 *   the *i*<sup>th</sup> data segment in `d_keys_*` and `d_values_*`.
 *   If `d_end_offsets[i] - 1 <= d_begin_offsets[i]`, the *i*<sup>th</sup> is
 *   considered empty.
 *
 * @param[in] num_segments
 *   The number of segments on which the reduction is performed
 *
 * @param[in] reduction_op
 *   Binary reduction functor
 *
 * @param[in] init
 *   The initial value of the reduction
 *
 * @param[in] max_segment_size
 *   Maximum segment size guarantee
 */
template <typename PolicySelector,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename BeginOffsetIteratorT,
          typename EndOffsetIteratorT,
          typename OffsetT,
          typename ReductionOpT,
          typename InitValueT,
          typename AccumT>
#if _CCCL_HAS_CONCEPTS()
  requires segmented_reduce_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
_CCCL_KERNEL_ATTRIBUTES
__launch_bounds__(_CUB::detail::current_policy<PolicySelector>().large_reduce.threads_per_block) //
  void DeviceSegmentedReduceKernel(
    const InputIteratorT d_in,
    const OutputIteratorT d_out,
    const BeginOffsetIteratorT d_begin_offsets,
    const EndOffsetIteratorT d_end_offsets,
    const int num_segments,
    ReductionOpT reduction_op,
    const InitValueT init,
    const size_t max_segment_size)
{
  static constexpr SegmentedReducePolicy full_policy = _CUB::detail::current_policy<PolicySelector>();

  // Large segment agent (one block per segment)
  static constexpr ReducePassPolicy large_pol = full_policy.large_reduce;

  // TODO(bgruber): pass policy directly as template argument to AgentReduce in C++20
  using large_agent_policy_t =
    agent_reduce_policy<0,
                        0,
                        void,
                        large_pol.vec_size,
                        large_pol.reduce_algorithm,
                        large_pol.load_modifier,
                        NoScaling<large_pol.threads_per_block, large_pol.items_per_thread>>;
  using AgentReduceT = reduce::AgentReduce<large_agent_policy_t, InputIteratorT, OffsetT, ReductionOpT, AccumT>;

  // Medium segment agent (one warp per segment)
  static constexpr SegmentedReduceWarpReducePolicy med_pol = full_policy.medium_reduce;
  using medium_agent_policy_t =
    agent_warp_reduce_policy<med_pol.threads_per_block,
                             med_pol.threads_per_warp,
                             med_pol.items_per_thread,
                             void,
                             med_pol.vec_size,
                             med_pol.load_modifier>;
  using AgentMediumReduceT =
    reduce::AgentWarpReduce<medium_agent_policy_t, InputIteratorT, OffsetT, ReductionOpT, AccumT>;

  // Small segment agent (one thread per segment)
  static constexpr SegmentedReduceWarpReducePolicy small_pol = full_policy.small_reduce;
  using small_agent_policy_t =
    agent_warp_reduce_policy<small_pol.threads_per_block,
                             small_pol.threads_per_warp,
                             small_pol.items_per_thread,
                             void,
                             small_pol.vec_size,
                             small_pol.load_modifier>;
  using AgentSmallReduceT =
    reduce::AgentWarpReduce<small_agent_policy_t, InputIteratorT, OffsetT, ReductionOpT, AccumT>;

  constexpr int small_items_per_tile  = small_pol.items_per_tile();
  constexpr int medium_items_per_tile = med_pol.items_per_tile();

  constexpr int segments_per_small_block  = small_pol.segments_per_block();
  constexpr int small_threads_per_warp    = small_pol.threads_per_warp;
  constexpr int segments_per_medium_block = med_pol.segments_per_block();
  constexpr int medium_threads_per_warp   = med_pol.threads_per_warp;

  // Shared memory storage
  __shared__ union
  {
    typename AgentReduceT::TempStorage large_storage;
    typename AgentMediumReduceT::TempStorage medium_storage[segments_per_medium_block];
    typename AgentSmallReduceT::TempStorage small_storage[segments_per_small_block];
  } temp_storage;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (::cuda::in_range(max_segment_size, static_cast<size_t>(1), static_cast<size_t>(small_items_per_tile)))
  {
    _CUB::detail::segmented_reduce::
      small_medium_seg_reduction<AgentSmallReduceT, small_threads_per_warp, segments_per_small_block, OffsetT, AccumT>(
        temp_storage.small_storage,
        d_in,
        d_out,
        d_begin_offsets,
        d_end_offsets,
        num_segments,
        reduction_op,
        init,
        bid,
        tid);
  }
  else if (::cuda::in_range(max_segment_size, static_cast<size_t>(1), static_cast<size_t>(medium_items_per_tile)))
  {
    _CUB::detail::segmented_reduce::
      small_medium_seg_reduction<AgentMediumReduceT, medium_threads_per_warp, segments_per_medium_block, OffsetT, AccumT>(
        temp_storage.medium_storage,
        d_in,
        d_out,
        d_begin_offsets,
        d_end_offsets,
        num_segments,
        reduction_op,
        init,
        bid,
        tid);
  }
  else
  {
    OffsetT segment_begin = d_begin_offsets[bid];
    OffsetT segment_end   = d_end_offsets[bid];

    if (segment_begin == segment_end)
    {
      if (tid == 0)
      {
        _CUB::detail::reduce::handle_empty_problem(d_out + bid, init);
      }
      return;
    }

    AccumT block_aggregate =
      AgentReduceT(temp_storage.large_storage, d_in, reduction_op).ConsumeRange(segment_begin, segment_end);

    _CUB::detail::segmented_reduce::NormalizeReductionOutput(block_aggregate, segment_begin, d_in);

    if (tid == 0)
    {
      _CUB::detail::reduce::finalize_and_store_aggregate(d_out + bid, reduction_op, init, block_aggregate);
    }
  }
}

/**
 * Fixed Segment Size Segmented reduction
 * @tparam PolicySelector
 *   Policy selector
 *
 * @tparam InputIteratorT
 *   Random-access input iterator type for reading input items @iterator
 *
 * @tparam OutputIteratorT
 *   Output iterator type for recording the reduced aggregate @iterator
 *
 * @tparam OffsetT
 *   Signed integer type for global offsets
 *
 * @tparam ReductionOpT
 *   Binary reduction functor type having member
 *   `T operator()(const T &a, const U &b)`
 *
 * @tparam InitValueT
 *   Initial value type
 *
 * @param[in] d_in
 *   Pointer to the input sequence of data items
 *
 * @param[out] d_out
 *   Pointer to the output aggregate
 *
 * @param[in] segment_size
 *   The fixed segment size of each the segments
 *
 * @param[in] num_segments
 *   The number of segments on which the reduction is performed
 *
 * @param[in] reduction_op
 *   Binary reduction functor
 *
 * @param[in] init
 *   The initial value of the reduction
 *
 * @param[out] d_partial_out
 *  Pointer to store partial aggregates in two-phase reduction
 *
 * @param[in] full_chunk_size
 *   The full chunk size processed by each block in two-phase reduction
 *
 * @param[in] blocks_per_segment
 *   The number of blocks to be used for reducing each segment in two-phase reduction
 */
template <typename PolicySelector,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename OffsetT,
          typename ReductionOpT,
          typename InitValueT,
          typename AccumT>
#if _CCCL_HAS_CONCEPTS()
  requires segmented_reduce_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
_CCCL_KERNEL_ATTRIBUTES __launch_bounds__(
  _CUB::detail::current_policy<PolicySelector>()
    .large_reduce
    .threads_per_block) void DeviceFixedSizeSegmentedReduceKernel(const InputIteratorT d_in,
                                                                  const OutputIteratorT d_out,
                                                                  const OffsetT segment_size,
                                                                  const int num_segments,
                                                                  ReductionOpT reduction_op,
                                                                  const InitValueT init,
                                                                  AccumT* const d_partial_out,
                                                                  const int full_chunk_size,
                                                                  const int blocks_per_segment)
{
  static constexpr SegmentedReducePolicy full_policy = _CUB::detail::current_policy<PolicySelector>();

  // Large segment agent (one block per segment)
  static constexpr ReducePassPolicy large_pol = full_policy.large_reduce;

  // TODO(bgruber): pass policy directly as template argument to AgentReduce in C++20
  using large_agent_policy_t =
    agent_reduce_policy<0,
                        0,
                        void,
                        large_pol.vec_size,
                        large_pol.reduce_algorithm,
                        large_pol.load_modifier,
                        NoScaling<large_pol.threads_per_block, large_pol.items_per_thread>>;
  using AgentReduceT = reduce::AgentReduce<large_agent_policy_t, InputIteratorT, int, ReductionOpT, AccumT>;

  // Medium segment agent (one warp per segment)
  static constexpr SegmentedReduceWarpReducePolicy med_pol = full_policy.medium_reduce;
  using medium_agent_policy_t =
    agent_warp_reduce_policy<med_pol.threads_per_block,
                             med_pol.threads_per_warp,
                             med_pol.items_per_thread,
                             void,
                             med_pol.vec_size,
                             med_pol.load_modifier>;
  using AgentMediumReduceT = reduce::AgentWarpReduce<medium_agent_policy_t, InputIteratorT, int, ReductionOpT, AccumT>;

  // Small segment agent (one thread per segment)
  static constexpr SegmentedReduceWarpReducePolicy small_pol = full_policy.small_reduce;
  using small_agent_policy_t =
    agent_warp_reduce_policy<small_pol.threads_per_block,
                             small_pol.threads_per_warp,
                             small_pol.items_per_thread,
                             void,
                             small_pol.vec_size,
                             small_pol.load_modifier>;
  using AgentSmallReduceT = reduce::AgentWarpReduce<small_agent_policy_t, InputIteratorT, int, ReductionOpT, AccumT>;

  constexpr int small_items_per_tile  = small_pol.items_per_tile();
  constexpr int medium_items_per_tile = med_pol.items_per_tile();

  constexpr int segments_per_small_block  = small_pol.segments_per_block();
  constexpr int small_threads_per_warp    = small_pol.threads_per_warp;
  constexpr int segments_per_medium_block = med_pol.segments_per_block();
  constexpr int medium_threads_per_warp   = med_pol.threads_per_warp;

  // Shared memory storage
  __shared__ union
  {
    typename AgentReduceT::TempStorage large_storage;
    typename AgentMediumReduceT::TempStorage medium_storage[segments_per_medium_block];
    typename AgentSmallReduceT::TempStorage small_storage[segments_per_small_block];
  } temp_storage;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (segment_size <= small_items_per_tile)
  {
    const int sid_within_block = tid / small_threads_per_warp;
    const int lane_id          = tid % small_threads_per_warp;
    // The dispatch limits the number of segments per invocation to a multiple of segments_per_small_block, so
    // the global segment id cannot overflow
    _CCCL_ASSERT((static_cast<::cuda::std::int64_t>(bid) * segments_per_small_block) + sid_within_block
                   <= (::cuda::std::numeric_limits<int>::max)(),
                 "global segment id overflows int");
    const int global_segment_id = (bid * segments_per_small_block) + sid_within_block;

    const auto segment_begin = static_cast<::cuda::std::int64_t>(global_segment_id) * segment_size;

    if (global_segment_id < num_segments)
    {
      // If empty segment, write out the initial value
      if (segment_size == 0)
      {
        if (lane_id == 0)
        {
          _CUB::detail::reduce::handle_empty_problem(d_out + global_segment_id, init);
        }
        return;
      }
      // Consume input tiles
      AccumT warp_aggregate =
        AgentSmallReduceT(temp_storage.small_storage[sid_within_block], d_in + segment_begin, reduction_op)
          .ConsumeRange({}, static_cast<int>(segment_size));

      if (lane_id == 0)
      {
        _CUB::detail::reduce::finalize_and_store_aggregate(
          d_out + global_segment_id, reduction_op, init, warp_aggregate);
      }
    }
  }
  else if (segment_size <= medium_items_per_tile)
  {
    const int sid_within_block = tid / medium_threads_per_warp;
    const int lane_id          = tid % medium_threads_per_warp;
    // The dispatch limits the number of segments per invocation to a multiple of segments_per_medium_block, so
    // the global segment id cannot overflow
    _CCCL_ASSERT((static_cast<::cuda::std::int64_t>(bid) * segments_per_medium_block) + sid_within_block
                   <= (::cuda::std::numeric_limits<int>::max)(),
                 "global segment id overflows int");
    const int global_segment_id = (bid * segments_per_medium_block) + sid_within_block;

    const auto segment_begin = static_cast<::cuda::std::int64_t>(global_segment_id) * segment_size;

    if (global_segment_id < num_segments)
    {
      // Consume input tiles
      AccumT warp_aggregate =
        AgentMediumReduceT(temp_storage.medium_storage[sid_within_block], d_in + segment_begin, reduction_op)
          .ConsumeRange({}, static_cast<int>(segment_size));

      if (lane_id == 0)
      {
        _CUB::detail::reduce::finalize_and_store_aggregate(
          d_out + global_segment_id, reduction_op, init, warp_aggregate);
      }
    }
  }
  else
  {
    if (d_partial_out != nullptr) // two-phase reduction with partial aggregates
    {
      const auto chunk_id             = bid % blocks_per_segment;
      const bool is_last_chunk        = chunk_id == (blocks_per_segment - 1);
      const bool has_incomplete_chunk = (segment_size % full_chunk_size != 0);

      // If the last chunk is incomplete, only process the valid portion of the segment
      const auto chunk_size =
        (has_incomplete_chunk && is_last_chunk) ? (segment_size % full_chunk_size) : full_chunk_size;

      const auto segment_id    = bid / blocks_per_segment;
      const auto segment_begin = static_cast<::cuda::std::int64_t>(segment_id) * segment_size;

      const auto chunk_offset = chunk_id * full_chunk_size;
      const auto chunk_begin  = segment_begin + chunk_offset;

      AccumT block_aggregate =
        AgentReduceT(temp_storage.large_storage, d_in + chunk_begin, reduction_op).ConsumeRange({}, chunk_size);
      if (tid == 0)
      {
        *(d_partial_out + bid) = block_aggregate;
      }
    }
    else // single-phase reduction with direct write-out of final aggregate
    {
      const auto segment_begin = static_cast<::cuda::std::int64_t>(bid) * segment_size;

      // Consume input tiles
      AccumT block_aggregate = AgentReduceT(temp_storage.large_storage, d_in + segment_begin, reduction_op)
                                 .ConsumeRange({}, static_cast<int>(segment_size));

      if (tid == 0)
      {
        _CUB::detail::reduce::finalize_and_store_aggregate(d_out + bid, reduction_op, init, block_aggregate);
      }
    }
  }
}
} // namespace detail::segmented_reduce

CUB_NAMESPACE_END
