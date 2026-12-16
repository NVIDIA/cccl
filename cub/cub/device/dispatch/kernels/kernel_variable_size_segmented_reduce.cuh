// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#pragma once

#include <cub/config.cuh>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/device/dispatch/kernels/kernel_reduce.cuh>
#include <cub/device/dispatch/kernels/kernel_segmented_reduce.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_reduce.cuh>
#include <cub/iterator/arg_index_input_iterator.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/thread/thread_reduce.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_ptx.cuh>
#include <cub/util_type.cuh>
#include <cub/warp/warp_reduce.cuh>

#include <thrust/type_traits/is_trivially_relocatable.h>

#include <cuda/__ptx/instructions/prefetch.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cccl/cuda_capabilities.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_pointer.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/__type_traits/void_t.h>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_reduce
{
template <class PolicySelector, class AccumT, class EndOffsetIteratorT, bool OffsetsCSR>
_CCCL_KERNEL_ATTRIBUTES __launch_bounds__(int(_CUB::detail::current_policy<PolicySelector>().init_threads_per_block)) //
  void DeviceVariableSizeSegmentedReduceInitKernel(
    _CUB::ScanTileState<AccumT> tile_state,
    const int num_tiles,
    const EndOffsetIteratorT d_end_offsets,
    const int num_segments)
{
  static_assert(OffsetsCSR, "DeviceVariableSizeSegmentedReduce needs the caller to guarantee CSR offsets.");

  // The reduction can start now: it only needs the tile states when it has its partial results.
  _CCCL_PDL_TRIGGER_NEXT_LAUNCH();

  // Prefetch offsets for the search at the start of DeviceVariableSizeSegmentedReduceKernel.
  {
    const unsigned n  = static_cast<unsigned>(num_segments);
    const unsigned s0 = (n + 1u + 32u) / 33u;
    const unsigned s1 = (s0 + 32u) / 33u;
    for (unsigned i = threadIdx.x; i < 32u + 33u * 32u; i += blockDim.x)
    {
      unsigned segment;
      if (i < 32u)
      {
        segment = (i + 1u) * s0 - 1u;
      }
      else
      {
        const unsigned j = i - 32u;
        segment          = (j / 32u) * s0 + (j % 32u + 1u) * s1 - 1u;
      }
      if (segment < n)
      {
        const auto* address = &d_end_offsets[segment];
        ::cuda::ptx::prefetch_L2(address);
      }
    }
    if (threadIdx.x == 0)
    {
      const auto* address = &d_end_offsets[n - 1u];
      ::cuda::ptx::prefetch_L2(address);
    }
  }

  // Initialize ScanTileState for decoupled lookback.
  for (int tile = static_cast<int>(threadIdx.x); tile < num_tiles; tile += static_cast<int>(blockDim.x))
  {
    tile_state.__set_invalid(tile);
  }
}

template <class OffsetT>
struct variable_size_types
{
  static constexpr bool narrow = sizeof(OffsetT) == 4 && ::cuda::std::is_signed_v<OffsetT>;
  using index_t                = ::cuda::std::conditional_t<narrow, int, ::cuda::std::int64_t>;
  using work_t                 = ::cuda::std::conditional_t<narrow, unsigned, ::cuda::std::uint64_t>;
};

/// The work up to the end of a segment: the elements before it, and the ends of it and of the segments before it. The
/// elements are counted from first_offset, the first offset of the launch (zero for the first launch).
template <class WorkT, class IndexT>
_CCCL_DEVICE _CCCL_FORCEINLINE WorkT
WorkToEnd(const IndexT end_offset, const IndexT first_offset, const unsigned segment)
{
  return static_cast<WorkT>(end_offset - first_offset) + static_cast<WorkT>(segment) + 1u;
}

/// The work of a warp, from LoadBalance.
template <class WorkT, class IndexT>
struct WarpWork
{
  int first_segment; //!< the segment of the first unit of work of the warp: num_segments if the warp has no work
  IndexT first_element; //!< the first element of the warp, as an offset (the elements before it are the work of the
                        //!< warps before)
  WorkT work_end; //!< the end of the work of the warp
  WorkT work_per_warp; //!< the work of each warp (but the last)
};

/// Divide work between warps, representing the result as a WarpWork.
template <class WorkT, class IndexT, class EndOffsetIteratorT>
_CCCL_DEVICE _CCCL_FORCEINLINE WarpWork<WorkT, IndexT> LoadBalance(
  const int num_segments,
  EndOffsetIteratorT end_offsets,
  const IndexT first_offset,
  const int warp_id,
  const int num_warps,
  const int min_split_size)
{
  const unsigned n    = static_cast<unsigned>(num_segments);
  const unsigned lane = threadIdx.x & 31;

  // Issue the first round of search probes early, to overlap the num_items load.
  const unsigned first_s       = (n + 1u + 32u) / 33u;
  const unsigned probe_segment = (lane + 1) * first_s - 1;
  WorkT round_work             = ~WorkT{0};
  if (probe_segment < n)
  {
    round_work = WorkToEnd<WorkT>(static_cast<IndexT>(end_offsets[probe_segment]), first_offset, probe_segment);
  }
  const WorkT num_items = static_cast<WorkT>(static_cast<IndexT>(end_offsets[n - 1]) - first_offset);

  const WorkT work  = num_items + static_cast<WorkT>(num_segments);
  const WorkT warps = static_cast<WorkT>(num_warps);

  // Split slices of work evenly across warps, with a guaranteed minimum slice size.
  // NB: Slice boundaries falling within small segments are adjusted later.
  const WorkT work_per_warp =
    ::cuda::std::max(work / warps + (work % warps != 0), static_cast<WorkT>(min_split_size) + 1u);

  const ::cuda::std::uint64_t begin_ll = static_cast<::cuda::std::uint64_t>(warp_id) * work_per_warp;
  const WorkT begin                    = static_cast<WorkT>(::cuda::std::min<::cuda::std::uint64_t>(begin_ll, work));
  const WorkT end = static_cast<WorkT>(::cuda::std::min<::cuda::std::uint64_t>(begin_ll + work_per_warp, work));

  // Use a cooperative 33-way search over the offsets to find the warp's starting offset.
  unsigned lo = 0;
  unsigned m  = n + 1u;
  while (m > 1)
  {
    const unsigned s       = (m + 32u) / 33u;
    const unsigned segment = lo + (lane + 1) * s - 1;
    if (m != n + 1u)
    {
      round_work = ~WorkT{0};
      if (segment < n)
      {
        round_work = WorkToEnd<WorkT>(static_cast<IndexT>(end_offsets[segment]), first_offset, segment);
      }
    }
    lo += __popc(__ballot_sync(0xffffffffu, round_work <= begin)) * s;
    m = s;
  }
  return {static_cast<int>(lo), first_offset + static_cast<IndexT>(begin - static_cast<WorkT>(lo)), end, work_per_warp};
}

/// Whether the loads of the input can be vectorized (the policy then says by how many elements).
template <class InputIteratorT>
inline constexpr bool variable_size_can_vectorize =
  ::cuda::std::is_pointer_v<InputIteratorT>
  && (is_primitive<it_value_t<InputIteratorT>>::value
      || THRUST_NS_QUALIFIER::is_trivially_relocatable_v<it_value_t<InputIteratorT>>)
  && sizeof(it_value_t<InputIteratorT>) <= 8;

/// The type of the keys of an arg-index iterator, for NormalizeReductionOutput.
template <class InputIteratorT>
struct arg_index_key
{
  using type = int;
};

template <class WrappedIteratorT, class OffsetT, class OutputValueT>
struct arg_index_key<ArgIndexInputIterator<WrappedIteratorT, OffsetT, OutputValueT>>
{
  using type = OffsetT;
};

/// Returns number of elements from p to the next vector boundary.
template <int VecSize, class InputIteratorT>
_CCCL_DEVICE _CCCL_FORCEINLINE int ElementsToVecBoundary(const InputIteratorT p)
{
  if constexpr (VecSize == 1)
  {
    return 0;
  }
  else
  {
    const auto elem_index =
      static_cast<unsigned>(reinterpret_cast<::cuda::std::uintptr_t>(p) / sizeof(it_value_t<InputIteratorT>));
    return static_cast<int>((0u - elem_index) & (VecSize - 1));
  }
}

/// Reduces the VecSize elements that start at d_in[i].
template <int VecSize, _CUB::CacheLoadModifier Modifier, class AccumT, class ReductionOpT, class InputIteratorT, class IndexT>
_CCCL_DEVICE _CCCL_FORCEINLINE AccumT ReduceVector(ReductionOpT& op, const InputIteratorT d_in, const IndexT i)
{
  AccumT chunk[VecSize];
  if constexpr (VecSize == 1)
  {
    chunk[0] = d_in[i];
  }
  else
  {
    using InputT     = it_value_t<InputIteratorT>;
    using vecT       = typename CubVector<InputT, VecSize>::Type;
    const vecT items = _CUB::ThreadLoad<Modifier>(reinterpret_cast<const vecT*>(d_in + i));
#pragma unroll
    for (int k = 0; k < VecSize; ++k)
    {
      chunk[k] = reinterpret_cast<const InputT*>(&items)[k];
    }
  }
  return _CUB::ThreadReduce(chunk, op);
}

/// Reduces d_in[begin, end), using a single thread.
template <int VecSize, int ItemsPerThread, int Unrolled, class AccumT, class ReductionOpT, class InputIteratorT, class IndexT>
_CCCL_DEVICE _CCCL_FORCEINLINE AccumT
ReduceRangeSerial(const InputIteratorT d_in, IndexT begin, const IndexT end, ReductionOpT& op)
{
  using UnsignedIndexT = ::cuda::std::make_unsigned_t<IndexT>;
  AccumT acc           = d_in[begin];
  ++begin;

  // Adds one element, or the VecSize elements that start at d_in[i], to the partial result.
  auto add = [&](const UnsignedIndexT i) {
    acc = op(acc, d_in[i]);
  };
  auto add_vector = [&](const UnsignedIndexT i) {
    acc = op(acc, ReduceVector<VecSize, _CUB::LOAD_LDG, AccumT>(op, d_in, i));
  };

  // Prologue: peel up to (VecSize - 1) elements until d_in + element is aligned for the vector loads.
  const IndexT len      = end - begin;
  const IndexT prologue = ::cuda::std::min(static_cast<IndexT>(ElementsToVecBoundary<VecSize>(d_in + begin)), len);
#pragma unroll
  for (int k = 0; k < VecSize - 1; k++)
  {
    if (k < prologue)
    {
      add(static_cast<UnsignedIndexT>(begin + k));
    }
  }

  const UnsignedIndexT body_begin = begin + prologue;
  const UnsignedIndexT body_end   = end;

  // The first elements, with a fully unrolled loop.
#pragma unroll
  for (int u = 0; u < Unrolled / VecSize; u++)
  {
    const UnsignedIndexT j = body_begin + VecSize * u;
    if (j + VecSize <= body_end)
    {
      add_vector(j);
    }
  }

  // The rest, with a loop that has a run-time bound.
  if (len > Unrolled)
  {
    for (UnsignedIndexT j = body_begin + Unrolled; j + VecSize <= body_end; j += VecSize * ItemsPerThread)
    {
#pragma unroll
      for (int u = 0; u < ItemsPerThread; u++)
      {
        const UnsignedIndexT jj = j + VecSize * u;
        if (jj + VecSize <= body_end)
        {
          add_vector(jj);
        }
      }
    }
  }

  // Epilogue: the < VecSize tail.
  const int tail_len              = static_cast<int>((body_end - body_begin) & (VecSize - 1));
  const UnsignedIndexT tail_begin = body_end - tail_len;
#pragma unroll
  for (int k = 0; k < VecSize - 1; k++)
  {
    if (k < tail_len)
    {
      add(tail_begin + k);
    }
  }
  return acc;
}

/// Reduces d_in[begin, end), which is not empty, cooperatively across the 32 lanes of a warp.
/// Only the first `valid_items` lanes return a valid result.
template <int VecSize, int ItemsPerThread, class AccumT, class ReductionOpT, class InputIteratorT, class IndexT>
_CCCL_DEVICE _CCCL_FORCEINLINE AccumT ReduceRangeWarp(
  const InputIteratorT d_in, const IndexT begin, const IndexT end, const int lane, ReductionOpT& op, int& valid_items)
{
  using UnsignedIndexT = ::cuda::std::make_unsigned_t<IndexT>;
  AccumT lane_partial{};
  bool has_partial = false;

  // Adds a value: the first of a lane is its partial result.
  auto add = [&](const AccumT& value) {
    lane_partial = has_partial ? op(lane_partial, value) : value;
    has_partial  = true;
  };

  const IndexT prologue =
    ::cuda::std::min(static_cast<IndexT>(ElementsToVecBoundary<VecSize>(d_in + begin)), end - begin);
  const IndexT body_begin = begin + prologue;
  const IndexT body_len   = end - body_begin;
  const IndexT tail_begin = body_begin + (body_len & ~static_cast<IndexT>(VecSize - 1));

  // Prologue: peel for alignment, cooperatively.
  if (lane < prologue)
  {
    add(d_in[begin + lane]);
  }

  // Steady state: aligned vector loads until the end of the segment.
  // `rem` counts the elements remaining, which cannot overflow.
  for (IndexT rem = body_len - VecSize * lane; rem >= VecSize; rem -= VecSize * 32 * ItemsPerThread)
  {
#pragma unroll
    for (int u = 0; u < ItemsPerThread; u++)
    {
      const IndexT rem_u = rem - VecSize * 32 * u;
      if (rem_u >= VecSize)
      {
        add(ReduceVector<VecSize, _CUB::LOAD_LDG, AccumT>(op, d_in, static_cast<UnsignedIndexT>(end - rem_u)));
      }
    }
  }

  // Epilogue: the remainder, cooperatively.
  if (lane < end - tail_begin)
  {
    add(d_in[tail_begin + lane]);
  }

  // The lanes that have elements are the first ones for each of the three parts.
  valid_items = static_cast<int>(
    ::cuda::std::max(::cuda::std::max(prologue, ::cuda::std::min(body_len / VecSize, IndexT{32})), end - tail_begin));

  return lane_partial;
}

/// Whether a tile state keeps the status and the value of a tile in one word (it has a TileDescriptor).
template <class ScanTileStateT, class = void>
inline constexpr bool has_tile_descriptor_v = false;

template <class ScanTileStateT>
inline constexpr bool
  has_tile_descriptor_v<ScanTileStateT, ::cuda::std::void_t<typename ScanTileStateT::TileDescriptor>> = true;

/// Returns the value of a tile that has been published, after waiting until it has been.
template <class ScanTileStateT, class AccumT>
_CCCL_DEVICE _CCCL_FORCEINLINE AccumT LoadPublished(ScanTileStateT& tile_state, const int tile)
{
  if constexpr (has_tile_descriptor_v<ScanTileStateT>)
  {
    using TileDescriptor = typename ScanTileStateT::TileDescriptor;
    auto* const slot     = tile_state.d_tile_descriptors + ScanTileStateT::TILE_STATUS_PADDING + tile;
    auto word            = _CUB::detail::load_relaxed(slot);
    while (reinterpret_cast<const TileDescriptor&>(word).status == SCAN_TILE_INVALID)
    {
      word = _CUB::detail::load_relaxed(slot);
    }
    return reinterpret_cast<const TileDescriptor&>(word).value;
  }
  else
  {
    // The status and the value are in different arrays.
    auto* const status = tile_state.d_tile_status + ScanTileStateT::TILE_STATUS_PADDING + tile;
    // The acquire pairs with the release store of the status in SetInclusive, which follows the store of the value.
    while (_CUB::detail::load_acquire(status) == SCAN_TILE_INVALID)
    {
    }
    return _CUB::ThreadLoad<_CUB::LOAD_CG>(tile_state.d_tile_inclusive + ScanTileStateT::TILE_STATUS_PADDING + tile);
  }
}

/// Returns the sum of the values of `num_tiles` tiles (at least one), starting at `first_tile`.
template <int Threads, class ScanTileStateT, class AccumT, class ReductionOpT>
_CCCL_DEVICE _CCCL_FORCEINLINE AccumT SumTiles(
  ScanTileStateT& tile_state,
  const int first_tile,
  const int num_tiles,
  ReductionOpT reduction_op,
  typename _CUB::BlockReduce<AccumT, Threads>::TempStorage& temp)
{
  const int thread = static_cast<int>(threadIdx.x);
  AccumT partial{};
  if (thread < num_tiles)
  {
    partial = LoadPublished<ScanTileStateT, AccumT>(tile_state, first_tile + thread);
    for (int i = thread + Threads; i < num_tiles; i += Threads)
    {
      partial = reduction_op(partial, LoadPublished<ScanTileStateT, AccumT>(tile_state, first_tile + i));
    }
  }
  return _CUB::BlockReduce<AccumT, Threads>(temp).Reduce(partial, reduction_op, ::cuda::std::min(num_tiles, Threads));
}

/**
 * Segmented reduction with the work divided evenly between the warps, and the parallelism adapted to the segment size.
 *
 * Work is split using merge-path over the segment offsets and one more unit (so empty segments cost one).
 * Each warp owns a contiguous chunk of the output, and finds its starting offset via a search over offsets.
 * Partial results are combined within a block, then combined across blocks using a decoupled lookback scan.
 *
 * Requires CSR offsets: the first offset is zero, the offsets are non-decreasing, and the segments are contiguous
 * (d_begin_offsets + 1 == d_end_offsets).
 *
 * @tparam AccumT
 *   The type of the values of the reduction (trivially copyable and default constructible)
 *
 * @tparam OffsetT
 *   The type of the offsets: 4 or 8 bytes, signed or unsigned
 *
 * @param[in] tile_state
 *   The states of the tiles (blocks), which must have been pre-initialized
 */
template <class PolicySelector,
          class AccumT,
          class OffsetT,
          class InputIteratorT,
          class OutputIteratorT,
          class BeginOffsetIteratorT,
          class EndOffsetIteratorT,
          class ReductionOpT,
          class InitValueT,
          bool OffsetsCSR>
_CCCL_KERNEL_ATTRIBUTES
__launch_bounds__(int(_CUB::detail::current_policy<PolicySelector>().threads_per_block),
                  int(_CUB::detail::current_policy<PolicySelector>().min_blocks_per_multiprocessor)) //
  void DeviceVariableSizeSegmentedReduceKernel(
    const InputIteratorT d_in,
    const OutputIteratorT d_out,
    const BeginOffsetIteratorT d_begin_offsets,
    const EndOffsetIteratorT d_end_offsets,
    const int num_segments,
    ReductionOpT reduction_op,
    const InitValueT init,
    _CUB::ScanTileState<AccumT> tile_state)
{
  static_assert(OffsetsCSR, "DeviceVariableSizeSegmentedReduce needs the caller to guarantee CSR offsets.");

  constexpr auto policy = _CUB::detail::current_policy<PolicySelector>();

  // The vector loads are for pointers to types that can be loaded as a vector.
  constexpr int vec_size = variable_size_can_vectorize<InputIteratorT> ? policy.vec_size : 1;
  static_assert(vec_size > 0 && (vec_size & (vec_size - 1)) == 0, "vec_size must be a power of two");

  using IndexT = typename variable_size_types<OffsetT>::index_t;
  using WorkT  = typename variable_size_types<OffsetT>::work_t;
  using KeyT   = typename arg_index_key<InputIteratorT>::type;

  constexpr int warps_per_block = policy.threads_per_block / 32;
  const int lane                = threadIdx.x & 31;
  const int local_warp          = threadIdx.x >> 5;
  const int block               = blockIdx.x;
  const int warp_id             = blockIdx.x * warps_per_block + local_warp;
  const int num_warps           = gridDim.x * warps_per_block;

  using WarpReduceT = _CUB::WarpReduce<AccumT>;
  __shared__ typename WarpReduceT::TempStorage warp_temp[warps_per_block];

  // Each warp has at most two shared segment pieces (0 = head, 1 = tail) which must be combined within the block.
  __shared__ int warp_piece_segment[2][warps_per_block];
  // (uninitialized: AccumT may have a constructor, which __shared__ variables cannot run)
  __shared__ _CUB::Uninitialized<AccumT> warp_piece_value[2][warps_per_block];

  // Whether the warp owns the start of its first segment.
  __shared__ int warp_starts_here[warps_per_block];

  // Whether the warp owns the end of its last segment.
  __shared__ int warp_ends_here[warps_per_block];

  __shared__ IndexT block_first_begin;
  __shared__ int first_tile_to_add;
  using BlockReduceT = _CUB::BlockReduce<AccumT, policy.threads_per_block>;
  __shared__ typename BlockReduceT::TempStorage reduce_temp;

  // The work is counted from the first offset of the launch (zero for the first launch: later ones have absolute
  // offsets), but the elements are still read at their absolute offsets.
  const IndexT first_offset = static_cast<IndexT>(d_begin_offsets[0]);

  // Assign one contiguous chunk of the work to each warp.
  auto [warp_first_segment, first_element, work_end, work_per_warp] =
    _CUB::detail::segmented_reduce::LoadBalance<WorkT, IndexT>(
      num_segments, d_end_offsets, first_offset, warp_id, num_warps, policy.min_split_size);

  // A warp without work has no segment, so it does not enter the loop below: it has nothing to merge.
  if (warp_first_segment >= num_segments)
  {
    if (lane < 2)
    {
      warp_piece_segment[lane][local_warp] = -1;
    }
    if (lane == 0)
    {
      warp_starts_here[local_warp] = 1;
      warp_ends_here[local_warp]   = 1;
    }
  }

  // Iterate over the segments of this warp in chunks of 32, until the one of the last unit of work.
  for (int seg_base = warp_first_segment; seg_base < num_segments; seg_base += 32)
  {
    // Each thread takes ownership of one segment in the current chunk.
    const int segment = seg_base + lane;
    IndexT seg_begin  = 0;
    IndexT seg_end    = 0;
    if (segment < num_segments)
    {
      seg_begin = static_cast<IndexT>(d_begin_offsets[segment]);
      seg_end   = static_cast<IndexT>(d_end_offsets[segment]);
    }

    // If this is the first segment, account for possible min_split_size rounding at the warp boundary.
    if (seg_base <= warp_first_segment)
    {
      const IndexT first_segment_begin = __shfl_sync(0xffffffffu, seg_begin, 0);
      const IndexT first_segment_end   = __shfl_sync(0xffffffffu, seg_end, 0);

      const bool skip =
        first_element > first_segment_begin
        && (first_segment_end - first_segment_begin <= policy.min_split_size || first_element == first_segment_end);
      if (skip)
      {
        warp_first_segment = seg_base + 1;
        first_element      = first_segment_end;
      }

      const bool no_work = skip && WorkToEnd<WorkT>(first_segment_end, first_offset, seg_base) >= work_end;

      // Initialize the pieces and whether the warp starts and ends its segments here.
      // The warp is assumed to end its last segment here until the last segment is found.
      if (lane < 2)
      {
        warp_piece_segment[lane][local_warp] = -1;
      }
      if (lane == 0)
      {
        warp_starts_here[local_warp] = no_work || skip || first_element == first_segment_begin;
        warp_ends_here[local_warp]   = 1;
      }
      __syncwarp();
      if (no_work)
      {
        break;
      }
    }

    // Check if this is the last segment, based on the amount of work remaining.
    const WorkT work_to_end              = WorkToEnd<WorkT>(seg_end, first_offset, segment);
    const bool at_or_after_first_segment = segment >= warp_first_segment && segment < num_segments;
    const unsigned last_mask = __ballot_sync(0xffffffffu, at_or_after_first_segment && work_to_end >= work_end);
    const bool found_last    = last_mask != 0;
    const int last_lane      = found_last ? __ffs(last_mask) - 1 : 31;
    const bool in_warp       = at_or_after_first_segment && lane <= last_lane;
    const bool is_last       = found_last && lane == last_lane;
    const bool whole_last    = is_last && work_to_end > work_end
                            && (seg_end - seg_begin <= policy.min_split_size || work_to_end == work_end + 1u);

    // If this segment is shared across warps, determine the range owned by this warp.
    const IndexT owned_begin =
      !in_warp ? IndexT{0} : (segment == warp_first_segment ? ::cuda::std::max(seg_begin, first_element) : seg_begin);
    const IndexT owned_end =
      !in_warp ? IndexT{0}
      : (is_last && !whole_last)
        ? first_offset
            + static_cast<IndexT>(
              ::cuda::std::min(static_cast<WorkT>(seg_end - first_offset), work_end - static_cast<WorkT>(segment)))
        : seg_end;
    const IndexT owned_len = ::cuda::std::max(IndexT{0}, owned_end - owned_begin);

    AccumT acc{};

    // One thread fully processes each small or medium segment.
    if (owned_len > 0 && owned_len < policy.medium_segment_size)
    {
      acc = ReduceRangeSerial<vec_size, policy.items_per_thread, policy.small_segment_size, AccumT>(
        d_in, owned_begin, owned_end, reduction_op);
    }

    // Iterate over any large segments, with the whole warp cooperating on each segment.
    unsigned large_mask = __ballot_sync(0xffffffffu, owned_len >= policy.medium_segment_size);
    while (large_mask)
    {
      // Broadcast this segment's start and end to all threads.
      const int owner = __ffs(large_mask) - 1;
      large_mask &= large_mask - 1;
      const IndexT coop_begin = __shfl_sync(0xffffffffu, owned_begin, owner);
      const IndexT coop_end   = __shfl_sync(0xffffffffu, owned_end, owner);

      // The lanes that have elements reduce them; the others are left out of the reduction across the warp.
      int valid_lanes;
      const AccumT lane_partial = ReduceRangeWarp<vec_size, policy.items_per_thread, AccumT>(
        d_in, coop_begin, coop_end, lane, reduction_op, valid_lanes);
      const AccumT total_lane0 = WarpReduceT(warp_temp[local_warp]).Reduce(lane_partial, reduction_op, valid_lanes);
      const AccumT coop_total  = _CUB::ShuffleIndex<32>(total_lane0, 0, 0xffffffffu);
      if (lane == owner)
      {
        acc = coop_total;
      }
    }

    if (in_warp)
    {
      // If this is the first or last segment, check if it is shared with another warp.
      // All other segments are fully owned by the warp.
      bool complete       = true;
      const bool is_first = segment == warp_first_segment;
      if (is_first || is_last)
      {
        const bool ends_here = work_to_end == work_end || whole_last;
        complete             = (!is_first || warp_starts_here[local_warp] != 0) && (!is_last || ends_here);
        if (is_first && local_warp == 0)
        {
          block_first_begin = seg_begin;
        }
        if (is_last)
        {
          warp_ends_here[local_warp] = ends_here;
        }
        if (!complete)
        {
          const int piece                             = is_first ? 0 : 1;
          warp_piece_segment[piece][local_warp]       = segment;
          warp_piece_value[piece][local_warp].Alias() = acc;
        }
      }

      // If the segment is fully owned by this warp, write its value directly to memory.
      if (complete)
      {
        if (seg_begin == seg_end)
        {
          _CUB::detail::reduce::handle_empty_problem(d_out + segment, init);
        }
        else
        {
          _CUB::detail::segmented_reduce::NormalizeReductionOutput(acc, static_cast<KeyT>(seg_begin), d_in);
          _CUB::detail::reduce::finalize_and_store_aggregate(d_out + segment, reduction_op, init, acc);
        }
      }
    }

    if (found_last)
    {
      break;
    }
  }
  __syncwarp();

  // Check if any warps within the block processed only part of a segment.
  // If not, this block has no partial results to combine and can exit.
  const bool has_piece = warp_piece_segment[0][local_warp] >= 0 || warp_piece_segment[1][local_warp] >= 0;
  if (!__syncthreads_or(has_piece))
  {
    return;
  }

  // Merge the partial results across warps in the block using a segmented reduce.
  static_assert(warps_per_block <= 32, "DeviceVariableSizeSegmentedReduce uses WarpReduce to combine partial results.");
  AccumT first_value{};
  int block_first_segment = -1;
  if (local_warp == 0)
  {
    if (lane == 0)
    {
      first_tile_to_add = block;
    }

    // Read head/tail segments and values (if valid) from all warps in the block.
    const int head_segment = lane < warps_per_block ? warp_piece_segment[0][lane] : -1;
    const int tail_segment = lane < warps_per_block ? warp_piece_segment[1][lane] : -1;
    AccumT head_value{};
    AccumT tail_value{};
    if (head_segment >= 0)
    {
      head_value = warp_piece_value[0][lane].Alias();
    }
    if (tail_segment >= 0)
    {
      tail_value = warp_piece_value[1][lane].Alias();
    }

    // Combine head and tail values from the same segment using a shuffle.
    // Then use a segmented reduce to combine runs of heads from the same segment.
    const int previous_head_segment  = __shfl_up_sync(0xffffffffu, head_segment, 1);
    const int previous_tail_segment  = __shfl_up_sync(0xffffffffu, tail_segment, 1);
    const AccumT previous_tail_value = _CUB::ShuffleUp<32>(tail_value, 1, 0, 0xffffffffu);
    const bool starts_run            = lane == 0 || head_segment != previous_head_segment;
    if (starts_run && lane > 0 && head_segment >= 0 && previous_tail_segment == head_segment)
    {
      head_value = reduction_op(previous_tail_value, head_value);
    }
    const AccumT run = WarpReduceT(warp_temp[0]).HeadSegmentedReduce(head_value, starts_run, reduction_op);

    // Determine how to combine this block's partial result(s) with those of neighboring blocks.
    const unsigned run_starts         = __ballot_sync(0xffffffffu, starts_run && head_segment >= 0);
    const int last_run_start          = 31 - __clz(run_starts);
    const bool last_segment_ends_here = warp_ends_here[warps_per_block - 1] != 0;
    const bool tail_open              = __shfl_sync(0xffffffffu, tail_segment, warps_per_block - 1) >= 0;
    const bool first_segment_ends_here =
      __popc(run_starts) > 1 || __ballot_sync(0xffffffffu, tail_segment >= 0) != 0 || last_segment_ends_here;

    // Wait for the tile states to be initialized by the previous kernel.
    _CCCL_PDL_GRID_DEPENDENCY_SYNC();

    // If this block's last segment is open, publish its partial result for the next block.
    first_value = _CUB::ShuffleIndex<32>(run, 0, 0xffffffffu);
    if (!last_segment_ends_here)
    {
      const AccumT last_value = tail_open ? _CUB::ShuffleIndex<32>(tail_value, warps_per_block - 1, 0xffffffffu)
                                          : _CUB::ShuffleIndex<32>(run, last_run_start, 0xffffffffu);
      if (lane == 0)
      {
        tile_state.SetInclusive(blockIdx.x, last_value);
      }
    }

    // Determine which block owns the start of this block's first segment.
    block_first_segment                   = __shfl_sync(0xffffffffu, head_segment, 0);
    const ::cuda::std::uint64_t tile_work = static_cast<::cuda::std::uint64_t>(work_per_warp) * warps_per_block;
    const WorkT first_element_work =
      static_cast<WorkT>(block_first_begin - first_offset) + static_cast<WorkT>(block_first_segment);
    const unsigned start_tile =
      static_cast<unsigned>(static_cast<::cuda::std::uint64_t>(first_element_work) / tile_work);

    // If this block does not own the beginning of its first segment but owns the end, it needs to combine partials.
    const bool needs_carry = warp_starts_here[0] == 0 && first_segment_ends_here && start_tile < blockIdx.x;
    if (lane == 0 && needs_carry)
    {
      first_tile_to_add = static_cast<int>(start_tile);
    }

    // If a run ends in this block and does not carry, write it out.
    if (starts_run && head_segment >= 0)
    {
      const bool is_first_run = lane == 0;
      const bool is_last_run  = lane == last_run_start;
      if (!(is_last_run && !last_segment_ends_here && !tail_open) && !(is_first_run && needs_carry))
      {
        AccumT result = run;
        _CUB::detail::segmented_reduce::NormalizeReductionOutput(
          result, static_cast<KeyT>(d_begin_offsets[head_segment]), d_in);
        _CUB::detail::reduce::finalize_and_store_aggregate(d_out + head_segment, reduction_op, init, result);
      }
    }
  }
  __syncthreads();

  // If this block is responsible for combining partials, read them from ScanTileState and combine them.
  const int num_tiles_to_add = block - first_tile_to_add;
  if (num_tiles_to_add > 0)
  {
    const AccumT carry = SumTiles<policy.threads_per_block, _CUB::ScanTileState<AccumT>, AccumT>(
      tile_state, first_tile_to_add, num_tiles_to_add, reduction_op, reduce_temp);
    if (threadIdx.x == 0)
    {
      AccumT result = reduction_op(carry, first_value);
      _CUB::detail::segmented_reduce::NormalizeReductionOutput(result, static_cast<KeyT>(block_first_begin), d_in);
      _CUB::detail::reduce::finalize_and_store_aggregate(d_out + block_first_segment, reduction_op, init, result);
    }
  }
}
} // namespace detail::segmented_reduce

CUB_NAMESPACE_END
