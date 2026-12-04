// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/iket_support.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/detail/uninitialized_copy.cuh>
#include <cub/detail/warpspeed/special_registers.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/specializations/warp_redux.cuh> // IWYU pragma: keep
#include <cub/warp/warp_reduce.cuh>

#include <cuda/__atomic/atomic.h>
#include <cuda/__cmath/ceil_div.h>
#include <cuda/__cmath/pow2.h>
#include <cuda/__cmath/round_up.h>
#include <cuda/__functional/operator_properties.h>
#include <cuda/__ptx/instructions/get_sreg.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__atomic/order.h>
#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__bit/popcount.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>

#include <nv/target>

CUB_NAMESPACE_BEGIN

namespace detail::warpspeed
{
_CCCL_IKET_CREATE_PUSH_POP_RANGE(LoadTileStates);

// Each word publishes up to 32 independently produced tile aggregates.
inline constexpr int tiles_per_state_word = 32;

template <typename AccumT>
struct tile_partial
{
  ::cuda::std::uint32_t ready;
  AccumT value;
};

// Passing the alignment as a template argument forces constant evaluation on older NVCCs.
template <typename AccumT, ::cuda::std::size_t Alignment = ::cuda::next_power_of_two(sizeof(tile_partial<AccumT>))>
struct alignas(Alignment) tile_descriptor : tile_partial<AccumT>
{};

template <typename AccumT>
struct tile_state_t
{
  // Lookahead runs on SM90 and newer. A native atomic descriptor avoids a separate acquire and payload load.
  // NVHPC supports native atomic descriptors up to eight bytes.
  static constexpr bool uses_packed_storage =
    sizeof(tile_partial<AccumT>) > (_CCCL_CUDA_COMPILER(NVHPC) ? 8 : 16) || !::cuda::is_trivially_copyable_v<AccumT>;
  using storage_type = ::cuda::std::conditional_t<uses_packed_storage, AccumT, tile_descriptor<AccumT>>;

  storage_type* data;
  // Packed storage places the bitmap after the contiguous partials. Native descriptors carry their own ready flag.
  ::cuda::std::uint32_t* ready;
};

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr ::cuda::std::size_t
ready_offset(::cuda::std::size_t num_tiles, ::cuda::std::size_t accum_size)
{
  return ::cuda::round_up(num_tiles * accum_size, alignof(::cuda::std::uint32_t));
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr ::cuda::std::size_t
tile_state_size(::cuda::std::size_t num_tiles, ::cuda::std::size_t accum_size)
{
  return _CUB::detail::warpspeed::ready_offset(num_tiles, accum_size)
       + (::cuda::ceil_div(num_tiles, tiles_per_state_word) * sizeof(::cuda::std::uint32_t));
}

template <typename AccumT>
[[nodiscard]] _CCCL_HOST_DEVICE_API tile_state_t<AccumT> make_tile_state(AccumT* partials, int num_tiles)
{
  if constexpr (tile_state_t<AccumT>::uses_packed_storage)
  {
    auto* ready = reinterpret_cast<char*>(partials) + _CUB::detail::warpspeed::ready_offset(num_tiles, sizeof(AccumT));
    return {partials, reinterpret_cast<::cuda::std::uint32_t*>(ready)};
  }
  else
  {
    return {reinterpret_cast<tile_descriptor<AccumT>*>(partials), nullptr};
  }
}

#if __cccl_ptx_isa >= 860

template <typename AccumT>
_CCCL_DEVICE_API void storeTileAggregate(tile_state_t<AccumT> tiles, AccumT aggr, int index)
{
  if constexpr (tile_state_t<AccumT>::uses_packed_storage)
  {
    _CUB::detail::uninitialized_copy_single(tiles.data + index, aggr);
    // The RMW preserves neighboring bits and extends their release sequences, so readers can
    // synchronize with this publication even after another tile has updated the same word.
    ::cuda::atomic_ref<::cuda::std::uint32_t, ::cuda::thread_scope_device>{tiles.ready[index / tiles_per_state_word]}
      .fetch_or(1u << (index % tiles_per_state_word), ::cuda::std::memory_order_release);
  }
  else
  {
    tile_descriptor<AccumT> descriptor{1, aggr};
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
    __nv_atomic_store(tiles.data + index, &descriptor, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else
    ::cuda::atomic_ref<tile_descriptor<AccumT>, ::cuda::thread_scope_device>{tiles.data[index]}.store(
      descriptor, ::cuda::std::memory_order_relaxed);
#  endif
  }
}

// Load consecutive tiles in lane order. Each warp-wide load of packed readiness bits touches at most two words.
template <int NumTileStatesPerThread, typename AccumT>
_CCCL_DEVICE_API void warpLoadLookahead(
  int laneIdx,
  tile_partial<AccumT> (&outTileStates)[NumTileStatesPerThread],
  tile_state_t<AccumT> tiles,
  int idxTileCur,
  int idxTileNext)
{
  _CCCL_IKET_RANGE_PUSH(LoadTileStates);
  for (int i = 0; i < NumTileStatesPerThread; ++i)
  {
    const unsigned int tile = idxTileCur + (32u * i) + laneIdx;
    if (tile < static_cast<unsigned int>(idxTileNext))
    {
      if constexpr (tile_state_t<AccumT>::uses_packed_storage)
      {
        const auto mask =
          ::cuda::atomic_ref<::cuda::std::uint32_t, ::cuda::thread_scope_device>{
            tiles.ready[tile / tiles_per_state_word]}
            .load(::cuda::std::memory_order_relaxed);
        outTileStates[i].ready = mask & (1u << (tile % tiles_per_state_word));
      }
      else
      {
        tile_descriptor<AccumT> descriptor;
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
        __nv_atomic_load(tiles.data + tile, &descriptor, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else
        descriptor = ::cuda::atomic_ref<tile_descriptor<AccumT>, ::cuda::thread_scope_device>{tiles.data[tile]}.load(
          ::cuda::std::memory_order_relaxed);
#  endif
        outTileStates[i] = descriptor;
      }
    }
  }
  if constexpr (tile_state_t<AccumT>::uses_packed_storage)
  {
    // One acquire fence covers every publication observed by this lane's preceding bitmap loads.
    ::cuda::atomic_thread_fence(::cuda::std::memory_order_acquire, ::cuda::thread_scope_device);
    for (int i = 0; i < NumTileStatesPerThread; ++i)
    {
      if (outTileStates[i].ready != 0)
      {
        outTileStates[i].value = tiles.data[idxTileCur + (32 * i) + laneIdx];
      }
    }
  }
  _CCCL_IKET_RANGE_POP();
}

// warpIncrementalLookahead takes the latest known aggrExclusiveCtaPrev and its tile index, idxTilePrev (which's
// aggregate is NOT included in aggrExclusiveCtaPrev), and computes the aggrExclusiveCta for the next tile of interest,
// idxTileNext (where the returned value will NOT include the aggregate of idxTileNext).
//
// It does so by loading states in chunks of 32 * NumTileStatesPerThread elements, starting at idxTilePrev. From
// the chunk of states, it tries to advance its knowledge of aggrExclusiveCta as much as possible. It loops until it can
// calculate the value of aggrExclusiveCta from the preceding states.
//
// The function must be called from a single warp. All passed arguments must be warp-uniform.
template <int NumTileStatesPerThread, typename AccumT, typename ScanOpT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE AccumT warpIncrementalLookahead(
  SpecialRegisters specialRegisters,
  tile_state_t<AccumT> tiles,
  const int idxTilePrev,
  const AccumT aggrExclusiveCtaPrev,
  const int idxTileNext,
  ScanOpT& scan_op)
{
  const int laneIdx                                       = static_cast<int>(specialRegisters.laneIdx);
  [[maybe_unused]] const ::cuda::std::uint32_t lanemaskEq = ::cuda::ptx::get_sreg_lanemask_eq();

  int idxTileCur             = idxTilePrev;
  AccumT aggrExclusiveCtaCur = aggrExclusiveCtaPrev;

  using warp_reduce_t = WarpReduce<AccumT>;
  static_assert(::cuda::std::is_same_v<typename warp_reduce_t::TempStorage, Uninitialized<NullType>>,
                "WarpReduce for a full warp must not require temporary storage");
  [[maybe_unused]] typename warp_reduce_t::TempStorage temp_storage;

  while (idxTileCur < idxTileNext)
  {
    tile_partial<AccumT> regTmpStates[NumTileStatesPerThread]{};
    _CUB::detail::warpspeed::warpLoadLookahead(laneIdx, regTmpStates, tiles, idxTileCur, idxTileNext);

    for (int idx = 0; idx < NumTileStatesPerThread; ++idx)
    {
      // Bitmask with 1 bits indicating which lane has a tile aggregate
      const ::cuda::std::uint32_t warp_has_aggregate_mask = __ballot_sync(0xffffffffu, regTmpStates[idx].ready != 0);

      // Bitmask with 1 bits for all rightmost lanes having a tile aggregate
      const ::cuda::std::uint32_t warp_right_aggregates_mask = warp_has_aggregate_mask & (~warp_has_aggregate_mask - 1);

      // Cannot reduce if no rightmost tile aggregates
      if (warp_right_aggregates_mask == 0)
      {
        break;
      }

      const ::cuda::std::uint32_t warp_right_aggregates_count = ::cuda::std::popcount(warp_right_aggregates_mask);

      // Accumulate the rightmost tile aggregates
      AccumT local_aggr;
      NV_IF_ELSE_TARGET(
        NV_PROVIDES_SM_80,
        ({ // NOTE: Inlined from warp_reduce_shfl
          if constexpr (is_warp_redux_op_supported_sm80<ScanOpT, AccumT>
                        && ::cuda::has_identity_element_v<ScanOpT, AccumT>)
          {
            const bool use_value = lanemaskEq & warp_right_aggregates_mask;
            const AccumT value   = use_value ? regTmpStates[idx].value : cuda::identity_element<ScanOpT, AccumT>();
            local_aggr           = _CUB::detail::warp_redux_sm80(value, ~0, scan_op);
          }
          else
          {
            // TODO(bgruber): this generates a LOT of SASS. I think it can do better.
            local_aggr =
              warp_reduce_t{temp_storage}.Reduce(regTmpStates[idx].value, scan_op, warp_right_aggregates_count);
          }
        }),
        (local_aggr =
           warp_reduce_t{temp_storage}.Reduce(regTmpStates[idx].value, scan_op, warp_right_aggregates_count);))

      // We never initialized aggrExclusiveCtaCur when starting look ahead at tile 0
      aggrExclusiveCtaCur = idxTileCur == 0 ? local_aggr : scan_op(aggrExclusiveCtaCur, local_aggr);
      idxTileCur += warp_right_aggregates_count;

      // we can only continue on the next 32 tile states, if we consumed all 32 of this iteration
      if (warp_right_aggregates_count < 32)
      {
        break;
      }
    }
  }

  return aggrExclusiveCtaCur; // must only be valid in lane_0
}

// Deterministic version of warpIncrementalLookahead that returns the same aggrExclusiveCta. The difference is that it
// always starts the lookahead from a tile index that is a multiple of 32. The left pointer (idxTilePrev) is itself
// always a multiple of 32, as it starts at 0 and is only ever advanced by whole batches of 32, so the lookahead resumes
// from there directly. Because every reduction begins at the same fixed tiles, no matter which tiles happened to finish
// first, the order in which values are summed is always the same and the result is identical on every run.
// idxTilePrev/aggrExclusiveCtaPrev are updated by reference to the last multiple of 32.
template <int NumTileStatesPerThread, typename AccumT, typename ScanOpT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE AccumT warpIncrementalLookaheadStable(
  SpecialRegisters specialRegisters,
  tile_state_t<AccumT> tiles,
  int& idxTilePrev,
  AccumT& aggrExclusiveCtaPrev,
  const int idxTileNext,
  ScanOpT& scan_op)
{
  const int laneIdx                      = static_cast<int>(specialRegisters.laneIdx);
  const ::cuda::std::uint32_t lanemaskEq = ::cuda::ptx::get_sreg_lanemask_eq();

  int idxTileCur             = idxTilePrev;
  AccumT aggrExclusiveCtaCur = aggrExclusiveCtaPrev;

  using warp_reduce_t = WarpReduce<AccumT>;
  static_assert(::cuda::std::is_same_v<typename warp_reduce_t::TempStorage, Uninitialized<NullType>>,
                "WarpReduce for a full warp must not require temporary storage");
  [[maybe_unused]] typename warp_reduce_t::TempStorage temp_storage;

  while (idxTileCur < idxTileNext)
  {
    tile_partial<AccumT> regTmpStates[NumTileStatesPerThread]{};
    _CUB::detail::warpspeed::warpLoadLookahead(laneIdx, regTmpStates, tiles, idxTileCur, idxTileNext);

    for (int idx = 0; idx < NumTileStatesPerThread; ++idx)
    {
      // Bitmask with 1 bits indicating which lane has a tile aggregate
      const ::cuda::std::uint32_t warp_has_aggregate_mask = __ballot_sync(0xffffffffu, regTmpStates[idx].ready != 0);

      // Bitmask with 1 bits for the contiguous run of lanes having a tile aggregate starting from LSB
      const ::cuda::std::uint32_t warp_right_aggregates_mask = warp_has_aggregate_mask & (~warp_has_aggregate_mask - 1);

      const ::cuda::std::uint32_t warp_right_aggregates_count = ::cuda::std::popcount(warp_right_aggregates_mask);

      // Only reduce once 32 contiguous tile aggregates are available, so the reduction order is fixed.
      const ::cuda::std::uint32_t expected_count =
        static_cast<::cuda::std::uint32_t>((::cuda::std::min) (32, idxTileNext - idxTileCur));
      if (warp_right_aggregates_count < expected_count)
      {
        break;
      }

      const bool use_value    = lanemaskEq & warp_right_aggregates_mask;
      const AccumT value      = use_value ? regTmpStates[idx].value : cuda::identity_element<ScanOpT, AccumT>();
      const AccumT local_aggr = warp_reduce_t{temp_storage}.Reduce(value, scan_op);

      if (expected_count == 32)
      {
        aggrExclusiveCtaCur = idxTileCur == 0 ? local_aggr : scan_op(aggrExclusiveCtaCur, local_aggr);
        idxTileCur += 32;
      }
      else
      {
        const AccumT full_aggr = idxTileCur == 0 ? local_aggr : scan_op(aggrExclusiveCtaCur, local_aggr);
        idxTilePrev            = idxTileCur;
        aggrExclusiveCtaPrev   = aggrExclusiveCtaCur;
        return full_aggr;
      }
    }
  }

  // Only reached when idxTileNext is a multiple of 32; otherwise the final partial batch full aggregate returns inside
  // the loop above.
  idxTilePrev          = idxTileNext;
  aggrExclusiveCtaPrev = aggrExclusiveCtaCur;
  return aggrExclusiveCtaCur; // must only be valid in lane_0
}

#endif // __cccl_ptx_isa >= 860
} // namespace detail::warpspeed

CUB_NAMESPACE_END
