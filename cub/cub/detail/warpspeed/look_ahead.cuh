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
#include <cub/detail/strong_load.cuh>
#include <cub/detail/strong_store.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/detail/warpspeed/special_registers.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/thread/thread_store.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/specializations/warp_redux.cuh> // IWYU pragma: keep
#include <cub/warp/warp_reduce.cuh>

#include <cuda/__cmath/pow2.h>
#include <cuda/__functional/operator_properties.h>
#include <cuda/__memory/is_aligned.h>
#include <cuda/__ptx/instructions/get_sreg.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__atomic/order.h>
#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__bit/popcount.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__cstring/memset.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/underlying_type.h>
#include <cuda/std/__utility/to_underlying.h>
#include <cuda/std/cstdint>

#if !_CCCL_HAS_NV_ATOMIC_BUILTINS()
#  include <cuda/atomic>
#endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()

#include <nv/target>

CUB_NAMESPACE_BEGIN

namespace detail::warpspeed
{
_CCCL_IKET_CREATE_PUSH_POP_RANGE(LoadTileStates);

[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEVAL ::cuda::std::size_t max_native_atomic_size() noexcept
{
#if _CCCL_CUDA_COMPILER(NVHPC)
  return 8;
#else // ^^^ _CCCL_CUDA_COMPILER(NVHPC) ^^^ / vvv !_CCCL_CUDA_COMPILER(NVHPC)  vvv
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90, (return 16;), (return 8;))
#endif // !_CCCL_CUDA_COMPILER(NVHPC)
}

enum class scan_state : ::cuda::std::uint32_t
{
  empty          = 0,
  tile_aggregate = 1,
};

// One ring buffer slot, with its current batch, finished lookahead count, and the prefix of all earlier batches.
template <typename AccumT>
struct lookahead_buffer_state // NOLINT(cppcoreguidelines-pro-type-member-init)
{
  ::cuda::std::uint64_t batch_idx;
  ::cuda::std::uint32_t lookaheads_completed;
  ::cuda::std::uint32_t incoming_prefix_ready;
  AccumT incoming_prefix;
};

// Tickets are handed out monotonically. Each buffer can be recycled after every lookahead reader has finished,
// independently of output stores that only use CTA-local resources.
template <typename AccumT, int NumBuffers>
struct lookahead_batch_state // NOLINT(cppcoreguidelines-pro-type-member-init)
{
  ::cuda::std::uint64_t next_tile_idx;
  lookahead_buffer_state<AccumT> buffers[NumBuffers];
};

template <typename AccumT>
struct tile_state_unaligned_t // NOLINT(cppcoreguidelines-pro-type-member-init)
{
  scan_state state;
  AccumT value;
};

// some older nvcc versions do not evaluate next_power_of_two() at compile time when called inside an attribute, so we
// have to force constant evaluation by assigning the result to a template parameter
template <typename AccumT,
          ::cuda::std::size_t Alignment = ::cuda::next_power_of_two(sizeof(tile_state_unaligned_t<AccumT>))>
struct alignas(Alignment) tile_state_t : tile_state_unaligned_t<AccumT>
{};

// Device-scope atomic operations on plain integers in global memory. They use the compiler built-ins where available,
// because those compile a lot faster than <cuda/atomic>.
template <typename T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T atomic_load_acquire(T* ptr) noexcept
{
#if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  T res;
  __nv_atomic_load(ptr, &res, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
  return res;
#else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  return ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.load(::cuda::std::memory_order_acquire);
#endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

template <typename T>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void atomic_store_relaxed(T* ptr, T val) noexcept
{
#if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  __nv_atomic_store(ptr, &val, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.store(val, ::cuda::std::memory_order_relaxed);
#endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

template <typename T>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void atomic_store_release(T* ptr, T val) noexcept
{
#if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  __nv_atomic_store(ptr, &val, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
#else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.store(val, ::cuda::std::memory_order_release);
#endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

template <typename T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T atomic_fetch_add_relaxed(T* ptr, T val) noexcept
{
#if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  return __nv_atomic_fetch_add(ptr, val, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  return ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.fetch_add(val, ::cuda::std::memory_order_relaxed);
#endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

template <typename T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T atomic_fetch_add_acq_rel(T* ptr, T val) noexcept
{
#if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  return __nv_atomic_fetch_add(ptr, val, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
#else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  return ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.fetch_add(val, ::cuda::std::memory_order_acq_rel);
#endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

#if __cccl_ptx_isa >= 860

template <typename AccumT>
_CCCL_DEVICE_API void
storeTileAggregate(tile_state_t<AccumT>* ptrTileStates, scan_state scanState, AccumT aggr, int index, int num_tiles)
{
  _CCCL_ASSERT(::cuda::is_aligned(ptrTileStates, alignof(tile_state_t<AccumT>)), "");
  _CCCL_ASSERT(index >= 0 && index < num_tiles, "Reading out of bounds tile state");

  if constexpr (sizeof(tile_state_t<AccumT>) <= _CUB::detail::warpspeed::max_native_atomic_size()
                && ::cuda::is_trivially_copyable_v<tile_state_t<AccumT>>)
  {
    static_assert(::cuda::is_power_of_two(sizeof(tile_state_t<AccumT>)));

#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
    tile_state_t<AccumT> tmp{scanState, aggr};
    __nv_atomic_store(ptrTileStates + index, &tmp, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
    ::cuda::atomic_ref<tile_state_t<AccumT>, ::cuda::std::thread_scope_device>{ptrTileStates[index]}.store(
      tile_state_t<AccumT>{scanState, aggr}, ::cuda::std::memory_order_relaxed);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
  }
  else
  {
    _CUB::ThreadStore<STORE_CG>(&ptrTileStates[index].value, aggr);
    using state_int = ::cuda::std::underlying_type_t<scan_state>;
    _CUB::detail::store_release(
      reinterpret_cast<state_int*>(&ptrTileStates[index].state), static_cast<state_int>(scanState));
  }
}

// Resets a tile state to empty, so a ring buffer slot can be reused by a later batch.
//
// A tile state that fits into a native atomic is published by storeTileAggregate() with a relaxed atomic store. Reading
// that value does not order the publishing store before a later plain store, so the reset must be atomic as well.
// Larger tile states are published by a release store of the state, which every reader acquires before the slot is
// recycled, so a plain store suffices for them.
template <typename AccumT>
_CCCL_DEVICE_API void resetTileState(tile_state_t<AccumT>* ptrTileState)
{
  static_assert(::cuda::std::to_underlying(scan_state::empty) == 0);
  _CCCL_ASSERT(::cuda::is_aligned(ptrTileState, alignof(tile_state_t<AccumT>)), "");

  if constexpr (sizeof(tile_state_t<AccumT>) <= _CUB::detail::warpspeed::max_native_atomic_size()
                && ::cuda::is_trivially_copyable_v<tile_state_t<AccumT>>)
  {
    static_assert(::cuda::is_power_of_two(sizeof(tile_state_t<AccumT>)));
    // zero the padding bytes as well, like the initialization of the tile states does
    tile_state_t<AccumT> tmp;
    ::cuda::std::memset(&tmp, 0, sizeof(tmp));

#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
    __nv_atomic_store(ptrTileState, &tmp, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
    ::cuda::atomic_ref<tile_state_t<AccumT>, ::cuda::std::thread_scope_device>{*ptrTileState}.store(
      tmp, ::cuda::std::memory_order_relaxed);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
  }
  else
  {
    *ptrTileState = tile_state_t<AccumT>{};
  }
}

template <typename AccumT>
_CCCL_DEVICE_API tile_state_t<AccumT> loadTileAggregate(tile_state_t<AccumT>* ptrTileStates, int index, int num_tiles)
{
  _CCCL_ASSERT(::cuda::is_aligned(ptrTileStates, alignof(tile_state_t<AccumT>)), "");
  _CCCL_ASSERT(index >= 0 && index < num_tiles, "Reading out of bounds tile state");

  tile_state_t<AccumT> res;
  if constexpr (sizeof(tile_state_t<AccumT>) <= _CUB::detail::warpspeed::max_native_atomic_size()
                && ::cuda::is_trivially_copyable_v<tile_state_t<AccumT>>)
  {
    static_assert(::cuda::is_power_of_two(sizeof(tile_state_t<AccumT>)));
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
    __nv_atomic_load(ptrTileStates + index, &res, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
    res = ::cuda::atomic_ref<tile_state_t<AccumT>, ::cuda::std::thread_scope_device>{ptrTileStates[index]}.load(
      ::cuda::std::memory_order_relaxed);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
  }
  else
  {
    using state_int = ::cuda::std::underlying_type_t<scan_state>;
    res.state       = static_cast<scan_state>(
      _CUB::detail::load_acquire(reinterpret_cast<const state_int*>(&ptrTileStates[index].state)));
    res.value = _CUB::ThreadLoad<LOAD_CG>(&ptrTileStates[index].value);
  }
  return res;
}

// warpLoadLookahead loads tmp states:
//   idxTileCur + [0; 32 * NumTileStatesPerThread[
//
// The states are loaded in laneId order and warp-strided:
//
// outTmpStates[0] contains:
//   Lane 0:  idxTileCur + 0
//   Lane 1:  idxTileCur + 1
//   ...
//   Lane 31: idxTileCur + 31
//
// outTmpStates[1] contains:
//   Lane 0: idxTileCur + 32
//   ...
//   Lane 31 idxTileCur + 63
//
// If the index idxTileCur + ii of the loaded state is equal to or exceeds idxTileNext, i.e., idxTileCur + ii >=
// idxTileNext, then the state is not loaded from memory and set to empty.
template <int NumTileStatesPerThread, typename AccumT>
_CCCL_DEVICE_API void warpLoadLookahead(
  int laneIdx,
  tile_state_t<AccumT> (&outTileStates)[NumTileStatesPerThread],
  tile_state_t<AccumT>* ptrTileStates,
  int idxTileCur,
  int idxTileNext,
  int num_tiles)
{
  _CCCL_IKET_RANGE_PUSH(LoadTileStates);
  for (int i = 0; i < NumTileStatesPerThread; ++i)
  {
    const int idxTileLookahead = idxTileCur + (32 * i) + laneIdx;
    if (idxTileLookahead < idxTileNext)
    {
      outTileStates[i] = _CUB::detail::warpspeed::loadTileAggregate(ptrTileStates, idxTileLookahead, num_tiles);
    }
    else
    {
      // If we are looking ahead of idxTileNext, then set state to empty
      outTileStates[i].state = scan_state::empty;
    }
  }
  _CCCL_IKET_RANGE_POP();
}

// warpIncrementalLookahead takes the latest known aggrExclusiveCtaPrev and its tile index, idxTilePrev (which's
// aggregate is NOT included in aggrExclusiveCtaPrev), and computes the aggrExclusiveCta for the next tile of interest,
// idxTileNext (where the returned value will NOT include the aggregate of idxTileNext).
//
// It does so by loading states in chunks of 32 * NumTileStatesPerThread elements, starting from idxTilePrev + 1. From
// the chunk of states, it tries to advance its knowledge of aggrExclusiveCta as much as possible. It loops until it can
// calculate the value of aggrExclusiveCta from the preceding states.
//
// The function must be called from a single warp. All passed arguments must be warp-uniform.
template <int NumTileStatesPerThread, bool HasPrefix = false, typename AccumT, typename ScanOpT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE AccumT warpIncrementalLookahead(
  SpecialRegisters specialRegisters,
  tile_state_t<AccumT>* ptrTileStates,
  const int idxTilePrev,
  const AccumT aggrExclusiveCtaPrev,
  const int idxTileNext,
  ScanOpT& scan_op,
  const int num_tiles)
{
  const int laneIdx                                       = static_cast<int>(specialRegisters.laneIdx);
  [[maybe_unused]] const ::cuda::std::uint32_t lanemaskEq = ::cuda::ptx::get_sreg_lanemask_eq();

  int idxTileCur             = idxTilePrev;
  AccumT aggrExclusiveCtaCur = aggrExclusiveCtaPrev;

  using warp_reduce_t = WarpReduce<AccumT>;
  static_assert(::cuda::std::is_same_v<typename warp_reduce_t::TempStorage, Uninitialized<NullType>>,
                "WarpReduce for a full warp must not require temporary storage");
  [[maybe_unused]] typename warp_reduce_t::TempStorage temp_storage; // NOLINT(misc-const-correctness)

  while (idxTileCur < idxTileNext)
  {
    tile_state_t<AccumT> regTmpStates[NumTileStatesPerThread];
    _CUB::detail::warpspeed::warpLoadLookahead(laneIdx, regTmpStates, ptrTileStates, idxTileCur, idxTileNext, num_tiles);

    for (int idx = 0; idx < NumTileStatesPerThread; ++idx)
    {
      // Bitmask with 1 bits indicating which lane has a tile aggregate
      const ::cuda::std::uint32_t warp_has_aggregate_mask =
        ::__ballot_sync(0xffffffffu, regTmpStates[idx].state == scan_state::tile_aggregate);

      // Bitmask with 1 bits for all rightmost lanes having a tile aggregate
      const ::cuda::std::uint32_t warp_right_aggregates_mask = warp_has_aggregate_mask & (~warp_has_aggregate_mask - 1);

      // Cannot reduce if no rightmost tile aggregates
      if (warp_right_aggregates_mask == 0)
      {
        break;
      }

      const ::cuda::std::uint32_t warp_right_aggregates_count = ::cuda::std::popcount(warp_right_aggregates_mask);

      // Accumulate the rightmost tile aggregates
      AccumT local_aggr; // NOLINT(cppcoreguidelines-pro-type-member-init) assigned below
      NV_IF_ELSE_TARGET(
        NV_PROVIDES_SM_80,
        ({ // NOTE: Inlined from warp_reduce_shfl
          // A full warp reduction over the identity element in the lanes without a tile aggregate is a lot cheaper than
          // a reduction of a runtime number of lanes. 128-bit integers are excluded, since they got slower.
          if constexpr (::cuda::has_identity_element_v<ScanOpT, AccumT> && sizeof(AccumT) <= 8)
          {
            const bool use_value = lanemaskEq & warp_right_aggregates_mask;
            const AccumT value   = use_value ? regTmpStates[idx].value : ::cuda::identity_element<ScanOpT, AccumT>();
            if constexpr (is_warp_redux_op_supported<ScanOpT, AccumT>)
            {
              // warp_redux always returns a value on SM80+
              local_aggr = *_CUB::detail::warp_redux(value, ~0u, scan_op);
            }
            else
            {
              local_aggr = warp_reduce_t{temp_storage}.Reduce(value, scan_op);
            }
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

      // The first batch has no prefix when starting at tile 0. Later batches are seeded by the preceding batch sum.
      aggrExclusiveCtaCur = !HasPrefix && idxTileCur == 0 ? local_aggr : scan_op(aggrExclusiveCtaCur, local_aggr);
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
template <int NumTileStatesPerThread, bool HasPrefix = false, typename AccumT, typename ScanOpT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE AccumT warpIncrementalLookaheadStable(
  SpecialRegisters specialRegisters,
  tile_state_t<AccumT>* ptrTileStates,
  int& idxTilePrev,
  AccumT& aggrExclusiveCtaPrev,
  const int idxTileNext,
  ScanOpT& scan_op,
  const int num_tiles)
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
    tile_state_t<AccumT> regTmpStates[NumTileStatesPerThread];
    _CUB::detail::warpspeed::warpLoadLookahead(laneIdx, regTmpStates, ptrTileStates, idxTileCur, idxTileNext, num_tiles);

    for (int idx = 0; idx < NumTileStatesPerThread; ++idx)
    {
      // Bitmask with 1 bits indicating which lane has a tile aggregate
      const ::cuda::std::uint32_t warp_has_aggregate_mask =
        ::__ballot_sync(0xffffffffu, regTmpStates[idx].state == scan_state::tile_aggregate);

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
      const AccumT value      = use_value ? regTmpStates[idx].value : ::cuda::identity_element<ScanOpT, AccumT>();
      const AccumT local_aggr = warp_reduce_t{temp_storage}.Reduce(value, scan_op);

      if (expected_count == 32)
      {
        aggrExclusiveCtaCur = !HasPrefix && idxTileCur == 0 ? local_aggr : scan_op(aggrExclusiveCtaCur, local_aggr);
        idxTileCur += 32;
      }
      else
      {
        const AccumT full_aggr = !HasPrefix && idxTileCur == 0 ? local_aggr : scan_op(aggrExclusiveCtaCur, local_aggr);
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
