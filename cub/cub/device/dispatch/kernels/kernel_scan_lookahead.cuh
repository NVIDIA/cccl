// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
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

#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/detail/deferred_parameter.cuh>
#include <cub/detail/iket_support.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/detail/warpspeed/allocators/smem_allocator.cuh>
#include <cub/detail/warpspeed/look_ahead.cuh>
#include <cub/detail/warpspeed/resource/smem_phase.cuh>
#include <cub/detail/warpspeed/resource/smem_ref.cuh>
#include <cub/detail/warpspeed/resource/smem_resource.cuh>
#include <cub/detail/warpspeed/resource/smem_stage.cuh>
#include <cub/detail/warpspeed/special_registers.cuh>
#include <cub/detail/warpspeed/squad/load_store.cuh>
#include <cub/detail/warpspeed/squad/squad.cuh>
#include <cub/detail/warpspeed/sync_handler.cuh>
#include <cub/detail/warpspeed/values.cuh>
#include <cub/device/dispatch/tuning/tuning_scan.cuh>
#include <cub/thread/thread_reduce.cuh>
#include <cub/thread/thread_scan.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cub/warp/warp_scan.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__functional/operator_properties.h>
#include <cuda/__iterator/contiguous_iterator_adaptor.h>
#include <cuda/__memory/aligned_ptr.h>
#include <cuda/__ptx/instructions/clusterlaunchcontrol.h> // IWYU pragma: keep
#include <cuda/std/__algorithm/clamp.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cccl/cuda_capabilities.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/to_underlying.h>
#include <cuda/std/array>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>

#include <nv/target>

#ifdef _CCCL_ENABLE_IKET
#  include <cub/agent/agent_scan.cuh>
#endif // defined(_CCCL_ENABLE_IKET)

CUB_NAMESPACE_BEGIN

namespace detail::scan
{
namespace __cub_detail  = _CUB::detail;
namespace __scan_detail = _CUB::detail::scan;

_CCCL_IKET_CREATE_PUSH_POP_RANGE(Prologue);
_CCCL_IKET_CREATE_START_END_RANGE(SquadReduce);
_CCCL_IKET_CREATE_START_END_RANGE(SquadScan);
_CCCL_IKET_CREATE_START_END_RANGE(SquadLoadAndNextIdx);
_CCCL_IKET_CREATE_START_END_RANGE(SquadStore);
// _CCCL_IKET_CREATE_PUSH_POP_RANGE(Load); // Already declared in cub/agent/agent_scan.cuh, can't declare again
_CCCL_IKET_CREATE_PUSH_POP_RANGE(NextIdx);
_CCCL_IKET_CREATE_START_END_RANGE(SquadLookahead);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(GetNextIdx);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(ReduceThreadWarp);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(ReduceSquad);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(StoreTileAggregate);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(IncludeThreadWarpAggr);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(IncludeCtaAggr);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(ThreadScan);

_CCCL_HOST_DEVICE_API constexpr int num_total_threads(const ScanLookaheadPolicy& policy)
{
  const auto num_total_warps =
    (2 * policy.reduce_and_scan_warps) + 1 /*num_load_and_sched_warps*/ + 1 /*num_lookahead_warps*/
    + 1 /*num_store_warps*/;
  return num_total_warps * warp_threads;
}

template <typename InputT, typename OutputT, typename AccumT>
struct scanKernelParams
{
  const InputT* ptrIn;
  OutputT* ptrOut;
  warpspeed::tile_state_t<AccumT>* ptrTileStates;
  ::cuda::std::uint32_t* atomicCounter;
  ::cuda::std::size_t numElem;
  int numStages;
};

template <typename InputT, typename OutputT, typename AccumT, int NumBuffers>
struct scan_batch_kernel_params
{
  const InputT* ptrIn;
  OutputT* ptrOut;
  warpspeed::tile_state_t<AccumT>* ptrTileStates;
  warpspeed::lookahead_batch_state<AccumT, NumBuffers>* batchState;
  ::cuda::std::size_t numElem;
  int numStages;
};

// holds all scan kernel resources
// Passed instead of the input iterator when the input is a pointer, so the loaded elements are used as they are
struct no_input_rebind
{};

// The input iterator when it is an adaptor that the kernel unwraps, otherwise \c no_input_rebind
template <typename InputIteratorT>
using input_rebind_t =
  ::cuda::std::conditional_t<::cuda::__iter_can_unwrap<InputIteratorT>, InputIteratorT, no_input_rebind>;

// Base class of the closure holding the input iterator to rebind. Empty for \c no_input_rebind, so the closure keeps
// its layout when the input is a pointer.
template <typename InputRebindT>
struct input_rebind_holder
{
  InputRebindT input_rebind;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE explicit input_rebind_holder(const InputRebindT& it)
      : input_rebind(it)
  {}
};

template <>
struct input_rebind_holder<no_input_rebind>
{
  _CCCL_DEVICE_API _CCCL_FORCEINLINE explicit input_rebind_holder(no_input_rebind) {}
};

template <typename InputIteratorT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE auto make_input_rebind([[maybe_unused]] const InputIteratorT& d_in)
  -> input_rebind_t<InputIteratorT>
{
  if constexpr (::cuda::__iter_can_unwrap<InputIteratorT>)
  {
    return d_in;
  }
  else
  {
    return {};
  }
}

template <typename PolicySelector, typename InputT, typename OutputT, typename AccumT>
struct ScanResources
{
  static constexpr ScanLookaheadPolicy policy = _CUB::detail::current_policy<PolicySelector>().lookahead;

  // align to at least 16 bytes (InputT/OutputT may be aligned higher) so each stage starts correctly aligned
  struct alignas((::cuda::std::max) ({::cuda::std::size_t{16}, alignof(InputT), alignof(OutputT)})) in_out_t
  {
    // the tile_size size is a multiple of the warp size, and thus for sure a multiple of 16
    static_assert(policy.tile_size() % 16 == 0, "tile_size must be multiple of 16");

    // therefore, unaligned inputs need exactly 16 bytes extra for overcopying (tail padding = 16 - head padding)
    ::cuda::std::byte inout[(policy.tile_size() * sizeof(InputT)) + 16];
  };
  static_assert(alignof(in_out_t) >= alignof(InputT));
  static_assert(alignof(in_out_t) >= alignof(OutputT));
  using thread_and_warp_aggr_t = AccumT[_CUB::detail::scan::squad_reduce(policy).threadCount()
                                        + _CUB::detail::scan::squad_reduce(policy).warpCount()];

  _CUB::detail::warpspeed::SmemResource<in_out_t> smemInOut; // will also be used to stage the output (as
                                                             // OutputT) for the bulk copy
  _CUB::detail::warpspeed::SmemResource<uint4> smemNextBlockIdx;
  _CUB::detail::warpspeed::SmemResource<AccumT> smemAggrExclusiveCta;
  _CUB::detail::warpspeed::SmemResource<thread_and_warp_aggr_t> smemThreadAndWarpAggr;
};

template <typename PolicySelector, typename InputT, typename OutputT, typename AccumT>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto
allocResources(warpspeed::SyncHandler& syncHandler, warpspeed::SmemAllocator& smemAllocator, int numStages)
  -> ScanResources<PolicySelector, InputT, OutputT, AccumT>
{
  using ScanResourcesT         = ScanResources<PolicySelector, InputT, OutputT, AccumT>;
  using in_out_t               = typename ScanResourcesT::in_out_t;
  using thread_and_warp_aggr_t = typename ScanResourcesT::thread_and_warp_aggr_t;

  constexpr auto policy = _CUB::detail::current_policy<PolicySelector>().lookahead;

  const int num_aggr_exclusive_cta_stages =
    policy.lookahead_stages > 0 ? policy.lookahead_stages : (::cuda::std::max) (1, numStages + policy.lookahead_stages);

  ScanResourcesT res = {
    _CUB::detail::warpspeed::SmemResource<in_out_t>(syncHandler, smemAllocator, warpspeed::Stages{numStages}),
    _CUB::detail::warpspeed::SmemResource<uint4>(syncHandler, smemAllocator, warpspeed::Stages{numStages}),
    _CUB::detail::warpspeed::SmemResource<AccumT>(
      syncHandler, smemAllocator, warpspeed::Stages{num_aggr_exclusive_cta_stages}),
    _CUB::detail::warpspeed::SmemResource<thread_and_warp_aggr_t>(
      syncHandler, smemAllocator, warpspeed::Stages{numStages}),
  };

  _CUB::detail::scan::setup_scan_resources(
    policy,
    syncHandler,
    smemAllocator,
    res.smemInOut,
    res.smemNextBlockIdx,
    res.smemAggrExclusiveCta,
    res.smemThreadAndWarpAggr);

  return res;
}

#if __cccl_ptx_isa >= 860

_CCCL_DEVICE_API inline void squadGetNextBlockIdx(const warpspeed::Squad& squad, warpspeed::SmemRef<uint4>& refDestSmem)
{
  if (squad.isLeaderThread())
  {
    ::cuda::ptx::clusterlaunchcontrol_try_cancel(&refDestSmem.data(), refDestSmem.ptrCurBarrierRelease());
  }
  refDestSmem.squadIncreaseTxCount(squad, refDestSmem.sizeBytes());
}

_CCCL_DEVICE_API inline void squadGetNextBlockIdxAtomic(
  const warpspeed::Squad& squad, warpspeed::SmemRef<uint4>& refDestSmem, ::cuda::std::uint32_t* atomicCounter)
{
  if (squad.isLeaderThread())
  {
    refDestSmem.data().x = ::atomicAdd(atomicCounter, 1u);
  }
}

// Claims the next global tile of a batched scan. Tiles are handed out monotonically across batches; the batch gate
// separately protects access to the reusable tile state buffers.
_CCCL_DEVICE_API inline void squadGetNextBlockIdxBatch(
  const warpspeed::Squad& squad, warpspeed::SmemRef<uint4>& refDestSmem, ::cuda::std::uint64_t* next_tile_idx)
{
  if (squad.isLeaderThread())
  {
    // Reuse the CLC result slot by packing the 64-bit ticket into its low and high 32-bit fields.
    const auto next_tile = _CUB::detail::warpspeed::atomic_fetch_add_relaxed(next_tile_idx, ::cuda::std::uint64_t{1});
    refDestSmem.data().x = static_cast<::cuda::std::uint32_t>(next_tile);
    refDestSmem.data().y = static_cast<::cuda::std::uint32_t>(next_tile >> 32);
  }
}

template <typename Tp, typename ScanOpT>
_CCCL_DEVICE_API Tp warpReduce(const Tp input, ScanOpT& scan_op)
{
  using warp_reduce_t = WarpReduce<Tp>;
  static_assert(::cuda::std::is_same_v<typename warp_reduce_t::TempStorage, Uninitialized<NullType>>,
                "WarpReduce for a full warp must not require temporary storage");
  typename warp_reduce_t::TempStorage temp_storage;
  return warp_reduce_t{temp_storage}.Reduce(input, scan_op);
}

template <typename Tp, typename ScanOpT>
_CCCL_DEVICE_API Tp warpReducePartial(const Tp input, ScanOpT& scan_op, const int num_items)
{
  using warp_reduce_t = WarpReduce<Tp>;
  static_assert(::cuda::std::is_same_v<typename warp_reduce_t::TempStorage, Uninitialized<NullType>>,
                "WarpReduce for a full warp must not require temporary storage");
  typename warp_reduce_t::TempStorage temp_storage;
  return warp_reduce_t{temp_storage}.Reduce(input, scan_op, num_items);
}

template <typename Tp, typename ScanOpT>
_CCCL_DEVICE_API Tp warpScanExclusive(const Tp regInput, ScanOpT& scan_op)
{
  using warp_scan_t = WarpScan<Tp>;
  static_assert(::cuda::std::is_same_v<typename warp_scan_t::TempStorage, Uninitialized<NullType>>,
                "WarpScan for a full warp must not require temporary storage");
  typename warp_scan_t::TempStorage temp_storage;
  Tp result;
  warp_scan_t{temp_storage}.ExclusiveScan(regInput, result, scan_op);
  return result;
}

template <typename Tp, typename ScanOpT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE Tp
warpScanExclusivePartial(Tp regInput, ScanOpT& scan_op, const int num_items, bool this_lane_is_valid)
{
  // if we have an identity, just fill the out-of-bounds items with it and use the full warp scan, since it's faster
  if constexpr (cuda::has_identity_element_v<ScanOpT, Tp>)
  {
    if (!this_lane_is_valid)
    {
      regInput = ::cuda::identity_element<ScanOpT, Tp>();
    }
    return _CUB::detail::scan::__scan_detail::warpScanExclusive(regInput, scan_op);
  }
  else
  {
    using warp_scan_t = WarpScan<Tp>;
    static_assert(::cuda::std::is_same_v<typename warp_scan_t::TempStorage, Uninitialized<NullType>>,
                  "WarpScan for a full warp must not require temporary storage");
    Tp result;
    typename warp_scan_t::TempStorage temp_storage;
    warp_scan_t{temp_storage}.ExclusiveScanPartial(regInput, result, scan_op, num_items);
    return result;
  }
}

template <typename ScanOpT, typename Tp, ::cuda::std::size_t ElemPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void fillWithIdentity(Tp (&regAggrInclusive)[ElemPerThread], int valid_items)
{
  // if we are in the last tile and have an identity, fill the invalid array items with it
  if constexpr (::cuda::has_identity_element_v<ScanOpT, Tp>)
  {
    for (int i = 0; i < ElemPerThread; ++i)
    {
      if (i >= valid_items)
      {
        regAggrInclusive[i] = ::cuda::identity_element<ScanOpT, Tp>();
      }
    }
  }
}

template <bool IsInclusive, bool IsLastTile, typename Tp, ::cuda::std::size_t ElemPerThread, typename ScanOpT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
threadScanPartial(Tp (&regAggrInclusive)[ElemPerThread], ScanOpT& scan_op, Tp prefix, bool use_prefix, int valid_items)
{
  // skip the partial scan if we have an identity
  if constexpr (IsLastTile && !::cuda::has_identity_element_v<ScanOpT, Tp>)
  {
    if constexpr (IsInclusive)
    {
      _CUB::detail::scan::__cub_detail::ThreadScanInclusivePartial(
        regAggrInclusive, regAggrInclusive, scan_op, valid_items, prefix, use_prefix);
    }
    else
    {
      _CUB::detail::scan::__cub_detail::ThreadScanExclusivePartial(
        regAggrInclusive, regAggrInclusive, scan_op, valid_items, prefix, use_prefix);
    }
  }
  else
  {
    if constexpr (IsInclusive)
    {
      _CUB::detail::scan::__cub_detail::ThreadScanInclusive(
        regAggrInclusive, regAggrInclusive, scan_op, prefix, use_prefix);
    }
    else
    {
      _CUB::detail::scan::__cub_detail::ThreadScanExclusive(
        regAggrInclusive, regAggrInclusive, scan_op, prefix, use_prefix);
    }
  }
}

// Similar to CUB agents, this closure just aggregates common constants so the device functions implementing the
// lookahead scan kernel can have lighter signatures. Each squad uses an instance of this to provide its context. In
// principle, it does not hold any mutable state. But it refers to the shared scan resources (SMEM + barriers etc.).
template <typename PolicySelector,
          typename InputT,
          typename OutputT,
          typename AccumT,
          typename ScanOpT,
          typename RealInitValueT,
          bool ForceInclusive,
          bool IsDeferred,
          typename ParamsT,
          bool StableReductionOrder = false,
          bool CheckTileBounds      = false,
          typename InputRebindT     = no_input_rebind>
struct lookahead_scan_closure : input_rebind_holder<InputRebindT>
{
  static constexpr ScanLookaheadPolicy policy               = _CUB::detail::current_policy<PolicySelector>().lookahead;
  static constexpr warpspeed::SquadDesc squadReduce         = _CUB::detail::scan::squad_reduce(policy);
  static constexpr warpspeed::SquadDesc squadScan           = _CUB::detail::scan::squad_scan(policy);
  static constexpr warpspeed::SquadDesc squadLoadAndNextIdx = _CUB::detail::scan::squad_load_and_next_idx(policy);
  static constexpr warpspeed::SquadDesc squadLookahead      = _CUB::detail::scan::squad_lookahead(policy);
  static constexpr warpspeed::SquadDesc squadStore          = _CUB::detail::scan::squad_store(policy);

  static constexpr ::cuda::std::array<warpspeed::SquadDesc, 5> scanSquads = {
    _CUB::detail::scan::squad_reduce(policy),
    _CUB::detail::scan::squad_scan(policy),
    _CUB::detail::scan::squad_load_and_next_idx(policy),
    _CUB::detail::scan::squad_lookahead(policy),
    _CUB::detail::scan::squad_store(policy),
  };

  // If the output elements are larger than the input elements, the output of a tile does not fit into the SMEM tile
  // buffer at once and the scan squad has to issue multiple bulk stores itself. Otherwise, the store squad does it.
  static constexpr bool scanSquadStores = sizeof(OutputT) > sizeof(InputT);

  static constexpr int tile_size                  = policy.tile_size();
  static constexpr int lookahead_items_per_thread = policy.lookahead_items_per_thread;

  // We might try to instantiate the kernel with huge types which would lead to a small tile size. Ensure its never 0
  static constexpr int elemPerThread = policy.items_per_thread;
  static_assert(elemPerThread * squadReduce.threadCount() == tile_size, "Invalid tuning policy");

  // Inclusive scan if no init_value type is provided
  static constexpr bool hasInit     = !::cuda::std::is_same_v<RealInitValueT, NullType>;
  static constexpr bool isInclusive = ForceInclusive || !hasInit;

  using scan_resources_t       = ScanResources<PolicySelector, InputT, OutputT, AccumT>;
  using in_out_t               = typename scan_resources_t::in_out_t;
  using thread_and_warp_aggr_t = typename scan_resources_t::thread_and_warp_aggr_t;

  const warpspeed::SpecialRegisters specialRegisters;
  const ParamsT params;
  mutable ScanOpT scan_op; // mutable, so we can support non-const operator()
  const RealInitValueT real_init_value;
  scan_resources_t res; // this is the only shared mutable state

  // Loads the items of a thread from the tile in shared memory. If the input iterator is an adaptor, shared memory
  // holds the elements it adapts, which are read through the adaptor.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  load_thread_items(const warpspeed::Squad& squad, AccumT (&regItems)[elemPerThread], const InputT* smem_tile) const
  {
    if constexpr (::cuda::std::is_same_v<InputRebindT, no_input_rebind>)
    {
      _CUB::detail::warpspeed::squadLoadSmem<policy.__smem_load == __smem_access::words>(squad, regItems, smem_tile);
    }
    else
    {
      InputT regLoaded[elemPerThread];
      _CUB::detail::warpspeed::squadLoadSmem<policy.__smem_load == __smem_access::words>(squad, regLoaded, smem_tile);
      auto it = this->input_rebind;
      ::cuda::__rebind_iterator_adaptor(it, +regLoaded);
      for (int i = 0; i < elemPerThread; ++i)
      {
        regItems[i] = it[i];
      }
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  wait_for_batch(const warpspeed::Squad& squad, ::cuda::std::uint64_t global_tile_idx) const
  {
    // Scan waits for lookahead's tile prefix in shared memory; store waits for scan's output tile.
    // These per-tile waits already enforce readiness, so they don't need to wait at the global batch gate.
    if (squad == squadScan || squad == squadStore) // NOLINT(cppcoreguidelines-slicing)
    {
      return;
    }
    // Load, reduce, and lookahead wait until this ring slot belongs to the required batch.
    const auto required_batch         = global_tile_idx / policy.tiles_per_batch;
    auto& buffer                      = params.batchState->buffers[required_batch % policy.num_buffers];
    constexpr int batch_wait_delay_ns = 64; // TODO: make this tuning parameter
    while (_CUB::detail::warpspeed::atomic_load_acquire(&buffer.batch_idx) != required_batch)
    {
      _CUB::detail::always_delay<batch_wait_delay_ns>();
    }
    // Only lookahead needs the preceding batches' prefix; load and reduce can start before it is published.
    // Slice is intentional, see SquadDesc::operator==().
    if (squad == squadLookahead && required_batch != 0) // NOLINT(cppcoreguidelines-slicing)
    {
      while (_CUB::detail::warpspeed::atomic_load_acquire(&buffer.incoming_prefix_ready) == 0)
      {
        _CUB::detail::always_delay<batch_wait_delay_ns>();
      }
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  load_next_tile_index(const warpspeed::Squad& squad, warpspeed::SmemPhase<uint4>& phaseNextBlockIdxW) const
  {
    warpspeed::SmemRef refNextBlockIdxW = phaseNextBlockIdxW.acquireRef();
    if constexpr (IsDeferred)
    {
      _CUB::detail::scan::__scan_detail::squadGetNextBlockIdxBatch(
        squad, refNextBlockIdxW, &params.batchState->next_tile_idx);
    }
    else
    {
      NV_IF_ELSE_TARGET(
        NV_PROVIDES_SM_100,
        (__scan_detail::squadGetNextBlockIdx(squad, refNextBlockIdxW);),
        (_CUB::detail::scan::__scan_detail::squadGetNextBlockIdxAtomic(squad, refNextBlockIdxW, params.atomicCounter);));
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void load_current_tile(
    const warpspeed::Squad& squad,
    warpspeed::SmemPhase<in_out_t>& phaseInOutL,
    const ::cuda::device::__aligned_ptr<InputT>& loadInfo,
    int valid_items) const
  {
    warpspeed::SmemRef refInOutL = phaseInOutL.acquireRef();
    _CUB::detail::warpspeed::squadLoadBulk(
      squad, refInOutL, loadInfo, static_cast<::cuda::std::uint32_t>(valid_items * sizeof(InputT)));
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void lookahead(
    const warpspeed::Squad& squad,
    warpspeed::SmemPhase<AccumT>& phaseAggrExclusiveCtaW,
    bool is_first_tile,
    int& idxTilePrev,
    AccumT& AggrExclusiveCtaPrev,
    int idxTile,
    int num_tiles) /*const*/ // FIXME(bgruber): this const causes a large SASS diff
  {
    warpspeed::SmemRef refAggrExclusiveCtaW = phaseAggrExclusiveCtaW.acquireRef();

    if (!is_first_tile)
    {
      if constexpr (StableReductionOrder)
      {
        // The stable-order version updates idxTilePrev/AggrExclusiveCtaPrev itself
        AccumT regAggrExclusiveCta =
          _CUB::detail::warpspeed::warpIncrementalLookaheadStable<lookahead_items_per_thread>(
            specialRegisters, params.ptrTileStates, idxTilePrev, AggrExclusiveCtaPrev, idxTile, scan_op, num_tiles);
        if (squad.isLeaderThread())
        {
          refAggrExclusiveCtaW.data() = regAggrExclusiveCta;
        }
      }
      else
      {
        AccumT regAggrExclusiveCta = _CUB::detail::warpspeed::warpIncrementalLookahead<lookahead_items_per_thread>(
          specialRegisters, params.ptrTileStates, idxTilePrev, AggrExclusiveCtaPrev, idxTile, scan_op, num_tiles);
        if (squad.isLeaderThread())
        {
          refAggrExclusiveCtaW.data() = regAggrExclusiveCta;
        }
        AggrExclusiveCtaPrev = regAggrExclusiveCta;
        idxTilePrev          = idxTile;
      }
    }
  }

  // Deferred counterpart of lookahead(). Tiles are addressed relative to their batch, the first lookahead of a CTA in a
  // batch picks up the prefix of all preceding batches, and the batch tail publishes the prefix for the next batch.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void lookahead_deferred(
    const warpspeed::Squad& squad,
    warpspeed::SmemPhase<AccumT>& phaseAggrExclusiveCtaW,
    bool is_first_tile,
    int& idxTilePrev,
    AccumT& AggrExclusiveCtaPrev,
    ::cuda::std::uint64_t& previous_batch,
    ::cuda::std::uint64_t global_tile_idx,
    warpspeed::tile_state_t<AccumT>* tile_states,
    int num_tiles)
  {
    AccumT regAggrExclusiveCta;
    {
      warpspeed::SmemRef refAggrExclusiveCtaW = phaseAggrExclusiveCtaW.acquireRef();

      if (!is_first_tile)
      {
        const auto batch         = global_tile_idx / policy.tiles_per_batch;
        const int batch_tile_idx = static_cast<int>(global_tile_idx % policy.tiles_per_batch);
        // On this CTA's first lookahead in a new batch, reset local progress and load any incoming prefix.
        // Later tiles in the same batch reuse the cached position and prefix.
        if (previous_batch != batch)
        {
          idxTilePrev    = 0;
          previous_batch = batch;
          if (batch != 0)
          {
            AggrExclusiveCtaPrev = params.batchState->buffers[batch % policy.num_buffers].incoming_prefix;
          }
        }
        // Batch 0 starts from tile aggregates; later batches must preserve their incoming prefix when accumulating.
        const bool has_prefix = batch != 0;

        if constexpr (StableReductionOrder)
        {
          // The stable-order version updates idxTilePrev/AggrExclusiveCtaPrev itself
          if (has_prefix)
          {
            regAggrExclusiveCta =
              _CUB::detail::warpspeed::warpIncrementalLookaheadStable<lookahead_items_per_thread, true>(
                specialRegisters, tile_states, idxTilePrev, AggrExclusiveCtaPrev, batch_tile_idx, scan_op, num_tiles);
          }
          else
          {
            regAggrExclusiveCta = _CUB::detail::warpspeed::warpIncrementalLookaheadStable<lookahead_items_per_thread>(
              specialRegisters, tile_states, idxTilePrev, AggrExclusiveCtaPrev, batch_tile_idx, scan_op, num_tiles);
          }
        }
        else
        {
          if (has_prefix)
          {
            regAggrExclusiveCta = _CUB::detail::warpspeed::warpIncrementalLookahead<lookahead_items_per_thread, true>(
              specialRegisters, tile_states, idxTilePrev, AggrExclusiveCtaPrev, batch_tile_idx, scan_op, num_tiles);
          }
          else
          {
            regAggrExclusiveCta = _CUB::detail::warpspeed::warpIncrementalLookahead<lookahead_items_per_thread>(
              specialRegisters, tile_states, idxTilePrev, AggrExclusiveCtaPrev, batch_tile_idx, scan_op, num_tiles);
          }
          AggrExclusiveCtaPrev = regAggrExclusiveCta;
          idxTilePrev          = batch_tile_idx;
        }

        if (squad.isLeaderThread())
        {
          refAggrExclusiveCtaW.data() = regAggrExclusiveCta;
        }
      }
    }

    // The batch tail publishes the next batch's prefix in input order, independently of reader completion order.
    const auto batch_tile_idx = global_tile_idx % policy.tiles_per_batch;
    const auto total_tiles    = ::cuda::ceil_div(params.numElem, static_cast<::cuda::std::size_t>(tile_size));
    const bool is_batch_tail  = batch_tile_idx + 1 == static_cast<::cuda::std::uint64_t>(num_tiles);
    if (is_batch_tail && global_tile_idx + 1 < total_tiles && squad.isLeaderThread())
    {
      // The batch tail's lookahead only consumes preceding aggregates. Wait for its own reduction as well.
      warpspeed::tile_state_t<AccumT> aggregate;
      while (true)
      {
        aggregate =
          _CUB::detail::warpspeed::loadTileAggregate(tile_states, static_cast<int>(batch_tile_idx), num_tiles);
        if (aggregate.state == warpspeed::scan_state::tile_aggregate)
        {
          break;
        }
        _CUB::detail::always_delay<64>();
      }
      // Wait for the next slot's reuse cleanup before writing its prefix, then publish readiness with release.
      const auto next_batch = (global_tile_idx / policy.tiles_per_batch) + 1;
      auto& next_buffer     = params.batchState->buffers[next_batch % policy.num_buffers];
      while (_CUB::detail::warpspeed::atomic_load_acquire(&next_buffer.batch_idx) != next_batch)
      {
        _CUB::detail::always_delay<64>();
      }
      if constexpr (policy.tiles_per_batch == 1)
      {
        // The first tile has no preceding prefix; its aggregate already includes the initial value.
        next_buffer.incoming_prefix = is_first_tile ? aggregate.value : scan_op(regAggrExclusiveCta, aggregate.value);
      }
      else
      {
        next_buffer.incoming_prefix = scan_op(regAggrExclusiveCta, aggregate.value);
      }
      _CUB::detail::warpspeed::atomic_store_release(&next_buffer.incoming_prefix_ready, ::cuda::std::uint32_t{1});
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void reduce_tile(
    const warpspeed::Squad& squad,
    warpspeed::SmemPhase<in_out_t>& phaseInOutRW,
    warpspeed::SmemPhase<thread_and_warp_aggr_t>& phaseThreadAndWarpAggrW,
    int valid_items,
    bool is_first_tile,
    bool is_last_tile, // TODO(bgruber): should we dispatch on is_last_tile outside this function and compile it twice?
    const ::cuda::device::__aligned_ptr<InputT>& loadInfo,
    [[maybe_unused]] warpspeed::tile_state_t<AccumT>* tile_states,
    int idxTile,
    int num_tiles) const
  {
    const int valid_items_this_thread =
      ::cuda::std::clamp(valid_items - (squad.threadRank() * elemPerThread), 0, +elemPerThread);
    const int valid_threads_this_warp =
      ::cuda::std::clamp(::cuda::ceil_div(valid_items, elemPerThread) - (squad.warpRank() * 32), 0, 32);
    const int valid_warps = ::cuda::ceil_div(valid_items, elemPerThread * 32);
    _CCCL_ASSERT(0 < valid_warps && valid_warps <= squad.warpCount(), "");

    // Load tile from shared memory and reduce across thread and warp
    AccumT regThreadAggr;
    AccumT regWarpAggr;
    {
      // Acquire phaseInOutRW only in this short scope
      warpspeed::SmemRef refInOutRW = phaseInOutRW.acquireRef();
      AccumT regInput[elemPerThread];
      const auto* smem_data_start =
        reinterpret_cast<const InputT*>(&refInOutRW.data().inout[0] + loadInfo.__head_padding_);
      // in the last tile, we load some invalid elements, but don't process them later
      load_thread_items(squad, regInput, smem_data_start);

      // Reduce across thread and warp
      _CCCL_IKET_RANGE_PUSH(ReduceThreadWarp);
      if (is_last_tile)
      {
        // TODO(bgruber): for operators where we know the identity we can probably optimize this better
        regThreadAggr =
          _CUB::detail::scan::__cub_detail::ThreadReducePartial(regInput, scan_op, valid_items_this_thread);
        regWarpAggr =
          _CUB::detail::scan::__scan_detail::warpReducePartial(regThreadAggr, scan_op, valid_threads_this_warp);
      }
      else
      {
        regThreadAggr = _CUB::ThreadReduce(regInput, scan_op);
        regWarpAggr   = _CUB::detail::scan::__scan_detail::warpReduce(regThreadAggr, scan_op);
      }
      _CCCL_IKET_RANGE_POP();
    }

    // Store warp aggregate to shared memory
    warpspeed::SmemRef refThreadAndWarpAggrW = phaseThreadAndWarpAggrW.acquireRef();
    if (squad.isLeaderThreadOfWarp())
    {
      refThreadAndWarpAggrW.data()[squadReduce.threadCount() + squad.warpRank()] = regWarpAggr;
    }
    squad.syncThreads();

    // Reduce across squad
    // We need to accumulate the first element by hand because of the potential initial element and partial tiles
    _CCCL_IKET_RANGE_PUSH(ReduceSquad);
    AccumT regSquadAggr;
    if constexpr (hasInit)
    {
      if (is_first_tile)
      {
        regSquadAggr = scan_op(real_init_value, refThreadAndWarpAggrW.data()[squadReduce.threadCount()]);
      }
      else
      {
        regSquadAggr = refThreadAndWarpAggrW.data()[squadReduce.threadCount()];
      }
    }
    else
    {
      regSquadAggr = refThreadAndWarpAggrW.data()[squadReduce.threadCount()];
    }

    if (is_last_tile)
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 1; i < squadReduce.warpCount(); ++i)
      {
        if (i < valid_warps)
        {
          regSquadAggr = scan_op(regSquadAggr, refThreadAndWarpAggrW.data()[squadReduce.threadCount() + i]);
        }
      }
    }
    else
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 1; i < squadReduce.warpCount(); ++i)
      {
        regSquadAggr = scan_op(regSquadAggr, refThreadAndWarpAggrW.data()[squadReduce.threadCount() + i]);
      }
    }
    _CCCL_IKET_RANGE_POP();

    // Store tile aggregate for lookahead
    _CCCL_IKET_RANGE_PUSH(StoreTileAggregate);
    if (squad.isLeaderThread())
    {
      if constexpr (IsDeferred)
      {
        _CUB::detail::warpspeed::storeTileAggregate(
          tile_states, warpspeed::scan_state::tile_aggregate, regSquadAggr, idxTile, num_tiles);
      }
      else
      {
        // Reading the pointer from params instead of the argument keeps the non-deferred code generation unchanged
        _CUB::detail::warpspeed::storeTileAggregate(
          params.ptrTileStates, warpspeed::scan_state::tile_aggregate, regSquadAggr, idxTile, num_tiles);
      }
    }
    _CCCL_IKET_RANGE_POP();

    // Store thread aggregate
    refThreadAndWarpAggrW.data()[squad.threadRank()] = regThreadAggr;
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void complete_batch_lookahead(
    const warpspeed::Squad& squad,
    ::cuda::std::uint64_t global_tile_idx,
    int batch_tiles,
    ::cuda::std::uint32_t& pending_lookaheads,
    bool flush_completions) const
  {
    static_assert(squadLookahead.warpCount() == 1);
    const auto batch          = global_tile_idx / policy.tiles_per_batch;
    const auto num_tiles      = ::cuda::ceil_div(params.numElem, static_cast<::cuda::std::size_t>(tile_size));
    const auto next_batch_idx = batch + policy.num_buffers;
    // Batch completion cleanup is only needed when another batch will reuse this buffer.
    if (next_batch_idx * policy.tiles_per_batch >= num_tiles)
    {
      return;
    }

    // Combine this squad's completed lookaheads into one global update; flush before leaving the batch or kernel.
    ++pending_lookaheads;
    if (pending_lookaheads < static_cast<::cuda::std::uint32_t>(policy.completed_tiles_per_flush) && !flush_completions)
    {
      return;
    }

    // Cover every pending tile's reads and checkpoint publication before reporting completion.
    squad.syncThreads();

    const auto completed_tiles = pending_lookaheads;
    pending_lookaheads         = 0;
    const auto slot            = batch % policy.num_buffers;
    auto& buffer               = params.batchState->buffers[slot];
    // The update that accounts for all batch tiles elects the final reader group to recycle this slot.
    // Scan and store may still be running, but no longer need these global tile states.
    bool is_last_reader = false;
    if (squad.isLeaderThread())
    {
      is_last_reader = _CUB::detail::warpspeed::atomic_fetch_add_acq_rel(&buffer.lookaheads_completed, completed_tiles)
                       + completed_tiles
                    == static_cast<::cuda::std::uint32_t>(batch_tiles);
    }
    // All lanes in the final reader squad continue to clear the buffer; all other squads return.
    if (!::__any_sync(0xffffffffu, is_last_reader))
    {
      return;
    }

    // Share the leader's acquire with the clearing lanes, then gather their stores before release-publication.
    ::__syncwarp();
    for (auto tile = static_cast<::cuda::std::uint32_t>(squad.threadRank()); tile < policy.tiles_per_batch;
         tile += static_cast<::cuda::std::uint32_t>(squadLookahead.threadCount()))
    {
      _CUB::detail::warpspeed::resetTileState(params.ptrTileStates + ((slot * policy.tiles_per_batch) + tile));
    }
    ::__syncwarp();
    if (squad.isLeaderThread())
    {
      _CUB::detail::warpspeed::atomic_store_relaxed(&buffer.lookaheads_completed, ::cuda::std::uint32_t{0});
      _CUB::detail::warpspeed::atomic_store_relaxed(&buffer.incoming_prefix_ready, ::cuda::std::uint32_t{0});
      _CUB::detail::warpspeed::atomic_store_release(&buffer.batch_idx, next_batch_idx);
    }
  }

  template <bool IsLastTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void scan_tile(
    const warpspeed::Squad& squad,
    warpspeed::SmemPhase<thread_and_warp_aggr_t>& phaseThreadAndWarpAggrR,
    warpspeed::SmemPhase<AccumT>& phaseAggrExclusiveCtaR,
    warpspeed::SmemPhase<in_out_t>& phaseInOutRW,
    bool is_first_tile,
    int valid_items,
    const ::cuda::device::__aligned_ptr<InputT>& loadInfo,
    ::cuda::std::size_t idxTileBase) /*const*/ // FIXME(bgruber): this const causes a large SASS diff
  {
    // need to init these to silence nvcc warning about reading uninitialized data
    [[maybe_unused]] int valid_items_this_thread = 0;
    [[maybe_unused]] int valid_threads_this_warp = 0;
    [[maybe_unused]] int valid_warps             = 0;
    if constexpr (IsLastTile)
    {
      valid_items_this_thread =
        ::cuda::std::clamp(valid_items - (squad.threadRank() * elemPerThread), 0, +elemPerThread);
      valid_threads_this_warp =
        ::cuda::std::clamp(::cuda::ceil_div(valid_items, elemPerThread) - (squad.warpRank() * 32), 0, 32);
      valid_warps = ::cuda::ceil_div(valid_items, elemPerThread * 32);
      _CCCL_ASSERT(0 < valid_warps && valid_warps <= squad.warpCount(), "");
    }

    // Fill the registers with the scan identity, if there is one, before acquiring/waiting on any resources
    AccumT regAggrInclusive[elemPerThread];
    if constexpr (IsLastTile)
    {
      _CUB::detail::scan::__scan_detail::fillWithIdentity<ScanOpT>(regAggrInclusive, valid_items_this_thread);
    }

    // Aggregate of all threads up to but not including this one
    AccumT aggrExclusive;

    // Include warp and thread aggregates of current tile
    {
      // acquire the thread and warp aggregates only for as long as we need them
      warpspeed::SmemRef refThreadAndWarpAggrR = phaseThreadAndWarpAggrR.acquireRef();
      _CCCL_IKET_RANGE_PUSH(IncludeThreadWarpAggr);
      // Add the aggregates of the preceding warps in this CTA to the cumulative aggregate. These have been calculated
      // in reduce squad. We need the reduce and scan squads to be the same size to do this.
      static_assert(squadReduce.warpCount() == squadScan.warpCount());

      // Include warp aggregates
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < squadScan.warpCount(); ++i)
      {
        // We want a predicated unrolled loop here.
        bool include_warp = i < squad.warpRank();
        if constexpr (IsLastTile)
        {
          include_warp &= i < valid_warps;
        }
        if (include_warp)
        {
          if (i == 0)
          {
            // The first iteration initializes aggrExclusive
            aggrExclusive = refThreadAndWarpAggrR.data()[squadReduce.threadCount()];
          }
          else
          {
            // If loaded value belongs to previous warp, include it in aggrExclusive.
            aggrExclusive = scan_op(aggrExclusive, refThreadAndWarpAggrR.data()[squadReduce.threadCount() + i]);
          }
        }
      }
      // aggrExclusive contains the aggregates of previous warps.
      // It has a valid value in
      // - tile*::warp{1,2, ..}      (aggregate of previous warps)
      //
      // It is not yet initialized in
      // - tile*::warp0

      // Add the aggregates of preceding threads in this warp to the cumulative aggregate.
      // We perform an exclusive scan of:
      //
      //   {aggrT0, aggrT1, ..., aggrT30, aggrT31 }
      //
      // As a result:
      // - lane0 has undefined value
      // - lane1 has aggrT0
      // - ...
      // - lane31 has aggrT0 + ... + aggrT30
      //
      // For lane1, ..., 31, we add the result to aggrExclusive.
      //
      // If the warp contains partial data, we pass invalid elements to
      // scan_op, and aggrExclusiveIntraWarp is invalid when the inputs were
      // invalid.
      AccumT regAggrThread = refThreadAndWarpAggrR.data()[squad.threadRank()];
      AccumT aggrExclusiveIntraWarp;
      if constexpr (IsLastTile) // this branch would cost up to 4% BW for I8 and I16 if it were at
                                // runtime
      {
        aggrExclusiveIntraWarp = _CUB::detail::scan::__scan_detail::warpScanExclusivePartial(
          regAggrThread,
          scan_op,
          valid_threads_this_warp,
          specialRegisters.laneIdx < static_cast<uint32_t>(valid_threads_this_warp));
      }
      else
      {
        aggrExclusiveIntraWarp = _CUB::detail::scan::__scan_detail::warpScanExclusive(regAggrThread, scan_op);
      }

      if (squad.warpRank() == 0)
      {
        // Warp0 does not yet have a valid value for aggrExclusive. We set it
        // here. This ensures that lane1,..,31 of tile0::warp0 have a valid
        // value for aggrExclusive.
        aggrExclusive = aggrExclusiveIntraWarp;
      }
      else
      {
        // lane0 has an undefined value for aggrExclusiveIntraWarp, so skip it
        bool includeIntraWarpAggr = specialRegisters.laneIdx != 0;
        if constexpr (IsLastTile)
        {
          includeIntraWarpAggr &= specialRegisters.laneIdx < static_cast<uint32_t>(valid_threads_this_warp);
        }

        if (includeIntraWarpAggr)
        {
          aggrExclusive = scan_op(aggrExclusive, aggrExclusiveIntraWarp);
        }
      }
      _CCCL_IKET_RANGE_POP();
    }
    // aggrExclusive contains the aggregates of previous warps and threads.
    //
    // - tile*::warp0::lane{1, .., 31}  (aggr of previous threads)
    // - tile*::warp{1,2, ..}           (aggr of previous warps + aggr of previous threads)
    //
    // It has an undefined value in
    // - tile*::warp0::lane0

    // Include aggregate of previous tiles
    {
      // important: we have to acquire the resource for the first tile as well to prevent a hang
      warpspeed::SmemRef refAggrExclusiveCtaR = phaseAggrExclusiveCtaR.acquireRef();
      _CCCL_IKET_RANGE_PUSH(IncludeCtaAggr);

      if (!is_first_tile)
      {
        // Add the aggregates of preceding CTAs to the cumulative aggregate.
        AccumT regAggrExclusiveCta = refAggrExclusiveCtaR.data();
        // aggrExclusive is invalid in warp_0/thread_0, so only include it in other threads/warps. Skip it, when this
        // thread has no valid items to process in the last tile.
        if (squad.threadRank() == 0 || (IsLastTile && valid_items_this_thread == 0))
        {
          aggrExclusive = regAggrExclusiveCta;
        }
        else
        {
          aggrExclusive = scan_op(regAggrExclusiveCta, aggrExclusive);
        }
      }
    }

    if constexpr (hasInit)
    {
      if (is_first_tile)
      {
        // The first thread cannot use scan_op because aggrExclusive holds garbage data. Also skip sumExclusive when
        // this thread has no valid items to process in the last tile.
        if (squad.threadRank() == 0 || (IsLastTile && valid_items_this_thread == 0))
        {
          aggrExclusive = static_cast<AccumT>(real_init_value);
        }
        else
        {
          aggrExclusive = scan_op(static_cast<AccumT>(real_init_value), aggrExclusive);
        }
      }
    }
    _CCCL_IKET_RANGE_POP();
    // aggrExclusive contains the following values:
    //
    // - tile0::warp0::lane0            (init_value)
    // - tile0::warp0::lane{1, .., 31}  (init_value + aggr of previous threads)
    // - tile0::warp{1,2, ..}           (init_value + aggr of previous warps + aggr of previous threads)
    // - tile*::warp0::lane0            (aggr of previous CTAs)
    // - tile*::warp0::lane{1, .., 31}  (aggr of previous CTAs + aggr of previous threads)
    // - tile*::warp{1,2, ..}           (aggr of previous CTAs + aggr of previous warps + aggr of previous
    // threads)
    //
    // If no init value is provided, then aggrExclusive has an undefined value in
    // - tile0::warp0::lane0

    // Scan across elements allocated to this thread

    // Acquire refInOut for remainder of scope.
    warpspeed::SmemRef refInOutRW = phaseInOutRW.acquireRef();

    // We are always loading a full tile even for the last tile, so we are loading invalid data
    load_thread_items(
      squad, regAggrInclusive, reinterpret_cast<const InputT*>(&refInOutRW.data().inout[0] + loadInfo.__head_padding_));

    _CCCL_IKET_RANGE_PUSH(ThreadScan);
    // Perform inclusive scan of register array in current thread.
    // warp_0/thread_0 in the first tile when there is no initial value, we MUST NOT use aggrExclusive
    const bool use_prefix = hasInit || !is_first_tile || squad.threadRank() != 0;
    _CUB::detail::scan::__scan_detail::threadScanPartial<isInclusive, IsLastTile>(
      regAggrInclusive, scan_op, aggrExclusive, use_prefix, valid_items_this_thread);

    // Sync before storing to avoid data races on SMEM
    squad.syncThreads();
    _CCCL_IKET_RANGE_POP();

    // Store result to shared memory

    ::cuda::std::byte* smem_output_tile = refInOutRW.data().inout;
    if constexpr (sizeof(OutputT) <= sizeof(InputT))
    {
      const auto storeInfo = ::cuda::device::__make_aligned_ptr(params.ptrOut + idxTileBase, 16);

      _CUB::detail::warpspeed::squadStoreSmem(
        squad, reinterpret_cast<OutputT*>(smem_output_tile + storeInfo.__head_padding_), regAggrInclusive);
    }
    else
    {
      // otherwise, issue multiple bulk copies in chunks of the input tile size
      // TODO(bgruber): I am sure this could be implemented a lot more efficiently
      static constexpr int elem_per_chunk = static_cast<int>(policy.tile_size() * sizeof(InputT) / sizeof(OutputT));
      for (int chunk_offset = 0; chunk_offset < valid_items; chunk_offset += elem_per_chunk)
      {
        const int chunk_size  = (::cuda::std::min) (valid_items - chunk_offset, elem_per_chunk);
        const auto storeInfo  = ::cuda::device::__make_aligned_ptr(params.ptrOut + idxTileBase + chunk_offset, 16);
        const auto storeBytes = static_cast<::cuda::std::uint32_t>(chunk_size * sizeof(OutputT));

        // only stage elements of the current chunk to SMEM
        // storeInfo.__head_padding_ < 16 and smem_output_tile contains extra 16 bytes, so we should fit
        _CCCL_ASSERT(storeInfo.__head_padding_ + (elem_per_chunk * sizeof(OutputT)) <= res.smemInOut.mSizeBytes, "");
        _CUB::detail::warpspeed::squadStoreSmemPartial(
          squad,
          reinterpret_cast<OutputT*>(smem_output_tile + storeInfo.__head_padding_), // different in each
                                                                                    // iteration
          regAggrInclusive,
          chunk_offset,
          chunk_offset + chunk_size);

        // We do *not* release refSmemInOut here, because we will issue a TMA
        // instruction below. Instead, we issue a squad-local syncthreads +
        // fence.proxy.async to sync the shared memory writes with the TMA store.
        squad.syncThreads();

        // Store result to global memory using TMA
        _CUB::detail::warpspeed::squadStoreBulkSync(
          squad, storeInfo, storeBytes, smem_output_tile + storeInfo.__head_padding_);

        squad.syncThreads();
      }
    }

    // Release refInOut. Will be reused by the load squad for another tile in the async proxy as well, so no fence
    // needed.
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void store_tile(
    const warpspeed::Squad& squad,
    warpspeed::SmemPhase<in_out_t>& phaseInOutS,
    int valid_items,
    ::cuda::std::size_t idxTileBase) const
  {
    // Wait until the scan squad has written the output tile to shared memory
    warpspeed::SmemRef refInOutS = phaseInOutS.acquireRef();
    if constexpr (!scanSquadStores)
    {
      const auto storeInfo = ::cuda::device::__make_aligned_ptr(params.ptrOut + idxTileBase, 16);
      // Blocks until the bulk store finished reading from shared memory, then refInOutS is released for the next load
      _CUB::detail::warpspeed::squadStoreBulkSync(
        squad,
        storeInfo,
        static_cast<::cuda::std::uint32_t>(valid_items * sizeof(OutputT)),
        refInOutS.data().inout + storeInfo.__head_padding_);
    }
  }

  // This function is a straight-line implementation of the warp-specialized kernel.
  //
  // It is called from the __global__ kernel body with a squad argument that is the active squad on the current thread.
  //
  // Using this structure, all code that is not executed by the current squad is DCE (dead-code-eliminated) by the
  // compiler and all warp-specialization dispatch is performed once at the start of the kernel and not in any of the
  // hot loops (even if that may seem the case from a first glance at the code).
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void dispatch_squad(warpspeed::Squad squad) // const // TODO(bgruber): enable const
  {
    using tile_index_t = ::cuda::std::conditional_t<IsDeferred, ::cuda::std::uint64_t, int>;
    const tile_index_t numTiles =
      static_cast<tile_index_t>(::cuda::ceil_div(params.numElem, ::cuda::std::size_t(tile_size)));

    // Cache lookahead progress within a batch, readiness acquired for each squad, and unpublished reader completions.
    int idxTilePrev = 0;
    AccumT AggrExclusiveCtaPrev; // only valid in squadLookahead lane_0
    [[maybe_unused]] ::cuda::std::uint64_t previous_batch     = ~::cuda::std::uint64_t{};
    [[maybe_unused]] ::cuda::std::uint64_t ready_batch        = ~::cuda::std::uint64_t{};
    [[maybe_unused]] ::cuda::std::uint32_t pending_lookaheads = 0;

    _CCCL_PDL_GRID_DEPENDENCY_SYNC();

    // Persistent deferred CTAs claim their first tile from the global ticket counter. Ordinary SM100 starts at
    // blockIdx.x; ordinary SM90 uses an atomic counter.
    tile_index_t idxTile = [&] {
      tile_index_t first_tile;
      if constexpr (IsDeferred)
      {
        __shared__ ::cuda::std::uint64_t s_first_tile;
        if (specialRegisters.threadIdxX == 0)
        {
          s_first_tile = _CUB::detail::warpspeed::atomic_fetch_add_relaxed(
            &params.batchState->next_tile_idx, ::cuda::std::uint64_t{1});
        }
        // Each squad runs its own copy of this code, so the threads of the block do not wait at the same instruction.
        // __syncthreads() requires that; __barrier_sync(0) is the same block-wide barrier without that requirement.
        ::__barrier_sync(0);
        first_tile = s_first_tile;
      }
      else
      {
        NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100, (first_tile = specialRegisters.blockIdxX;), ({
                            __shared__ int s_first_tile;
                            if (specialRegisters.threadIdxX == 0)
                            {
                              s_first_tile = static_cast<int>(::atomicAdd(params.atomicCounter, 1u));
                            }
                            // A bounded deferred count also takes this path, and each squad runs its own copy
                            // of this code. __barrier_sync(0) does not require the threads of the block to wait
                            // at the same instruction. The immediate count keeps its code generation.
                            if constexpr (CheckTileBounds)
                            {
                              ::__barrier_sync(0);
                            }
                            else
                            {
                              __syncthreads();
                            }
                            first_tile = s_first_tile;
                          }));
      }
      return first_tile;
    }();

    _CCCL_IKET_RANGE_POP();

#  pragma unroll 1
    // Deferred launches check initial and stolen tile IDs against the actual count. Ordinary SM100 launches retain
    // their CLC-only exit; SM90 needs the bound check to avoid bad code generation and deadlocks.
    while ([&] {
      if constexpr (IsDeferred || CheckTileBounds)
      {
        return idxTile < numTiles;
      }
      else
      {
        NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100, (return true;), (return idxTile < numTiles;));
      }
    }())
    {
      if constexpr (IsDeferred)
      {
        const auto batch = static_cast<::cuda::std::uint64_t>(idxTile) / policy.tiles_per_batch;
        if (batch != ready_batch)
        {
          // Each squad acquires readiness once per batch. Buffer reuse waits for all lookahead readers.
          wait_for_batch(squad, static_cast<::cuda::std::uint64_t>(idxTile));
          ready_batch = batch;
        }
      }

      // Get stages. When these objects go out of scope, the stage of the resource is automatically incremented.
      warpspeed::SmemStage stageNextBlockIdx      = res.smemNextBlockIdx.nextStage();
      warpspeed::SmemStage stageInOut             = res.smemInOut.nextStage();
      warpspeed::SmemStage stageThreadAndWarpAggr = res.smemThreadAndWarpAggr.nextStage();
      warpspeed::SmemStage stageAggrExclusiveCta  = res.smemAggrExclusiveCta.nextStage();

      // Split the stages into phases. Each resource goes through phases where it is writeable by a set of threads and
      // readable by a set of threads. To acquire and release a phase, we need to arrive and wait on certain barriers.
      // The selection of the barriers is handled under the hood.
      auto [phaseNextBlockIdxW, phaseNextBlockIdxR] = _CUB::detail::warpspeed::bindPhases<2>(stageNextBlockIdx);
      auto [phaseInOutL, phaseInOutRW, phaseInOutS] = _CUB::detail::warpspeed::bindPhases<3>(stageInOut);
      auto [phaseThreadAndWarpAggrW,
            phaseThreadAndWarpAggrR]                = _CUB::detail::warpspeed::bindPhases<2>(stageThreadAndWarpAggr);
      auto [phaseAggrExclusiveCtaW,
            phaseAggrExclusiveCtaR]                 = _CUB::detail::warpspeed::bindPhases<2>(stageAggrExclusiveCta);

      // We need to handle the first and the last -partial- tile differently
      const bool is_first_tile   = idxTile == 0;
      const auto global_tile_idx = static_cast<::cuda::std::uint64_t>(idxTile);
      int batch_tile_idx         = static_cast<int>(idxTile);
      int batch_tiles            = static_cast<int>(numTiles);
      auto* tile_states          = params.ptrTileStates;
      if constexpr (IsDeferred)
      {
        // Map the global input tile to its batch-local state and ring slot; the final batch may contain fewer tiles.
        const auto batch_begin = global_tile_idx / policy.tiles_per_batch * policy.tiles_per_batch;
        batch_tile_idx         = static_cast<int>(global_tile_idx - batch_begin);
        const auto slot        = global_tile_idx / policy.tiles_per_batch % policy.num_buffers;
        tile_states += slot * policy.tiles_per_batch;
        batch_tiles = static_cast<int>((::cuda::std::min) (static_cast<::cuda::std::uint64_t>(policy.tiles_per_batch),
                                                           static_cast<::cuda::std::uint64_t>(numTiles) - batch_begin));
      }

      const ::cuda::std::size_t idxTileBase = global_tile_idx * ::cuda::std::size_t(tile_size);
      _CCCL_ASSERT(idxTileBase < params.numElem, "");
      const int valid_items =
        static_cast<int>((::cuda::std::min) (params.numElem - idxTileBase, ::cuda::std::size_t(tile_size)));
      const bool is_last_tile = valid_items < tile_size;
      const auto loadInfo     = ::cuda::device::__make_aligned_ptr(params.ptrIn + idxTileBase, 16);

      // Async loading and async tile index stealing are very lightweight, so one squad is enough to do both
      // slice is intentional, see SquadDesc::operator==()
      if (squad == squadLoadAndNextIdx) // NOLINT(cppcoreguidelines-slicing)
      {
        _CCCL_IKET_RANGE_START(SquadLoadAndNextIdx);

        _CCCL_IKET_RANGE_PUSH(Load);
        load_current_tile(squad, phaseInOutL, loadInfo, valid_items);
        _CCCL_IKET_RANGE_POP();

        _CCCL_IKET_RANGE_PUSH(NextIdx);
        load_next_tile_index(squad, phaseNextBlockIdxW);
        _CCCL_IKET_RANGE_POP();

        _CCCL_IKET_RANGE_END(SquadLoadAndNextIdx);
      }

      _CCCL_IKET_RANGE_PUSH(GetNextIdx);
      // Get next tile index from shared memory (all squads)
      uint4 regNextBlockIdx{};
      {
        warpspeed::SmemRef refNextBlockIdxR = phaseNextBlockIdxR.acquireRef();
        regNextBlockIdx                     = refNextBlockIdxR.data();
        refNextBlockIdxR.setFenceLdsToAsyncProxy();
      }
      const auto next_tile = [&] {
        if constexpr (IsDeferred)
        {
          return static_cast<tile_index_t>(static_cast<::cuda::std::uint64_t>(regNextBlockIdx.x)
                                           | (static_cast<::cuda::std::uint64_t>(regNextBlockIdx.y) << 32));
        }
        else
        {
          return static_cast<tile_index_t>(regNextBlockIdx.x);
        }
      }();
      const bool nextIdxTileValid = [&] {
        if constexpr (IsDeferred)
        {
          return next_tile < numTiles;
        }
        else
        {
          NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                            (return ::cuda::ptx::clusterlaunchcontrol_query_cancel_is_canceled(regNextBlockIdx);),
                            (return static_cast<int>(regNextBlockIdx.x) < numTiles;));
        }
      }();
      _CCCL_IKET_RANGE_POP();

      // slice is intentional, see SquadDesc::operator==()
      if (squad == squadReduce) // NOLINT(cppcoreguidelines-slicing)
      {
        _CCCL_IKET_RANGE_START(SquadReduce);
        reduce_tile(
          squad,
          phaseInOutRW,
          phaseThreadAndWarpAggrW,
          valid_items,
          is_first_tile,
          is_last_tile,
          loadInfo,
          tile_states,
          batch_tile_idx,
          batch_tiles);
        _CCCL_IKET_RANGE_END(SquadReduce);
      }

      // slice is intentional, see SquadDesc::operator==()
      if (squad == squadLookahead) // NOLINT(cppcoreguidelines-slicing)
      {
        _CCCL_IKET_RANGE_START(SquadLookahead);
        if constexpr (IsDeferred)
        {
          lookahead_deferred(
            squad,
            phaseAggrExclusiveCtaW,
            is_first_tile,
            idxTilePrev,
            AggrExclusiveCtaPrev,
            previous_batch,
            global_tile_idx,
            tile_states,
            batch_tiles);
          // Flush before a batch transition or exit, so readiness waits cannot hold unpublished completions.
          const bool flush_completions =
            !nextIdxTileValid
            || static_cast<::cuda::std::uint64_t>(next_tile) / policy.tiles_per_batch
                 != global_tile_idx / policy.tiles_per_batch;
          complete_batch_lookahead(squad, global_tile_idx, batch_tiles, pending_lookaheads, flush_completions);
        }
        else
        {
          lookahead(squad,
                    phaseAggrExclusiveCtaW,
                    is_first_tile,
                    idxTilePrev,
                    AggrExclusiveCtaPrev,
                    batch_tile_idx,
                    batch_tiles);
        }
        _CCCL_IKET_RANGE_END(SquadLookahead);
      }

      // slice is intentional, see SquadDesc::operator==()
      if (squad == squadScan) // NOLINT(cppcoreguidelines-slicing)
      {
        static_assert(tile_size % squadScan.threadCount() == 0);
        _CCCL_IKET_RANGE_START(SquadScan);
        if (is_last_tile)
        {
          scan_tile<true>(
            squad,
            phaseThreadAndWarpAggrR,
            phaseAggrExclusiveCtaR,
            phaseInOutRW,
            is_first_tile,
            valid_items,
            loadInfo,
            idxTileBase);
        }
        else
        {
          scan_tile<false>(
            squad,
            phaseThreadAndWarpAggrR,
            phaseAggrExclusiveCtaR,
            phaseInOutRW,
            is_first_tile,
            valid_items,
            loadInfo,
            idxTileBase);
        }
        _CCCL_IKET_RANGE_END(SquadScan);
      }

      // slice is intentional, see SquadDesc::operator==()
      if (squad == squadStore) // NOLINT(cppcoreguidelines-slicing)
      {
        _CCCL_IKET_RANGE_START(SquadStore);
        store_tile(squad, phaseInOutS, valid_items, idxTileBase);
        _CCCL_IKET_RANGE_END(SquadStore);
      }

      // All squads: Check loop condition and update next tile index
      if (!nextIdxTileValid)
      {
        break;
      }
      if constexpr (IsDeferred)
      {
        idxTile = next_tile;
      }
      else
      {
        NV_IF_ELSE_TARGET(
          NV_PROVIDES_SM_100,
          (idxTile = ::cuda::ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x<int>(regNextBlockIdx);),
          (idxTile = static_cast<int>(regNextBlockIdx.x);));
      }
    }

    // epilogue: after the load squad finished, we can start ramping up the next kernel
    // slice is intentional, see SquadDesc::operator==()
    if (squad == squadLoadAndNextIdx) // NOLINT(cppcoreguidelines-slicing)
    {
      _CCCL_PDL_TRIGGER_NEXT_LAUNCH();
    }
  }
};

#endif // __cccl_ptx_isa >= 860

template <typename PolicySelector,
          bool ForceInclusive,
          typename RealInitValueT,
          bool StableReductionOrder,
          bool CheckTileBounds,
          typename InputT,
          typename OutputT,
          typename AccumT,
          typename ScanOpT,
          typename InitValueT,
          typename InputRebindT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void device_scan_lookahead_body(
  const scanKernelParams<InputT, OutputT, AccumT>& params,
  const ScanOpT& scan_op,
  const InitValueT& init_value,
  const InputRebindT& input_rebind)
{
#if __cccl_ptx_isa >= 860
  _CCCL_IKET_RANGE_PUSH(Prologue);

  // Cache special registers at the start of kernel, since getting them takes a few cycles
  warpspeed::SpecialRegisters specialRegisters = _CUB::detail::warpspeed::getSpecialRegisters();

  static constexpr ScanLookaheadPolicy policy = _CUB::detail::current_policy<PolicySelector>().lookahead;

  // Set up the shared memory resources
  auto res = [&] {
    warpspeed::SyncHandler syncHandler{};
    warpspeed::SmemAllocator smemAllocator{};
    auto r = _CUB::detail::scan::__scan_detail::allocResources<PolicySelector, InputT, OutputT, AccumT>(
      syncHandler, smemAllocator, params.numStages);
    syncHandler.clusterInitSync<_CUB::detail::scan::__scan_detail::num_total_threads(policy)>(specialRegisters);
    return r;
  }();

  // Dispatch each warp to its respective squad
  using closure_t = lookahead_scan_closure<
    PolicySelector,
    InputT,
    OutputT,
    AccumT,
    ScanOpT,
    RealInitValueT,
    ForceInclusive,
    false,
    scanKernelParams<InputT, OutputT, AccumT>,
    StableReductionOrder,
    CheckTileBounds,
    InputRebindT>;
  _CUB::detail::warpspeed::squadDispatch(
    specialRegisters, closure_t::scanSquads, [&](warpspeed::Squad squad) _CCCL_FORCEINLINE_LAMBDA {
      // we load the initial value after the squad dispatch, so only the squads needing it emit an LDG
      closure_t{input_rebind_holder<InputRebindT>{input_rebind},
                specialRegisters,
                params,
                scan_op,
                static_cast<RealInitValueT>(init_value),
                res}
        .dispatch_squad(squad);
    });
#endif // __cccl_ptx_isa >= 860
}

template <typename PolicySelector,
          bool ForceInclusive,
          typename RealInitValueT,
          bool StableReductionOrder,
          typename InputT,
          typename OutputT,
          typename AccumT,
          int NumBuffers,
          typename ScanOpT,
          typename InitValueT,
          typename InputRebindT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void device_scan_batch_lookahead_body(
  const scan_batch_kernel_params<InputT, OutputT, AccumT, NumBuffers>& params,
  const ScanOpT& scan_op,
  const InitValueT& init_value,
  const InputRebindT& input_rebind)
{
#if __cccl_ptx_isa >= 860
  _CCCL_IKET_RANGE_PUSH(Prologue);

  warpspeed::SpecialRegisters specialRegisters = _CUB::detail::warpspeed::getSpecialRegisters();
  static constexpr ScanLookaheadPolicy policy  = _CUB::detail::current_policy<PolicySelector>().lookahead;

  auto res = [&] {
    warpspeed::SyncHandler syncHandler{};
    warpspeed::SmemAllocator smemAllocator{};
    auto resources = _CUB::detail::scan::__scan_detail::allocResources<PolicySelector, InputT, OutputT, AccumT>(
      syncHandler, smemAllocator, params.numStages);
    syncHandler.clusterInitSync<_CUB::detail::scan::__scan_detail::num_total_threads(policy)>(specialRegisters);
    return resources;
  }();

  using closure_t = lookahead_scan_closure<
    PolicySelector,
    InputT,
    OutputT,
    AccumT,
    ScanOpT,
    RealInitValueT,
    ForceInclusive,
    true,
    scan_batch_kernel_params<InputT, OutputT, AccumT, NumBuffers>,
    StableReductionOrder,
    false,
    InputRebindT>;

  _CUB::detail::warpspeed::squadDispatch(
    specialRegisters, closure_t::scanSquads, [&](warpspeed::Squad squad) _CCCL_FORCEINLINE_LAMBDA {
      closure_t{input_rebind_holder<InputRebindT>{input_rebind},
                specialRegisters,
                params,
                scan_op,
                static_cast<RealInitValueT>(init_value),
                res}
        .dispatch_squad(squad);
    });
#endif // __cccl_ptx_isa >= 860
}

// we strive to initialize the padding bits to avoid compute-sanitizer's initcheck to report reading uninitialized
// data when reading the tile state. We use a single atomic load/store up until 16 bytes.
// Zero initialization requires the empty state to have value zero.
template <typename AccumT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void zero_tile_state(warpspeed::tile_state_t<AccumT>* tile_state)
{
  static_assert(::cuda::std::to_underlying(warpspeed::scan_state::empty) == 0);
  if constexpr (sizeof(warpspeed::tile_state_t<AccumT>) == 2)
  {
    *reinterpret_cast<::cuda::std::uint16_t*>(tile_state) = 0;
  }
  else if constexpr (sizeof(warpspeed::tile_state_t<AccumT>) == 4)
  {
    *reinterpret_cast<::cuda::std::uint32_t*>(tile_state) = 0;
  }
  else if constexpr (sizeof(warpspeed::tile_state_t<AccumT>) == 8)
  {
    *reinterpret_cast<::cuda::std::uint64_t*>(tile_state) = 0;
  }
  else if constexpr (sizeof(warpspeed::tile_state_t<AccumT>) == 16)
  {
    *reinterpret_cast<uint4*>(tile_state) = {};
  }
  else
  {
    *tile_state = warpspeed::tile_state_t<AccumT>{};
  }
}

template <typename AccumT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void device_scan_init_lookahead_body(
  warpspeed::tile_state_t<AccumT>* tile_states,
  const int num_temp_states,
  [[maybe_unused]] ::cuda::std::uint32_t* atomic_counter)
{
  const int tile_id = static_cast<int>((blockDim.x * blockIdx.x) + threadIdx.x);

  // The atomic counter is only used (and thus only needs zeroing) on SM90.
  NV_IF_TARGET(NV_PROVIDES_SM_100, (), ({
                 if (tile_id == 0 && atomic_counter != nullptr)
                 {
                   *atomic_counter = 0;
                 }
               }));

  if (tile_id >= num_temp_states)
  {
    return;
  }
  _CUB::detail::scan::zero_tile_state(tile_states + tile_id);
}

template <typename PolicySelector, typename AccumT, int NumBuffers>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void device_scan_init_batch_lookahead_body(
  warpspeed::tile_state_t<AccumT>* tile_states, warpspeed::lookahead_batch_state<AccumT, NumBuffers>* batch_state)
{
  constexpr auto policy = _CUB::detail::current_policy<PolicySelector>().lookahead;
  const auto index      = static_cast<::cuda::std::uint32_t>((blockDim.x * blockIdx.x) + threadIdx.x);
  if (index == 0)
  {
    batch_state->next_tile_idx = 0;
  }
  if (index < policy.num_buffers)
  {
    // Each slot initially belongs to its matching batch; only batch 0 can start lookahead without an incoming prefix.
    auto& buffer                 = batch_state->buffers[index];
    buffer.batch_idx             = index;
    buffer.lookaheads_completed  = 0;
    buffer.incoming_prefix_ready = index == 0 ? 1 : 0;
  }
  if (index < policy.num_buffers * policy.tiles_per_batch)
  {
    _CUB::detail::scan::zero_tile_state(tile_states + index);
  }
}

template <typename InputT, typename OutputT, typename AccumT>
_CCCL_HOST_DEVICE_API constexpr auto smem_for_stages(const ScanLookaheadPolicy& policy, int num_stages) -> int
{
  return _CUB::detail::scan::smem_for_stages(
    policy,
    num_stages,
    static_cast<int>(sizeof(InputT)),
    static_cast<int>(alignof(InputT)),
    static_cast<int>(alignof(OutputT)),
    static_cast<int>(sizeof(AccumT)),
    static_cast<int>(alignof(AccumT)));
}

template <typename PolicySelector, typename AccumT>
_CCCL_KERNEL_ATTRIBUTES __launch_bounds__(128) void DeviceScanLookaheadBatchInitKernel(
  warpspeed::tile_state_t<AccumT>* tile_states, void* batch_storage)
{
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();
  _CCCL_PDL_TRIGGER_NEXT_LAUNCH();

#if _CCCL_CUDACC_AT_LEAST(12, 8)
  static constexpr ScanPolicy active_policy = _CUB::detail::current_policy<PolicySelector>();
  if constexpr (active_policy.algorithm == ScanAlgorithm::lookahead)
  {
    auto* batch_state =
      static_cast<_CUB::detail::warpspeed::lookahead_batch_state<AccumT, active_policy.lookahead.num_buffers>*>(
        batch_storage);
    _CUB::detail::scan::device_scan_init_batch_lookahead_body<PolicySelector>(tile_states, batch_state);
  }
  else
  {
    // This cannot be a static_assert: a multi-architecture build also instantiates this kernel for the architectures
    // whose policy selects lookback, even though the dispatch never launches it there.
    _CCCL_ASSERT(false, "DeviceScanLookaheadBatchInitKernel must only be launched with a lookahead policy");
  }
#endif // _CCCL_CUDACC_AT_LEAST(12, 8)
}

_CCCL_EXEC_CHECK_DISABLE
template <typename PolicySelector>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEVAL int get_device_scan_lookahead_batch_launch_bounds() noexcept
{
  constexpr ScanPolicy policy = _CUB::detail::current_policy<PolicySelector>();
  // The kernel is also instantiated for architectures whose policy selects lookback, where it is never launched.
  return policy.algorithm == ScanAlgorithm::lookahead
         ? _CUB::detail::scan::num_total_threads(policy.lookahead)
         : policy.lookback.threads_per_block;
}

// need a variable template for clang in CUDA mode to avoid:
// error: 'launch_bounds' attribute requires parameter 0 to be an integer constant
template <typename PolicySelector>
inline constexpr int device_scan_lookahead_batch_launch_bounds =
  _CUB::detail::scan::get_device_scan_lookahead_batch_launch_bounds<PolicySelector>();

template <typename PolicySelector,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename ScanOpT,
          typename InitValueT,
          typename OffsetT,
          typename KernelNumItemsT,
          typename AccumT,
          bool ForceInclusive,
          bool StableReductionOrder = false,
          typename RealInitValueT   = typename InitValueT::value_type>
__launch_bounds__(device_scan_lookahead_batch_launch_bounds<PolicySelector>, 1)
  _CCCL_KERNEL_ATTRIBUTES void DeviceScanLookaheadBatchKernel(
    const InputIteratorT d_in,
    const OutputIteratorT d_out,
    warpspeed::tile_state_t<AccumT>* tile_states,
    void* batch_storage,
    const ScanOpT scan_op,
    const InitValueT init_value,
    const KernelNumItemsT kernel_num_items,
    const int num_stages)
{
#if _CCCL_CUDACC_AT_LEAST(12, 8)
  static constexpr ScanPolicy active_policy = _CUB::detail::current_policy<PolicySelector>();
  if constexpr (active_policy.algorithm == ScanAlgorithm::lookahead)
  {
    _CCCL_PDL_GRID_DEPENDENCY_SYNC();
    const OffsetT num_items = _CUB::detail::parameter_from_device<OffsetT>(kernel_num_items);
    // the lookahead implementation copies tiles from and to raw pointers (the dispatch unwraps contiguous iterators)
    constexpr bool contiguous_iterators =
      is_contiguous_or_can_unwrap<InputIteratorT> && THRUST_NS_QUALIFIER::is_contiguous_iterator_v<OutputIteratorT>;
    static_assert(contiguous_iterators,
                  "ScanPolicy: algorithm must not be ScanAlgorithm::lookahead unless the input and output iterators "
                  "are contiguous");
    // we cannot static_assert on nvc++, but custom tunings are unlikely there
#  if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    static_assert(::cuda::std::__always_false_v<InputIteratorT>,
                  "ScanPolicy: algorithm must not be ScanAlgorithm::lookahead when compiling for < sm_90");
#  endif
    NV_IF_TARGET(
      NV_PROVIDES_SM_90, ({
        auto* batch_state =
          static_cast<_CUB::detail::warpspeed::lookahead_batch_state<AccumT, active_policy.lookahead.num_buffers>*>(
            batch_storage);
        auto scan_params =
          scan_batch_kernel_params<copied_input_value_t<InputIteratorT>,
                                   it_value_t<OutputIteratorT>,
                                   AccumT,
                                   active_policy.lookahead.num_buffers>{
            ::cuda::__unwrap_iterator_adaptor(d_in),
            d_out,
            tile_states,
            batch_state,
            static_cast<::cuda::std::size_t>(num_items),
            num_stages};
        _CUB::detail::scan::
          device_scan_batch_lookahead_body<PolicySelector, ForceInclusive, RealInitValueT, StableReductionOrder>(
            scan_params, scan_op, init_value, _CUB::detail::scan::make_input_rebind(d_in));
      }));
  }
  else
  {
    // This cannot be a static_assert: a multi-architecture build also instantiates this kernel for the architectures
    // whose policy selects lookback, even though the dispatch never launches it there.
    _CCCL_ASSERT(false, "DeviceScanLookaheadBatchKernel must only be launched with a lookahead policy");
  }
#endif // _CCCL_CUDACC_AT_LEAST(12, 8)
}
} // namespace detail::scan

CUB_NAMESPACE_END
