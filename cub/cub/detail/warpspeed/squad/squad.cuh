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

#include <cub/detail/warpspeed/special_registers.cuh>
#include <cub/detail/warpspeed/squad/squad_desc.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__ptx/instructions/elect_sync.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/array>

CUB_NAMESPACE_BEGIN

namespace detail::warpspeed
{
// Squad - device squad instance
//
// A squad is a collection of warps that work together in a warp-specialized
// kernel. A warp-specialized kernel has multiple squads that perform part of
// the computation.
//
// The Squad class is a device runtime instance of a squad. It provides
// functionality to determine the rank of the current thread or warp in the
// squad, and to sync all threads in the squad.
struct Squad : SquadDesc
{
  SpecialRegisters mSpecialRegisters;
  bool mIsWarpLeader = false;
  bool mIsLeaderWarp = false;

  _CCCL_DEVICE_API Squad(SquadDesc squadStatic, SpecialRegisters specialRegisters)
      : SquadDesc(squadStatic)
      , mSpecialRegisters(specialRegisters)
      , mIsWarpLeader(::cuda::ptx::elect_sync(~0u))
      , mIsLeaderWarp(warpRank() == 0)
  {}

  [[nodiscard]] _CCCL_DEVICE_API int warpRank() const
  {
    return static_cast<int>(mSpecialRegisters.warpIdx % this->warpCount());
  }

  [[nodiscard]] _CCCL_DEVICE_API int threadRank() const
  {
    return static_cast<int>(mSpecialRegisters.threadIdxX % this->threadCount());
  }

  [[nodiscard]] _CCCL_DEVICE_API bool isLeaderThread() const
  {
    return mIsWarpLeader && mIsLeaderWarp;
  }

  [[nodiscard]] _CCCL_DEVICE_API bool isLeaderWarp() const
  {
    return mIsLeaderWarp;
  }

  [[nodiscard]] _CCCL_DEVICE_API bool isLeaderThreadOfWarp() const
  {
    return mIsWarpLeader;
  }

  _CCCL_DEVICE_API void syncThreads() const
  {
    // barrier 0 is reserved for __syncthreads(). We use barrier ids 1, ...
    const int barrierIdx = this->mSquadIdx + 1;

    ::__barrier_sync_count(barrierIdx, this->threadCount());
  }
};
// squadDispatch
//
// squadDispatch is used at the start of the kernel. It takes an array of squad
// descriptors and determines which squad the current thread belongs to. The
// lambda `f: (Squad) -> void` is called with the squad currently active on this
// thread.
//
// Typically, the user will call the kernel body with the active squad.
//
// Implementation notes:
//
// Dispatch to squad based on warp index using a binary search. This balances
// the number of BRA instructions per squad and avoids NVVM inserting BRX
// instructions. BRX instructions require a jump table that is loaded from GCC,
// which incurs latency.
//
// The benefit of this function for fastScan is that adding a new squad doesn't
// require code changes in the dispatch. For low-latency inference, I hope that
// the avoidance of linear search and BRX instructions translates into latency
// reductions.
//
template <int NumSquads, typename F>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
squadDispatch(SpecialRegisters sr, const SquadDesc (&squads)[NumSquads], F f, int warpIdxStart = 0)
{
  static_assert(NumSquads > 0);
  // Discard the recursive calls at the leaf even when device optimizations are disabled (-G).
  if constexpr (NumSquads == 1)
  {
    // Leaf
    SquadDesc squad = squads[0];

    if (static_cast<unsigned>(warpIdxStart) <= sr.warpIdx
        && sr.warpIdx < static_cast<unsigned>(warpIdxStart + squad.warpCount()))
    {
      f(Squad(squad, sr));
    }
  }
  else
  {
    constexpr int mid = NumSquads / 2;
    // Left
    int warpIdxStartMid = warpIdxStart;
    for (int gi = 0; gi < mid; ++gi)
    {
      warpIdxStartMid += squads[gi].warpCount();
    }
    if (sr.warpIdx < static_cast<unsigned>(warpIdxStartMid))
    {
      SquadDesc squadsLeft[mid];
      for (int gi = 0; gi < mid; ++gi)
      {
        squadsLeft[gi] = squads[gi];
      }
      _CUB::detail::warpspeed::squadDispatch(sr, squadsLeft, f, warpIdxStart);
    }
    else
    {
      SquadDesc squadsRight[NumSquads - mid]{};
      for (int gi = 0; gi < NumSquads - mid; ++gi)
      {
        squadsRight[gi] = squads[mid + gi];
      }
      _CUB::detail::warpspeed::squadDispatch(sr, squadsRight, f, warpIdxStartMid);
    }
  }
}

template <::cuda::std::size_t NumSquads, typename F>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
squadDispatch(SpecialRegisters sr, ::cuda::std::array<SquadDesc, NumSquads> squads, F f, int warpIdxStart = 0)
{
  _CUB::detail::warpspeed::squadDispatch<NumSquads>(sr, squads.__elems_, f, warpIdxStart);
}
} // namespace detail::warpspeed

CUB_NAMESPACE_END
