// SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/util_device.cuh>

#include <cuda/devices>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

#if __cccl_ptx_isa >= 800
#  include <cub/detail/warpspeed/special_registers.cuh>
#  include <cub/detail/warpspeed/squad/squad.cuh>
#  include <cub/detail/warpspeed/squad/squad_desc.cuh>

#  include <cuda/std/array>

#  include <nv/target>

#  include <c2h/vector.h>

namespace ws = cub::detail::warpspeed;

struct dispatch_result
{
  int calls;
  int squad_idx;
  int warp_count;
  int thread_count;
  int warp_rank;
  int thread_rank;
  bool leader_warp;
  bool warp_leader;
  bool squad_leader;
};

struct record_dispatch
{
  dispatch_result& result;

  __device__ void operator()(ws::Squad squad) const
  {
    ++result.calls;
    result.squad_idx    = squad.mSquadIdx;
    result.warp_count   = squad.warpCount();
    result.thread_count = squad.threadCount();
    result.warp_rank    = squad.warpRank();
    result.thread_rank  = squad.threadRank();
    result.leader_warp  = squad.isLeaderWarp();
    result.warp_leader  = squad.isLeaderThreadOfWarp();
    result.squad_leader = squad.isLeaderThread();
  }
};

// Instantiating either recursive call at the leaf would try to copy the callback, even in an unreachable branch.
struct record_leaf : record_dispatch
{
  __device__ explicit record_leaf(dispatch_result& out)
      : record_dispatch{out}
  {}
  record_leaf(const record_leaf&) = delete;
};

template <int NumSquads>
__device__ void dispatch(cuda::std::array<ws::SquadDesc, NumSquads> squads, int start, dispatch_result* results)
{
  dispatch_result result{};
  const auto sr = ws::getSpecialRegisters();
  if constexpr (NumSquads == 1)
  {
    const ws::SquadDesc leaf[] = {squads[0]};
    ws::squadDispatch(sr, leaf, record_leaf{result}, start);
  }
  else
  {
    ws::squadDispatch(sr, squads, record_dispatch{result}, start);
  }
  results[threadIdx.x] = result;
}

template <int NumSquads>
__global__ void dispatch_kernel(cuda::std::array<ws::SquadDesc, NumSquads> squads, int start, dispatch_result* results)
{
  NV_IF_TARGET(NV_PROVIDES_SM_90, (dispatch<NumSquads>(squads, start, results);))
}
#endif // __cccl_ptx_isa >= 800

using squad_counts = c2h::enum_type_list<int, 1, 2, 3, 4, 5>;

CUB_TEST("WarpSpeed dispatches each warp to its squad exactly once", "[block][warpspeed]", CUB_SMALL, squad_counts)
{
#if __cccl_ptx_isa >= 800
  cuda::compute_capability cc{};
  REQUIRE_CUDART(cub::detail::ptx_compute_cap(cc));
  if (cc < cuda::compute_capability{9, 0})
  {
    SKIP("WarpSpeed squad dispatch requires SM90 or newer.");
  }

  // Align each squad's first warp to its size and leave warps outside both ends of the range.
  constexpr int start         = 4;
  constexpr int warp_counts[] = {2, 1, 1, 4, 2};
  constexpr int num_squads    = c2h::get<0, TestType>::value;
  cuda::std::array<ws::SquadDesc, num_squads> squads{};
  int end = start;
  for (int i = 0; i < num_squads; ++i)
  {
    squads[i] = ws::SquadDesc{num_squads - 1 - i, warp_counts[i]};
    end += warp_counts[i];
  }
  const int threads = (end + 1) * 32;
  c2h::device_vector<dispatch_result> results(threads);
  dispatch_kernel<num_squads><<<1, threads>>>(squads, start, results.data().get());
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());

  const c2h::host_vector<dispatch_result> host_results = results;
  int thread                                           = 0;
  for (; thread < start * 32; ++thread)
  {
    REQUIRE(host_results[thread].calls == 0);
  }
  for (const auto& squad : squads)
  {
    for (int warp = 0; warp < squad.warpCount(); ++warp)
    {
      int leaders = 0;
      for (int lane = 0; lane < 32; ++lane, ++thread)
      {
        CAPTURE(thread, warp, lane);
        const auto& result = host_results[thread];
        REQUIRE(result.calls == 1);
        REQUIRE(result.squad_idx == squad.mSquadIdx);
        REQUIRE(result.warp_count == squad.warpCount());
        REQUIRE(result.thread_count == squad.warpCount() * 32);
        REQUIRE(result.warp_rank == warp);
        REQUIRE(result.thread_rank == (warp * 32) + lane);
        REQUIRE(result.leader_warp == (warp == 0));
        REQUIRE(result.squad_leader == (warp == 0 && result.warp_leader));
        leaders += result.warp_leader;
      }
      REQUIRE(leaders == 1);
    }
  }
  for (; thread < threads; ++thread)
  {
    REQUIRE(host_results[thread].calls == 0);
  }
#else
  SKIP("WarpSpeed squad dispatch requires PTX ISA 8.0.");
#endif
}
