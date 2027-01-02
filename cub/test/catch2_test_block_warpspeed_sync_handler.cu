// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/detail/warpspeed/squad/squad.cuh>
#include <cub/util_device.cuh>

#include <cuda/__coop/group>
#include <cuda/devices>
#include <cuda/hierarchy>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/vector.h>

__global__ void check_squads(int* matches)
{
  // Neither three-warp squad starts at a multiple of its own size.
  const auto group = cub::detail::warpspeed::make_squad<1, 3, 1, 3, 1>();
  const int tid    = static_cast<int>(threadIdx.x);
  __shared__ int ranks[9 * 32];
  group.dispatch(cuda::__coop::by_group_rank, [&](auto squad) {
    constexpr int role      = squad.static_rank(cuda::__coop::parent_group);
    constexpr int offsets[] = {0, 1, 4, 5, 8, 9};
    constexpr int first     = offsets[role] * 32;
    constexpr int size      = (offsets[role + 1] - offsets[role]) * 32;
    static_assert(cuda::gpu_thread.static_count(squad) == size);

    const int rank     = cuda::gpu_thread.rank_as<int>(squad);
    const bool elected = cuda::__coop::elect_one(cuda::gpu_thread, squad);
    const int leaders  = __popc(__ballot_sync(0xffffffffu, elected));
    ranks[tid]         = rank;
    squad.sync();

    const int next = (tid - first + 1) % size;
    matches[tid] = rank == tid - first && cuda::warp.rank_as<int>(squad) == rank / 32 && leaders == (rank < 32 ? 1 : 0)
                && ranks[first + next] == next;
  });
}

CUB_TEST("WarpSpeed dispatches and synchronizes uneven squads in block order", "[block][warpspeed]", CUB_SMALL)
{
  constexpr int threads = 9 * 32;
  c2h::device_vector<int> matches(threads);
  check_squads<<<1, threads>>>(matches.data().get());
  REQUIRE(cudaPeekAtLastError() == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(c2h::host_vector<int>(matches) == c2h::host_vector<int>(threads, 1));
}

#if __cccl_ptx_isa >= 800
#  include <cub/detail/warpspeed/sync_handler.cuh>

#  include <cuda/launch>
#  include <cuda/ptxs/mbarrier_arrive.h> // IWYU pragma: keep
#  include <cuda/ptxs/mbarrier_pending_count.h> // IWYU pragma: keep
#  include <cuda/std/cstdint>
#  include <cuda/std/iterator>
#  include <cuda/stream>

#  include <nv/target>

constexpr int block_threads = 64;

template <int BlockThreads>
__device__ void check_phase_barriers(int* matches)
{
  using Barrier          = cuda::std::uint64_t;
  constexpr int a_stages = 35;
  constexpr int b_stages = 7;

  struct Barriers
  {
    Barrier first_a[a_stages];
    Barrier guard;
    Barrier second_a[a_stages];
    Barrier b[b_stages];
  };

  __shared__ Barriers storage;

  const int lane = static_cast<int>(threadIdx.x);
  if (lane == 0)
  {
    storage.guard = 0;
  }
  __syncthreads();

  cub::detail::warpspeed::SyncHandler handler;
  const int a     = handler.registerResource(a_stages);
  const int b     = handler.registerResource(b_stages);
  const int empty = handler.registerResource(0);
  // Interleave resources in a different order from storage. The second phase of A crosses a block-stride boundary.
  handler.registerPhase(a, 3, storage.first_a);
  handler.registerPhase(b, 5, storage.b);
  handler.registerPhase(empty, 7, &storage.guard);
  handler.registerPhase(a, 9, storage.second_a);
  const auto block = cuda::__coop::this_block{cuda::hierarchy{cuda::block_dims<BlockThreads>()}};
  handler.initBarriers(block);

  // Read the first phase from the opposite warp. One non-completing arrival exposes the original count.
  const int reader     = lane ^ (BlockThreads / 2);
  const auto has_count = [&](auto& barriers, unsigned expected) {
    if (reader < cuda::std::ssize(barriers))
    {
      const auto state = cuda::ptx::mbarrier_arrive_no_complete(&barriers[reader], 1);
      return cuda::ptx::mbarrier_pending_count(state) == expected;
    }
    return true;
  };
  matches[lane] = has_count(storage.first_a, 3) && has_count(storage.b, 5) && has_count(storage.second_a, 9)
               && storage.guard == 0;
}

__global__ void check_phase_barriers_kernel(int* matches)
{
  NV_IF_TARGET(NV_PROVIDES_SM_90, (check_phase_barriers<block_threads>(matches + (blockIdx.x * block_threads));))
}
#endif // __cccl_ptx_isa >= 800

CUB_TEST("WarpSpeed initializes each registered phase barrier with its own arrival count",
         "[block][warpspeed]",
         CUB_SMALL)
{
#if __cccl_ptx_isa >= 800
  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  if (cc < cuda::compute_capability{9, 0})
  {
    SKIP("WarpSpeed initializes shared-memory barriers on SM90 and newer.");
  }
  SECTION("Single block")
  {
    c2h::device_vector<int> matches(block_threads);
    check_phase_barriers_kernel<<<1, block_threads>>>(matches.data().get());
    REQUIRE(cudaPeekAtLastError() == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(c2h::host_vector<int>(matches) == c2h::host_vector<int>(block_threads, 1));
  }

  SECTION("Two blocks in a cluster")
  {
    int device    = 0;
    int supported = 0;
    REQUIRE(cudaGetDevice(&device) == cudaSuccess);
    REQUIRE(cudaDeviceGetAttribute(&supported, cudaDevAttrClusterLaunch, device) == cudaSuccess);
    if (!supported)
    {
      SKIP("Cluster launch is unavailable on this device.");
    }

    // A single-block launch can lower the cluster rendezvous to a block barrier.
    constexpr int blocks = 2;
    const auto config =
      cuda::make_config(cuda::grid_dims<1>(), cuda::cluster_dims<blocks>(), cuda::block_dims<block_threads>());
    c2h::device_vector<int> matches(blocks * block_threads);
    cuda::launch(cuda::stream_ref{cudaStream_t{}}, config, check_phase_barriers_kernel, matches.data().get());
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(c2h::host_vector<int>(matches) == c2h::host_vector<int>(blocks * block_threads, 1));
  }
#else
  SKIP("WarpSpeed barrier initialization requires PTX ISA 8.0.");
#endif
}
