//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// Integer labels require warp match instructions.
// UNSUPPORTED: pre-sm-70
// These groups operate on individual CUDA threads.
// UNSUPPORTED: force-tile

#define _CCCL_ENABLE_GROUPS 1

#include <cuda/__coop/group>
#include <cuda/hierarchy>
#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/span>
#include <cuda/std/utility>
#include <cuda/warp>

#include <nv/target>

#include "group_testing.h"
#include "test_macros.h"

inline constexpr unsigned block_size = 256;
inline constexpr unsigned warp_size  = 32;

template <class Group>
TEST_DEVICE_FUNC void check_threads(const Group& group, unsigned expected_count, unsigned expected_rank)
{
  static_assert(coop::group<Group>);
  assert(cuda::gpu_thread.count(group) == expected_count);
  assert(cuda::gpu_thread.rank(group) == expected_rank);
  assert(cuda::gpu_thread.is_root_rank(group) == (expected_rank == 0));
}

struct is_odd_rank
{
  template <class Mapping>
  TEST_DEVICE_FUNC bool operator()(const Mapping& mapping) const
  {
    return mapping.unit_rank() % 2 != 0;
  }
};

struct rank_mod_four
{
  template <class Mapping>
  TEST_DEVICE_FUNC unsigned operator()(const Mapping& mapping) const
  {
    return mapping.unit_rank() % 4;
  }
};

template <class Warp>
TEST_DEVICE_FUNC void test_nested_partitions(const Warp& warp)
{
  const auto lane = threadIdx.x % warp_size;
  const coop::generic_group lanes{cuda::gpu_thread, warp, coop::identity_mapping{}, coop::level_synchronizer{}};
  static_assert(lanes.static_rank(coop::parent_group) == 0);
  check_threads(lanes, warp_size, lane);
  lanes.sync(coop::aligned);

  // Split even and odd lanes, then assign four labels within each half.
  const coop::generic_group parity{
    cuda::gpu_thread, lanes, coop::binary_partition{is_odd_rank{}}, coop::lane_synchronizer{}};
  const auto rank_in_parity = lane / 2;
  static_assert(!parity.is_always_contiguous());
  assert(parity.rank(lanes) == lane % 2);
  check_threads(parity, 16, rank_in_parity);
  parity.sync();

  const coop::generic_group labeled{
    cuda::gpu_thread, parity, coop::labeled_partition{rank_mod_four{}}, coop::lane_synchronizer{}};
  assert(labeled.count(parity) == 4);
  assert(labeled.rank(parity) == rank_in_parity % 4);
  check_threads(labeled, 4, rank_in_parity / 4);
  labeled.sync();
}

template <class Warp>
TEST_DEVICE_FUNC void test_non_exhaustive_mapping(const Warp& warp)
{
  // Keep the first three lanes of each eight-lane group.
  const auto lane          = threadIdx.x % warp_size;
  const auto rank_in_group = lane % 8;
  const auto selected      = coop::make_group<coop::generic_group>(
    coop::non_exhaustive,
    cuda::gpu_thread,
    warp,
    coop::group_by{8} | coop::take{cuda::std::cw<3>},
    coop::lane_synchronizer{});
  assert(selected.has_value() == (rank_in_group < 3));
  if (selected)
  {
    assert(selected->count(warp) == 4);
    assert(selected->rank(warp) == lane / 8);
    check_threads(*selected, 3, rank_in_group);
    selected->sync();
  }
}

template <class Warp>
TEST_DEVICE_FUNC void test_coalesced_group(const Warp& warp)
{
  using cuda::device::lane_mask;
  constexpr lane_mask odd_lanes{0xAAAAAAAAu};
  if (threadIdx.x % 2 != 0)
  {
    return;
  }

  // Independent thread scheduling can split the even lanes into smaller active sets.
  const coop::coalesced_group active{warp.hierarchy()};
  const auto members = active.__mapping_result().lane_mask();
  assert((members & odd_lanes) == lane_mask::none());
  assert((members & lane_mask::this_lane()) != lane_mask::none());

  const auto preceding_members = members & lane_mask::all_less();
  check_threads(active, cuda::std::popcount(members.value()), cuda::std::popcount(preceding_members.value()));
  active.sync();
}

struct get_static_group_rank
{
  template <class View>
  TEST_DEVICE_FUNC auto operator()(View view) const
  {
    static_assert(view.static_rank(coop::parent_group) < 3);
    view.sync();
    return view.static_rank(coop::parent_group);
  }
};

struct get_static_warp_count
{
  template <class View>
  TEST_DEVICE_FUNC auto operator()(View view) const
  {
    static_assert(view.static_rank(coop::parent_group) == cuda::std::dynamic_extent);
    return cuda::warp.static_count(view);
  }
};

template <class Block>
TEST_DEVICE_FUNC void test_interwarp_groups(const Block& block)
{
  // Group warps 0-1, 2-3 and 4-7. Each group needs its own barrier, even when sizes match.
  const coop::generic_group warps{
    cuda::warp,
    block,
    coop::group_as{cuda::std::index_sequence<2, 2, 4>{}},
    coop::interwarp_synchronizer{cuda::std::index_sequence<1, 2, 3>{}}};
  const auto warp_id    = threadIdx.x / warp_size;
  const auto group_rank = warp_id < 4 ? warp_id / 2 : 2;
  const auto warp_count = warp_id < 4 ? 2u : 4u;
  static_assert(warps.static_count(coop::parent_group) == 3);
  assert(warps.template rank_as<unsigned>(block) == group_rank);
  assert(cuda::warp.count(warps) == warp_count);
  assert(cuda::warp.rank(warps) == warp_id % warp_count);

  const auto dispatched_rank  = warps.dispatch(coop::by_group_rank, get_static_group_rank{});
  const auto dispatched_count = warps.dispatch(coop::by_unit_count, get_static_warp_count{});
  assert(dispatched_rank == group_rank);
  assert(dispatched_count == warp_count);

  const coop::group_view threads{cuda::gpu_thread, warps};
  const auto thread_count = warp_count * warp_size;
  const auto thread_rank  = threadIdx.x % thread_count;
  check_threads(threads, thread_count, thread_rank);
  test_group_synchronization<true>(threads);

  // Virtual tiles share their parent group's barrier.
  constexpr unsigned tile_size = 16;
  const auto tiles =
    coop::make_group<coop::virtual_group>(cuda::gpu_thread, threads, coop::group_by{cuda::std::cw<tile_size>});
  static_assert(cuda::gpu_thread.static_count(tiles) == tile_size);
  assert(tiles.count(coop::parent_group) == thread_count / tile_size);
  assert(tiles.rank(coop::parent_group) == thread_rank / tile_size);
  check_threads(tiles, tile_size, thread_rank % tile_size);
  tiles.sync();
}

template <class Block>
TEST_DEVICE_FUNC void test_block_barriers(const Block& block)
{
  // Supply the two group sizes at runtime.
  const unsigned sizes[]{blockDim.x / 2, blockDim.x / 2};
  auto& barriers = get_barriers<2>(cuda::block);
  const coop::generic_group half_block{
    cuda::gpu_thread, block, coop::group_as{sizes}, coop::barrier_synchronizer{barriers}};

  constexpr unsigned half_size = block_size / 2;
  const auto half_index        = threadIdx.x / half_size;
  assert(half_block.rank(block) == half_index);
  check_threads(half_block, half_size, threadIdx.x % half_size);

  // Each root publishes its block-wide thread index to all warps in its half.
  __shared__ unsigned root_indices[2];
  if (cuda::gpu_thread.is_root_rank(half_block))
  {
    root_indices[half_block.rank(block)] = threadIdx.x;
  }
  half_block.wait(half_block.arrive());
  assert(root_indices[half_index] == half_index * half_size);

  // Finish all waits before the group roots destroy their barriers.
  block.sync();
}

TEST_DEVICE_FUNC void test()
{
  assert(blockDim.x == block_size);
  const cuda::hierarchy hierarchy{cuda::grid_dims(gridDim.x), cuda::block_dims<block_size>()};
  const coop::this_thread thread{hierarchy};
  const coop::this_warp warp{hierarchy};
  const auto block = coop::make_this_group(cuda::block, hierarchy);
  const coop::this_cluster cluster{hierarchy};
  const coop::this_grid grid{hierarchy};

  static_assert(cuda::warp.static_count(block) == 8);
  assert(thread.rank(cuda::warp) == threadIdx.x % warp_size);
  assert(warp.rank(cuda::block) == threadIdx.x / warp_size);
  assert(block.count(cuda::grid) == 1);

  check_threads(thread, 1, 0);
  check_threads(warp, warp_size, threadIdx.x % warp_size);
  check_threads(block, block_size, threadIdx.x);
  check_threads(cluster, block_size, threadIdx.x);
  check_threads(grid, block_size, threadIdx.x);

  // Grid synchronization requires a cooperative launch, which lit does not use.
  test_group_synchronization<false>(block);
  test_group_synchronization<true>(cluster);

  const auto elected_thread = coop::elect_one(cuda::gpu_thread, block);
  const auto elected_warp   = coop::elect_one(cuda::warp, block);
  assert(__syncthreads_count(elected_thread) == 1);
  assert(__syncthreads_count(elected_warp) == warp_size);

  test_nested_partitions(warp);
  test_non_exhaustive_mapping(warp);
  test_coalesced_group(warp);
  test_interwarp_groups(block);
  test_block_barriers(block);
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (cuda_thread_count = 256;), (test();))
  return 0;
}
