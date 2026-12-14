//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#define _CCCL_ENABLE_GROUPS 1

#include <cuda/__coop/group>
#include <cuda/atomic>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/std/cstddef>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include "group_testing.h"

template <class QUnit, class Group>
_CCCL_CONCEPT can_elect_one =
  _CCCL_REQUIRES_EXPR((QUnit, Group), const QUnit& qunit, const Group& group)(coop::elect_one(qunit, group));

// Test one group of each type so that unrelated groups never share the same storage.
template <class Group>
__device__ cuda::std::size_t elected_rank;

template <class QUnit, class Group>
__device__ void test_elect_one(const QUnit& qunit, const Group& group)
{
  static_assert(can_elect_one<QUnit, Group>);
  static_assert(cuda::std::is_same_v<decltype(coop::elect_one(qunit, group)), bool>);

  const cuda::atomic_ref<cuda::std::size_t, cuda::thread_scope_device> winner{elected_rank<Group>};
  if (cuda::gpu_thread.is_root_rank(group))
  {
    winner = qunit.count(group);
  }
  group.sync(coop::aligned);

  const auto rank    = qunit.rank(group);
  const bool elected = coop::elect_one(qunit, group);
  if (elected)
  {
    winner = rank;
  }
  group.sync(coop::aligned);

  // Check that one unit won and that every thread agrees, without assuming which unit won.
  const auto elected_unit = winner.load();
  REQUIRE_DEVICE(elected_unit < qunit.count(group));
  REQUIRE_DEVICE(elected == (rank == elected_unit));
  group.sync(coop::aligned);
}

template <class Group, class... QUnits>
__device__ void test_group(const Group& group, const QUnits&... qunits)
{
  (test_elect_one(qunits, group), ...);
}

struct TestKernel
{
  template <class Config>
  __device__ void operator()(const Config& config) const
  {
    if (cuda::gpu_thread.rank(cuda::grid, config) == 0)
    {
      test_group(coop::this_thread{config}, cuda::gpu_thread);
    }
    if (cuda::warp.rank(cuda::grid, config) == 0)
    {
      const coop::this_warp warp{config};
      test_group(warp, cuda::gpu_thread, cuda::warp);

      const coop::generic_group lanes{
        cuda::gpu_thread,
        warp,
        coop::group_by{cuda::std::cw<4>},
        coop::lane_synchronizer{},
      };
      static_assert(!can_elect_one<cuda::warp_level, decltype(lanes)>);
      if (lanes.rank(warp) == 1)
      {
        test_group(lanes, cuda::gpu_thread);
      }
      if (cuda::gpu_thread.rank(cuda::warp) % 2 != 0)
      {
        const coop::coalesced_group active{config};
        const bool elected = coop::elect_one(cuda::gpu_thread, active);
        const auto mask    = active.__mapping_result().lane_mask().value();
        REQUIRE_DEVICE(cuda::std::popcount(__ballot_sync(mask, elected)) == 1);
      }
    }
    if (cuda::block.rank(cuda::grid, config) == 0)
    {
      const coop::this_block block{config};
      static_assert(!can_elect_one<cuda::cluster_level, decltype(block)>);
      static_assert(!can_elect_one<int, decltype(block)>);
      static_assert(!can_elect_one<cuda::thread_level, int>);
      test_group(block, cuda::gpu_thread, cuda::warp, cuda::block);
      test_group(coop::group_view{cuda::gpu_thread, block}, cuda::gpu_thread);

      auto& barriers = get_barriers<2>(cuda::block);
      const coop::generic_group warps{
        cuda::warp,
        block,
        coop::group_by{cuda::std::cw<2>},
        coop::barrier_synchronizer{barriers},
      };
      static_assert(!can_elect_one<cuda::block_level, decltype(warps)>);
      if (warps.rank(block) == 1)
      {
        test_group(warps, cuda::gpu_thread, cuda::warp);
      }
    }
    if (cuda::cluster.rank(cuda::grid, config) == 0)
    {
      test_group(coop::this_cluster{config}, cuda::gpu_thread, cuda::warp, cuda::block, cuda::cluster);
    }
    const coop::this_grid grid{config};
    test_group(grid, cuda::gpu_thread, cuda::warp, cuda::block, cuda::cluster, cuda::grid);
    test_group(
      coop::virtual_group{cuda::block, grid, coop::identity_mapping{}}, cuda::gpu_thread, cuda::warp, cuda::block);
  }
};

struct SingleWarpBlockKernel
{
  template <class Config>
  __device__ void operator()(const Config& config) const
  {
    REQUIRE_DEVICE(coop::elect_one(cuda::warp, coop::this_block{config}));
    test_group(coop::this_grid{config}, cuda::gpu_thread, cuda::warp);
  }
};

C2H_TEST("Elect one", "[group]")
{
  const auto device = cuda::devices[0];
  const cuda::stream stream{device};

  const auto config = cuda::make_config(cuda::grid_dims<2>(), cuda::block_dims<16, 8>(), cuda::cooperative_launch{});
  cuda::launch(stream, config, TestKernel{});

  if (cuda::device_attributes::compute_capability(device) >= cuda::compute_capability{90})
  {
    const auto config_cluster = cuda::make_config(
      cuda::grid_dims<2>(), cuda::cluster_dims<3>(), cuda::block_dims<128>(), cuda::cooperative_launch{});
    cuda::launch(stream, config_cluster, TestKernel{});
  }

  const auto single_warp = cuda::make_config(cuda::grid_dims<2>(), cuda::block_dims<32>(), cuda::cooperative_launch{});
  cuda::launch(stream, single_warp, SingleWarpBlockKernel{});
  stream.sync();
}
