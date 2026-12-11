//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#define _CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX 1

#include <cuda/__coop/group>
#include <cuda/atomic>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/atomic>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include "group_testing.h"

__device__ unsigned global_var = 0;

template <class Level, class Hierarchy, class Group>
__device__ void test_common_properties(const Hierarchy&, Group& group)
{
  // Assert that Group satisfies the group concept.
  static_assert(coop::group<Group>);
  using Bound = typename Group::boundary_level;
  static_assert(Group::static_rank(Bound{}) == 0);
  static_assert(
    Group::static_rank(cuda::grid) == (Group::static_count(cuda::grid) == 1 ? 0 : cuda::std::dynamic_extent));

  // Test types
  static_assert(cuda::std::is_same_v<Level, typename Group::unit_level>);
  static_assert(cuda::std::is_same_v<Level, typename Group::boundary_level>);

  check_arrive_wait<cuda::std::is_same_v<Level, cuda::cluster_level> || cuda::std::is_same_v<Level, cuda::grid_level>>(
    group);
  using ArrivalToken = typename Group::arrival_token;

  // Test that the group can be queried for it's hierarchy.
  {
    decltype(auto) hierarchy = cuda::std::as_const(group).hierarchy();
    static_assert(cuda::std::is_same_v<decltype(hierarchy), const Hierarchy&>);
  }

  // Test that the group exposes properties.
  static_assert(Group::is_always_contiguous());

  // Test that the group can be synchronized using .sync() method.
  {
    static_assert(cuda::std::is_same_v<void, decltype(group.sync())>); // NOLINT(cccl-simplify-type-traits)

    // .sync() method must support calls from different branches. Add some dummy work to make sure the branches are not
    // collided.
    const cuda::atomic_ref<unsigned, cuda::thread_scope_device> atomic{global_var};
    if ((threadIdx.x + threadIdx.y + threadIdx.z) % 2 == 0)
    {
      atomic++;
      group.sync();
      atomic--;
    }
    else
    {
      atomic--;
      group.sync();
      atomic++;
    }
  }

  // Test that the group can be synchronized using .arrive() + .wait() methods.
  if constexpr (Group::provides_arrive_wait())
  {
    static_assert(cuda::std::is_same_v<ArrivalToken, decltype(group.arrive())>);
    // NOLINTNEXTLINE(cccl-simplify-type-traits)
    static_assert(cuda::std::is_same_v<void, decltype(group.wait(cuda::std::declval<ArrivalToken&&>()))>);

    // Unaligned variants method must support calls from different branches. Add some dummy work to make sure the
    // branches are not collided.
    const cuda::atomic_ref<unsigned, cuda::thread_scope_device> atomic{global_var};
    if ((threadIdx.x + threadIdx.y + threadIdx.z) % 2 == 0)
    {
      atomic++;
      auto arrival_token = group.arrive();
      atomic--;
      group.wait(cuda::std::move(arrival_token));
    }
    else
    {
      atomic--;
      auto arrival_token = group.arrive();
      atomic++;
      group.wait(cuda::std::move(arrival_token));
    }
  }

  // The aligned overload must be called uniformly by the group.
  {
    static_assert(cuda::std::is_void_v<decltype(group.sync(coop::aligned))>);

    group.sync(coop::aligned);
  }

  // Test aligned split synchronization.
  if constexpr (Group::provides_arrive_wait())
  {
    static_assert(cuda::std::is_same_v<ArrivalToken, decltype(group.arrive(coop::aligned))>);
    static_assert(cuda::std::is_void_v<decltype(group.wait(coop::aligned, cuda::std::declval<ArrivalToken&&>()))>);

    auto token = group.arrive(coop::aligned);
    group.wait(coop::aligned, cuda::std::move(token));
  }
}

template <class Hierarchy>
__device__ void test_this_queries(const coop::this_thread<Hierarchy>& group)
{
  // We need a view, because references can't be used in constant expressions before C++23.
  const coop::group_view group_view{group};
  static_assert(cuda::gpu_thread.static_count(group_view) == 1);

  REQUIRE_DEVICE(cuda::gpu_thread.count(group) == 1);
  REQUIRE_DEVICE(group.count(cuda::gpu_thread) == 1);
  REQUIRE_DEVICE(group.count(cuda::warp) == cuda::gpu_thread.count(cuda::warp));
  REQUIRE_DEVICE(group.count(cuda::block) == cuda::gpu_thread.count(cuda::block));
  REQUIRE_DEVICE(group.count(cuda::cluster) == cuda::gpu_thread.count(cuda::cluster));
  REQUIRE_DEVICE(group.count(cuda::grid) == cuda::gpu_thread.count(cuda::grid));

  REQUIRE_DEVICE(cuda::gpu_thread.rank(group) == 0);
  REQUIRE_DEVICE(group.rank(cuda::gpu_thread) == 0);
  REQUIRE_DEVICE(group.rank(cuda::warp) == cuda::gpu_thread.rank(cuda::warp));
  REQUIRE_DEVICE(group.rank(cuda::block) == cuda::gpu_thread.rank(cuda::block));
  REQUIRE_DEVICE(group.rank(cuda::cluster) == cuda::gpu_thread.rank(cuda::cluster));
  REQUIRE_DEVICE(group.rank(cuda::grid) == cuda::gpu_thread.rank(cuda::grid));

  REQUIRE_DEVICE(cuda::gpu_thread.is_root_rank(group));
}

template <class Hierarchy>
__device__ void test_this_queries(const coop::this_warp<Hierarchy>& group)
{
  // We need a view, because references can't be used in constant expressions before C++23.
  const coop::group_view group_view{group};
  static_assert(cuda::gpu_thread.static_count(group_view) == cuda::gpu_thread.static_count(cuda::warp, group_view));
  static_assert(cuda::warp.static_count(group_view) == 1);

  REQUIRE_DEVICE(cuda::gpu_thread.count(group) == cuda::gpu_thread.count(cuda::warp));
  REQUIRE_DEVICE(cuda::warp.count(group) == 1);
  REQUIRE_DEVICE(group.count(cuda::warp) == 1);
  REQUIRE_DEVICE(group.count(cuda::block) == cuda::warp.count(cuda::block));
  REQUIRE_DEVICE(group.count(cuda::cluster) == cuda::warp.count(cuda::cluster));
  REQUIRE_DEVICE(group.count(cuda::grid) == cuda::warp.count(cuda::grid));

  REQUIRE_DEVICE(cuda::gpu_thread.rank(group) == cuda::gpu_thread.rank(cuda::warp));
  REQUIRE_DEVICE(cuda::warp.rank(group) == 0);
  REQUIRE_DEVICE(group.rank(cuda::warp) == 0);
  REQUIRE_DEVICE(group.rank(cuda::block) == cuda::warp.rank(cuda::block));
  REQUIRE_DEVICE(group.rank(cuda::cluster) == cuda::warp.rank(cuda::cluster));
  REQUIRE_DEVICE(group.rank(cuda::grid) == cuda::warp.rank(cuda::grid));

  REQUIRE_DEVICE(cuda::gpu_thread.is_root_rank(group) == (cuda::gpu_thread.rank(cuda::warp) == 0));
  REQUIRE_DEVICE(cuda::warp.is_root_rank(group));
}

template <class Hierarchy>
__device__ void test_this_queries(const coop::this_block<Hierarchy>& group)
{
  // We need a view, because references can't be used in constant expressions before C++23.
  const coop::group_view group_view{group};
  static_assert(cuda::gpu_thread.static_count(group_view) == cuda::gpu_thread.static_count(cuda::block, group_view));
  static_assert(cuda::warp.static_count(group_view) == cuda::warp.static_count(cuda::block, group_view));
  static_assert(cuda::block.static_count(group_view) == 1);

  REQUIRE_DEVICE(cuda::gpu_thread.count(group) == cuda::gpu_thread.count(cuda::block));
  REQUIRE_DEVICE(cuda::warp.count(group) == cuda::warp.count(cuda::block));
  REQUIRE_DEVICE(cuda::block.count(group) == 1);
  REQUIRE_DEVICE(group.count(cuda::block) == 1);
  REQUIRE_DEVICE(group.count(cuda::cluster) == cuda::block.count(cuda::cluster));
  REQUIRE_DEVICE(group.count(cuda::grid) == cuda::block.count(cuda::grid));

  REQUIRE_DEVICE(cuda::gpu_thread.rank(group) == cuda::gpu_thread.rank(cuda::block));
  REQUIRE_DEVICE(cuda::warp.rank(group) == cuda::warp.rank(cuda::block));
  REQUIRE_DEVICE(cuda::block.rank(group) == 0);
  REQUIRE_DEVICE(group.rank(cuda::block) == 0);
  REQUIRE_DEVICE(group.rank(cuda::cluster) == cuda::block.rank(cuda::cluster));
  REQUIRE_DEVICE(group.rank(cuda::grid) == cuda::block.rank(cuda::grid));

  REQUIRE_DEVICE(cuda::gpu_thread.is_root_rank(group) == (cuda::gpu_thread.rank(cuda::block) == 0));
  REQUIRE_DEVICE(cuda::warp.is_root_rank(group) == (cuda::warp.rank(cuda::block) == 0));
  REQUIRE_DEVICE(cuda::block.is_root_rank(group));
}

template <class Hierarchy>
__device__ void test_this_queries(const coop::this_cluster<Hierarchy>& group)
{
  // We need a view, because references can't be used in constant expressions before C++23.
  const coop::group_view group_view{group};
  static_assert(cuda::gpu_thread.static_count(group_view) == cuda::gpu_thread.static_count(cuda::cluster, group_view));
  static_assert(cuda::warp.static_count(group_view) == cuda::warp.static_count(cuda::cluster, group_view));
  static_assert(cuda::block.static_count(group_view) == cuda::block.static_count(cuda::cluster, group_view));
  static_assert(cuda::cluster.static_count(group_view) == 1);

  REQUIRE_DEVICE(cuda::gpu_thread.count(group) == cuda::gpu_thread.count(cuda::cluster));
  REQUIRE_DEVICE(cuda::warp.count(group) == cuda::warp.count(cuda::cluster));
  REQUIRE_DEVICE(cuda::block.count(group) == cuda::block.count(cuda::cluster));
  REQUIRE_DEVICE(cuda::cluster.count(group) == 1);
  REQUIRE_DEVICE(group.count(cuda::cluster) == 1);
  REQUIRE_DEVICE(group.count(cuda::grid) == cuda::cluster.count(cuda::grid));

  REQUIRE_DEVICE(cuda::gpu_thread.rank(group) == cuda::gpu_thread.rank(cuda::cluster));
  REQUIRE_DEVICE(cuda::warp.rank(group) == cuda::warp.rank(cuda::cluster));
  REQUIRE_DEVICE(cuda::block.rank(group) == cuda::block.rank(cuda::cluster));
  REQUIRE_DEVICE(cuda::cluster.rank(group) == 0);
  REQUIRE_DEVICE(group.rank(cuda::cluster) == 0);
  REQUIRE_DEVICE(group.rank(cuda::grid) == cuda::cluster.rank(cuda::grid));

  REQUIRE_DEVICE(cuda::gpu_thread.is_root_rank(group) == (cuda::gpu_thread.rank(cuda::cluster) == 0));
  REQUIRE_DEVICE(cuda::warp.is_root_rank(group) == (cuda::warp.rank(cuda::cluster) == 0));
  REQUIRE_DEVICE(cuda::block.is_root_rank(group) == (cuda::block.rank(cuda::cluster) == 0));
  REQUIRE_DEVICE(cuda::cluster.is_root_rank(group));
}

template <class Hierarchy>
__device__ void test_this_queries(const coop::this_grid<Hierarchy>& group)
{
  // We need a view, because references can't be used in constant expressions before C++23.
  const coop::group_view group_view{group};
  static_assert(cuda::gpu_thread.static_count(group_view) == cuda::gpu_thread.static_count(cuda::grid, group_view));
  static_assert(cuda::warp.static_count(group_view) == cuda::warp.static_count(cuda::grid, group_view));
  static_assert(cuda::block.static_count(group_view) == cuda::block.static_count(cuda::grid, group_view));
  static_assert(cuda::cluster.static_count(group_view) == cuda::cluster.static_count(cuda::grid, group_view));
  static_assert(cuda::grid.static_count(group_view) == 1);

  REQUIRE_DEVICE(cuda::gpu_thread.count(group) == cuda::gpu_thread.count(cuda::grid));
  REQUIRE_DEVICE(cuda::warp.count(group) == cuda::warp.count(cuda::grid));
  REQUIRE_DEVICE(cuda::block.count(group) == cuda::block.count(cuda::grid));
  REQUIRE_DEVICE(cuda::cluster.count(group) == cuda::cluster.count(cuda::grid));
  REQUIRE_DEVICE(cuda::grid.count(group) == 1);
  REQUIRE_DEVICE(group.count(cuda::grid) == 1);

  REQUIRE_DEVICE(cuda::gpu_thread.rank(group) == cuda::gpu_thread.rank(cuda::grid));
  REQUIRE_DEVICE(cuda::warp.rank(group) == cuda::warp.rank(cuda::grid));
  REQUIRE_DEVICE(cuda::block.rank(group) == cuda::block.rank(cuda::grid));
  REQUIRE_DEVICE(cuda::cluster.rank(group) == cuda::cluster.rank(cuda::grid));
  REQUIRE_DEVICE(cuda::grid.rank(group) == 0);
  REQUIRE_DEVICE(group.rank(cuda::grid) == 0);

  REQUIRE_DEVICE(cuda::gpu_thread.is_root_rank(group) == (cuda::gpu_thread.rank(cuda::grid) == 0));
  REQUIRE_DEVICE(cuda::warp.is_root_rank(group) == (cuda::warp.rank(cuda::grid) == 0));
  REQUIRE_DEVICE(cuda::block.is_root_rank(group) == (cuda::block.rank(cuda::grid) == 0));
  REQUIRE_DEVICE(cuda::cluster.is_root_rank(group) == (cuda::cluster.rank(cuda::grid) == 0));
  REQUIRE_DEVICE(cuda::grid.is_root_rank(group));
}

template <template <class> class GroupTempl, class Level, class Config>
__device__ void test_this_group(const Level&, const Config& config)
{
  GroupTempl group{config};
  // nvcc 12.0 doesn't evaluate these static asserts correctly
#if !_CCCL_CUDA_COMPILER(NVCC, ==, 12, 0)
  static_assert(cuda::std::is_same_v<GroupTempl<typename Config::hierarchy_type>, decltype(group)>);
  static_assert(cuda::std::is_constructible_v<decltype(group), const typename Config::hierarchy_type&>);
#endif // !_CCCL_CUDA_COMPILER(NVCC, ==, 12, 0)

  test_common_properties<Level>(config.hierarchy(), group);
  test_this_queries(group);
}

struct TestKernel
{
  template <class Config>
  __device__ void operator()(const Config& config)
  {
    test_this_group<coop::this_thread>(cuda::gpu_thread, config);
    test_this_group<coop::this_warp>(cuda::warp, config);
    test_this_group<coop::this_block>(cuda::block, config);
    test_this_group<coop::this_cluster>(cuda::cluster, config);
    test_this_group<coop::this_grid>(cuda::grid, config);
  }
};

C2H_TEST("This group", "[group]")
{
  const auto device = cuda::devices[0];

  const cuda::stream stream{device};

  const auto config = cuda::make_config(cuda::grid_dims<2>(), cuda::block_dims<128>(), cuda::cooperative_launch{});
  cuda::launch(stream, config, TestKernel{});

  if (cuda::device_attributes::compute_capability(device) >= cuda::compute_capability{90})
  {
    const auto config_cluster = cuda::make_config(
      cuda::grid_dims<2>(), cuda::cluster_dims<3>(), cuda::block_dims<128>(), cuda::cooperative_launch{});
    cuda::launch(stream, config_cluster, TestKernel{});
  }

  stream.sync();
}
