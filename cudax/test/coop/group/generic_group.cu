//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/atomic>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cuda/experimental/coop/group>

#include "group_testing.cuh"

namespace
{
__device__ unsigned global_var = 0;

template <class Unit, class Level, class Hierarchy, class Group>
__device__ void test_common_properties(const Hierarchy&, Group& group)
{
  // Assert that Group satisfies the group concept.
  static_assert(cudax::coop::group<Group>);

  // Test types
  static_assert(cuda::std::is_same_v<Unit, typename Group::unit_level>);
  static_assert(cuda::std::is_same_v<Level, typename Group::boundary_level>);

  // Test Group::arrival_token.
  using ArrivalToken = typename Group::arrival_token;
  static_assert(cuda::std::is_move_constructible_v<ArrivalToken>);
  static_assert(cuda::std::is_move_assignable_v<ArrivalToken>);
  static_assert(cuda::std::is_destructible_v<ArrivalToken>);

  // Test that the group can be queried for it's hierarchy.
  {
    decltype(auto) hierarchy = cuda::std::as_const(group).hierarchy();
    static_assert(cuda::std::is_same_v<decltype(hierarchy), const Hierarchy&>);
  }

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

  // Test that the group can be synchronized using .sync_aligned() method.
  {
    static_assert(cuda::std::is_same_v<void, decltype(group.sync_aligned())>); // NOLINT(cccl-simplify-type-traits)

    // .sync_aligned() method must be called by all threads in the group uniformly in one place.
    group.sync_aligned();
  }

  // Test that the group can be synchronized using .arrive_aligned() + .wait_aligned() methods.
  {
    static_assert(cuda::std::is_same_v<ArrivalToken, decltype(group.arrive_aligned())>);
    // NOLINTNEXTLINE(cccl-simplify-type-traits)
    static_assert(cuda::std::is_same_v<void, decltype(group.wait_aligned(cuda::std::declval<ArrivalToken&&>()))>);

    group.wait_aligned(group.arrive_aligned());
  }
}

template <cuda::std::size_t StaticN, class ParentGroup, class MappingResult, class Synchronizer>
__device__ void
test_queries(const cudax::coop::generic_group<cuda::thread_level, ParentGroup, MappingResult, Synchronizer>& group,
             const ParentGroup& parent_group)
{
  // We need a view, because references can't be used in constant expressions before C++23.
  const cudax::coop::group_view group_view{group};
  static_assert(cuda::gpu_thread.static_count(group_view) == StaticN);

  using Group = cuda::std::remove_cvref_t<decltype(group)>;
  using Bound = typename Group::boundary_level;

  const auto count_ref = group.__mapping_result().unit_count();
  const auto rank_ref  = cuda::gpu_thread.rank(Bound{}, group.hierarchy()) % count_ref;

  REQUIRE(cuda::gpu_thread.count(group) == count_ref);
  REQUIRE(cuda::gpu_thread.rank(group) == rank_ref);
  REQUIRE(cuda::gpu_thread.is_root_rank(group) == (rank_ref == 0));

  const auto static_group_count_ref = group.__mapping_result().static_group_count();
  const auto group_count_ref        = group.__mapping_result().group_count();
  const auto group_rank_ref         = group.__mapping_result().group_rank();

  static_assert(cuda::std::is_same_v<decltype(group.static_rank(parent_group)), cuda::std::size_t>);
  REQUIRE(group_view.static_rank(parent_group) == MappingResult::static_group_rank());
  REQUIRE(group.static_rank(parent_group) == MappingResult::static_group_rank());

  REQUIRE(group.static_count(parent_group) == static_group_count_ref);
  REQUIRE(group.count(parent_group) == group_count_ref);
  REQUIRE(group.rank(parent_group) == group_rank_ref);
}

template <cuda::std::size_t N, class Unit, class Level, class Config>
__device__ void test_group_by_group(Unit unit, Level level, Config config)
{
  constexpr cuda::std::size_t nbarriers = unit.static_count(level, config) / N;

  auto parent_group = cudax::coop::make_this_group(level, config);

  {
    auto& barriers = get_barriers<nbarriers, 0>(level);

    const cudax::coop::group_by mapping{cuda::std::cw<N>};
    cudax::coop::barrier_synchronizer synchronizer{barriers};
    cudax::coop::generic_group group{unit, parent_group, mapping, synchronizer};

    test_common_properties<Unit, Level>(config.hierarchy(), group);
    static_assert(group.static_rank(parent_group) == (nbarriers == 1 ? 0 : cuda::std::dynamic_extent));
    test_queries<N>(group, parent_group);
    group.sync();
  }
  {
    auto& barriers = get_barriers<nbarriers, 1>(level);

    const cudax::coop::group_by mapping{N};
    cudax::coop::barrier_synchronizer synchronizer{barriers};
    cudax::coop::generic_group group{unit, parent_group, mapping, synchronizer};

    test_common_properties<Unit, Level>(config.hierarchy(), group);
    static_assert(group.static_rank(parent_group) == cuda::std::dynamic_extent);
    test_queries<cuda::std::dynamic_extent>(group, parent_group);
    group.sync();
  }
}

template <class Unit, class Level, class Config>
__device__ void test_group_by_group(const Unit& unit, const Level& level, const Config& config)
{
  // powers of 2
  test_group_by_group<1>(unit, level, config);
  test_group_by_group<4>(unit, level, config);
  test_group_by_group<16>(unit, level, config);
  test_group_by_group<32>(unit, level, config);

  if constexpr (!cuda::std::is_same_v<Level, cuda::warp_level>)
  {
    test_group_by_group<64>(unit, level, config);
    test_group_by_group<128>(unit, level, config);
  }
}

struct TestKernel
{
  template <class Config>
  __device__ void operator()(const Config& config)
  {
    // todo(dabayer): Investigate why enabling warp leads to launch failure and cluster deadlocks.
    // test_group_by_group(cuda::gpu_thread, cuda::warp, config);
    test_group_by_group(cuda::gpu_thread, cuda::block, config);
    // test_group_by_group(cuda::gpu_thread, cuda::cluster, config);
    test_group_by_group(cuda::gpu_thread, cuda::grid, config);
  }
};
} // namespace

C2H_TEST("Group", "[group]")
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
