//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cuda/experimental/coop/group>

#include "group_testing.cuh"

template <class Group>
__device__ void test_group_membership(const Group& group, cuda::std::uint32_t count, cuda::std::uint32_t rank)
{
  static_assert(cudax::coop::group<Group>);
  static_assert(cuda::std::is_same_v<cuda::thread_level, typename Group::unit_level>);

  REQUIRE(cuda::gpu_thread.count(group) == count);
  REQUIRE(cuda::gpu_thread.rank(group) == rank);
  REQUIRE(group.__mapping_result().unit_count() == count);
  REQUIRE(group.__mapping_result().unit_rank() == rank);
}

struct TestKernel1
{
  template <class Config>
  __device__ void operator()(Config config) const
  {
    auto parent_group = cudax::coop::make_this_group(cuda::warp, config);
    const auto rank   = cuda::gpu_thread.rank_as<cuda::std::uint32_t>(parent_group);

    const cudax::coop::generic_group group1{
      cuda::gpu_thread, parent_group, cudax::coop::group_by{cuda::std::cw<16>}, cudax::coop::lane_synchronizer{}};
    test_group_membership(group1, 16, rank % 16);
    REQUIRE(group1.count(parent_group) == 2);
    REQUIRE(group1.rank(parent_group) == rank / 16);
    group1.sync();
    group1.sync(cudax::coop::aligned);

    const cudax::coop::generic_group group2{
      cuda::gpu_thread, group1, cudax::coop::group_as{cuda::std::array{8, 8}}, cudax::coop::lane_synchronizer{}};
    test_group_membership(group2, 8, rank % 8);
    REQUIRE(group2.count(group1) == 2);
    REQUIRE(group2.rank(group1) == (rank % 16) / 8);
    group2.sync();
    group2.sync(cudax::coop::aligned);

    const cudax::coop::generic_group group3{
      cuda::gpu_thread, group2, cudax::coop::group_by{4}, cudax::coop::lane_synchronizer{}};
    test_group_membership(group3, 4, rank % 4);
    REQUIRE(group3.count(group2) == 2);
    REQUIRE(group3.rank(group2) == (rank % 8) / 4);
    group3.sync();
    group3.sync(cudax::coop::aligned);

    constexpr unsigned unit_counts[]{16, 8, 4, 4};
    const cudax::coop::generic_group group4{
      cuda::gpu_thread,
      parent_group,
      cudax::coop::group_as{unit_counts} | cudax::coop::group_by{4},
      cudax::coop::lane_synchronizer{}};
    test_group_membership(group4, 4, rank % 4);
    REQUIRE(group4.count(parent_group) == 8);
    REQUIRE(group4.rank(parent_group) == rank / 4);
    group4.sync();
    group4.sync(cudax::coop::aligned);

    constexpr unsigned partial_unit_counts[]{16, 4, 8};
    const auto group5 = cudax::coop::make_group<cudax::coop::generic_group>(
      cudax::coop::non_exhaustive,
      cuda::gpu_thread,
      parent_group,
      cudax::coop::group_as{partial_unit_counts} | cudax::coop::group_by{4},
      cudax::coop::lane_synchronizer{});
    REQUIRE(group5.has_value() == (rank < 28));
    if (group5)
    {
      test_group_membership(*group5, 4, rank % 4);
      REQUIRE(group5->count(parent_group) == 7);
      REQUIRE(group5->rank(parent_group) == rank / 4);
      group5->sync();
      group5->sync(cudax::coop::aligned);
    }
  }
};

struct TestKernel2
{
  template <class Config>
  __device__ void operator()(Config config) const
  {
    auto parent_group = cudax::coop::make_this_group(cuda::block, config);
    const auto rank   = cuda::gpu_thread.rank_as<cuda::std::uint32_t>(parent_group);

    auto& barriers = get_barriers<4>(cuda::block);

    const cudax::coop::generic_group group1{
      cuda::gpu_thread,
      parent_group,
      cudax::coop::group_by{cuda::std::cw<32>},
      cudax::coop::barrier_synchronizer{barriers}};
    test_group_membership(group1, 32, rank % 32);
    REQUIRE(group1.count(parent_group) == 4);
    REQUIRE(group1.rank(parent_group) == rank / 32);

    const cudax::coop::generic_group group2{
      cuda::gpu_thread, group1, cudax::coop::group_as{cuda::std::array{16, 16}}, cudax::coop::lane_synchronizer{}};
    check_arrive_wait<false>(group2);
    test_group_membership(group2, 16, rank % 16);
    REQUIRE(group2.count(group1) == 2);
    REQUIRE(group2.rank(group1) == (rank % 32) / 16);

    const cudax::coop::generic_group group3{
      cuda::gpu_thread, group2, cudax::coop::group_by{cuda::std::cw<8>}, cudax::coop::level_synchronizer{}};
    test_group_membership(group3, 8, rank % 8);
    REQUIRE(group3.count(group2) == 2);
    REQUIRE(group3.rank(group2) == (rank % 16) / 8);

    const cudax::coop::generic_group group4{
      cuda::gpu_thread, group3, cudax::coop::identity_mapping{}, cudax::coop::lane_synchronizer{}};
    test_group_membership(group4, 8, rank % 8);
    REQUIRE(group4.count(group3) == 1);
    REQUIRE(group4.rank(group3) == 0);

    group1.sync();
    group2.sync();
    group3.sync(cudax::coop::aligned);
    group4.sync();
  }
};

struct TestKernel3
{
  template <class Config>
  __device__ void operator()(Config config) const
  {
    auto parent_group = cudax::coop::make_this_group(cuda::block, config);
    const auto rank   = cuda::warp.rank_as<cuda::std::uint32_t>(parent_group);

    auto& barriers1 = get_barriers<2, 0>(cuda::block);

    const cudax::coop::generic_group group1{
      cuda::warp, parent_group, cudax::coop::group_by{cuda::std::cw<16>}, cudax::coop::barrier_synchronizer{barriers1}};
    REQUIRE(cuda::warp.count(group1) == 16);
    REQUIRE(cuda::warp.rank(group1) == rank % 16);
    REQUIRE(group1.count(parent_group) == 2);
    REQUIRE(group1.rank(parent_group) == rank / 16);

    auto& barriers2a = get_barriers<2, 1>(cuda::block);
    auto& barriers2b = get_barriers<2, 3>(cuda::block);

    const cudax::coop::generic_group group2{
      cuda::warp,
      group1,
      cudax::coop::group_by{cuda::std::cw<8>},
      cudax::coop::barrier_synchronizer{(group1.rank(parent_group) == 0) ? barriers2a : barriers2b}};
    REQUIRE(cuda::warp.count(group2) == 8);
    REQUIRE(cuda::warp.rank(group2) == rank % 8);
    REQUIRE(group2.count(group1) == 2);
    REQUIRE(group2.rank(group1) == (rank / 8) % 2);

    group1.sync();
    group2.sync();
    group1.sync(cudax::coop::aligned);
    group2.sync(cudax::coop::aligned);
  }
};

C2H_TEST("Group Stacking", "[group]")
{
  const auto device = cuda::devices[0];

  const cuda::stream stream{device};

  {
    const auto config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<32>());
    cuda::launch(stream, config, TestKernel1{});
  }
  {
    const auto config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<128>());
    cuda::launch(stream, config, TestKernel2{});
  }
  {
    const auto config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<1024>());
    cuda::launch(stream, config, TestKernel3{});
  }

  stream.sync();
}
