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
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include "group_testing.h"

template <template <class...> class GroupTempl, class... Args>
__device__ void test_make_group(Args&&... args)
{
  auto group = coop::make_group<GroupTempl>(cuda::std::forward<Args>(args)...); // NOLINT(misc-const-correctness)

  static_assert(cuda::std::is_same_v<decltype(GroupTempl{cuda::std::forward<Args>(args)...}), decltype(group)>);

  group.sync(coop::aligned);
}

template <template <class...> class GroupTempl,
          bool IsAlwaysExhaustive,
          class Unit,
          class ParentGroup,
          class Mapping,
          class Synchronizer>
__device__ void test_make_group_non_exhaustive(
  bool is_valid, const Unit& unit, const ParentGroup& parent, Mapping&& mapping, Synchronizer&& synchronizer)
{
  const auto init_mapping_result = coop::__make_init_group_mapping_result<Unit>(parent);
  using MappingResult            = decltype(mapping.map(coop::non_exhaustive, unit, parent, init_mapping_result));
  using SynchronizerInstance = decltype(synchronizer.make_instance(unit, parent, cuda::std::declval<MappingResult>()));
  using Group                = GroupTempl<Unit, ParentGroup, MappingResult, SynchronizerInstance>;

  auto group = coop::make_group<GroupTempl>(
    coop::non_exhaustive,
    unit,
    parent,
    cuda::std::forward<Mapping>(mapping),
    cuda::std::forward<Synchronizer>(synchronizer));

  static_assert(cuda::std::is_same_v<cuda::std::optional<Group>, decltype(group)>);
  static_assert(MappingResult::is_always_exhaustive() == IsAlwaysExhaustive);

  REQUIRE_DEVICE(group.has_value() == is_valid);
  if (group)
  {
    group->sync(coop::aligned);
  }
}

struct TestKernel
{
  template <class Config>
  __device__ void operator()(const Config& config)
  {
    // Test this group construction.
    test_make_group<coop::this_thread>(config);
    test_make_group<coop::this_warp>(config);
    test_make_group<coop::this_block>(config);
    test_make_group<coop::this_cluster>(config);
    test_make_group<coop::this_grid>(config);

    // Test coalesced group.
    test_make_group<coop::coalesced_group>(config);

    // Test generic group.
    test_make_group<coop::generic_group>(
      cuda::gpu_thread, coop::this_warp{config}, coop::group_by{cuda::std::cw<4>}, coop::lane_synchronizer{});

    // Test virtual group.
    test_make_group<coop::virtual_group>(cuda::gpu_thread, coop::this_warp{config}, coop::group_by{cuda::std::cw<4>});

    // Test group view.
    test_make_group<coop::group_view>(cuda::gpu_thread, coop::this_warp{config});

    // Test non-exhaustive generic group.
    test_make_group_non_exhaustive<coop::generic_group, false>(
      cuda::gpu_thread.rank(cuda::warp) < 28,
      cuda::gpu_thread,
      coop::this_warp{config},
      coop::group_by{7},
      coop::lane_synchronizer{});

    test_make_group_non_exhaustive<coop::generic_group, false>(
      cuda::gpu_thread.rank(cuda::warp) < 28,
      cuda::gpu_thread,
      coop::this_warp{config},
      coop::group_by{cuda::std::cw<7>},
      coop::lane_synchronizer{});

    test_make_group_non_exhaustive<coop::generic_group, true>(
      true, cuda::gpu_thread, coop::this_warp{config}, coop::group_by{cuda::std::cw<4>}, coop::lane_synchronizer{});

    test_make_group_non_exhaustive<coop::generic_group, false>(
      cuda::gpu_thread.rank(cuda::warp) < 16,
      cuda::gpu_thread,
      coop::this_warp{config},
      coop::group_as{cuda::std::array{4, 12}},
      coop::lane_synchronizer{});

    test_make_group_non_exhaustive<coop::generic_group, false>(
      cuda::gpu_thread.rank(cuda::warp) < 16,
      cuda::gpu_thread,
      coop::this_warp{config},
      coop::take{cuda::std::cw<16>},
      coop::lane_synchronizer{});

    test_make_group_non_exhaustive<coop::generic_group, false>(
      false, cuda::gpu_thread, coop::this_warp{config}, coop::take{cuda::std::cw<0>}, coop::lane_synchronizer{});
  }
};

C2H_TEST("Make group", "[group]")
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
