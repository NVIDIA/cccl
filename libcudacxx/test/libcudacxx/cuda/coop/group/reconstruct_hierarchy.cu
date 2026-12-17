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
#include <cuda/std/mdspan>
#include <cuda/std/span>
#include <cuda/stream>

#include "group_testing.h"

template <class Unit, class... Descs>
__device__ void check_reconstructed_hierarchy(const cuda::hierarchy<Unit, Descs...>& expected)
{
  using Hierarchy = cuda::hierarchy<Unit, Descs...>;
  const typename Hierarchy::top_level_type level{};
  // Only the launch supplies the values of the dynamic extents.
  const auto group = coop::make_this_group(level, Hierarchy{Descs{}...});
  static_assert(group.count(level) == 1);
  REQUIRE_DEVICE(group.hierarchy() == expected);
  if constexpr (Hierarchy::has_level(cuda::block))
  {
    REQUIRE_DEVICE(cuda::gpu_thread.extents(cuda::block, group) == expected.level(cuda::block).extents());
  }
}

struct CheckHierarchy
{
  template <class Config>
  __device__ void operator()(const Config& config) const
  {
    const auto& hierarchy = config.hierarchy();
    check_reconstructed_hierarchy(hierarchy);
    check_reconstructed_hierarchy(hierarchy.fragment(cuda::gpu_thread, cuda::block));
    check_reconstructed_hierarchy(hierarchy.fragment(cuda::block, cuda::grid));
    if constexpr (Config::hierarchy_type::has_level(cuda::cluster))
    {
      check_reconstructed_hierarchy(hierarchy.fragment(cuda::cluster, cuda::grid));
    }
  }
};

C2H_TEST("Group hierarchy reflects the launch dimensions", "[group]")
{
  const auto device = cuda::devices[0];
  const cuda::stream stream{device};
  const auto grid  = cuda::grid_dims(dim3{2, 3, 4});
  const auto block = cuda::block_dims(dim3{8, 4, 2});
  cuda::launch(stream, cuda::make_config(grid, block), CheckHierarchy{});

  using Extents = cuda::std::extents<int, 8, cuda::std::dynamic_extent, 2>;
  const cuda::hierarchy_level_desc<cuda::block_level, Extents> mixed_block{Extents{4}};
  cuda::launch(stream, cuda::make_config(cuda::grid_dims<1>(), mixed_block), CheckHierarchy{});

  if (cuda::device_attributes::compute_capability(device) >= cuda::compute_capability{90})
  {
    const auto cluster = cuda::cluster_dims(dim3{1, 2, 2});
    cuda::launch(stream, cuda::make_config(grid, cluster, block), CheckHierarchy{});
  }
  stream.sync();
}
