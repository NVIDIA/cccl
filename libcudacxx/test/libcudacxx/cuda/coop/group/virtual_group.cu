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
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include "group_testing.h"

template <class Config, class Level>
__device__ void test_virtual_group(Config config, Level level)
{
  const auto g = coop::make_this_group(level, config);

  // Test virtual group with identity mapping.
  {
    const coop::virtual_group vg{cuda::gpu_thread, g, coop::identity_mapping{}};

    REQUIRE_DEVICE(cuda::gpu_thread.count(vg) == cuda::gpu_thread.count(g));
    REQUIRE_DEVICE(cuda::gpu_thread.rank(vg) == cuda::gpu_thread.rank(g));

    static_assert(vg.static_count(g) == 1);
    static_assert(vg.static_rank(g) == 0);
    REQUIRE_DEVICE(vg.count(g) == 1);
    REQUIRE_DEVICE(vg.rank(g) == 0);

    static_assert(vg.is_always_contiguous());

    test_group_synchronization<decltype(g)::provides_arrive_wait()>(vg);
  }

  // Test virtual group with group_by mapping.
  if constexpr (!cuda::std::is_same_v<Level, cuda::thread_level>)
  {
    constexpr auto n = 4;

    const coop::virtual_group vg{cuda::gpu_thread, g, coop::group_by{cuda::std::cw<n>}};

    REQUIRE_DEVICE(cuda::gpu_thread.count(vg) == n);
    REQUIRE_DEVICE(cuda::gpu_thread.rank(vg) == cuda::gpu_thread.rank(g) % n);

    static_assert(vg.static_rank(g) == cuda::std::dynamic_extent);
    REQUIRE_DEVICE(vg.count(g) == cuda::gpu_thread.count(g) / n);
    REQUIRE_DEVICE(vg.rank(g) == cuda::gpu_thread.rank(g) / n);

    static_assert(vg.is_always_contiguous());

    test_group_synchronization<decltype(g)::provides_arrive_wait()>(vg);
  }
}

struct TestKernel
{
  template <class Config>
  __device__ void operator()(Config config) const
  {
    test_virtual_group(config, cuda::gpu_thread);
    test_virtual_group(config, cuda::warp);
    test_virtual_group(config, cuda::block);
    test_virtual_group(config, cuda::cluster);
    test_virtual_group(config, cuda::grid);
  }
};

C2H_TEST("Virtual Group", "[virtual_group]")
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
