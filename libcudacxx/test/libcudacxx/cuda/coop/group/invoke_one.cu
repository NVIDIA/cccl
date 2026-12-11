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
#include <cuda/std/cstddef>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include "group_testing.h"

__device__ cuda::std::size_t invoke_count;
__device__ int global_value = 1;

__device__ void update_invoke_count()
{
  cuda::atomic_ref<cuda::std::size_t, cuda::thread_scope_device>
  {
    invoke_count
  }
  ++;
}

template <class Group>
__device__ void check_and_reset_invoke_count(const Group& group)
{
  group.sync(coop::aligned);
  __threadfence();

  REQUIRE_DEVICE(cuda::atomic_ref<cuda::std::size_t, cuda::thread_scope_device>{invoke_count} == 1);
  __threadfence();

  if (cuda::gpu_thread.is_root_rank(group))
  {
    cuda::atomic_ref<cuda::std::size_t, cuda::thread_scope_device>{invoke_count} = 0;
  }
  __threadfence();
  group.sync(coop::aligned);
}

template <class Group>
__device__ void test_invoke_one(const Group& group)
{
  // invoke_one callable with void return type
  {
    auto callable = []() {
      update_invoke_count();
    };

    // NOLINTNEXTLINE(cccl-simplify-type-traits)
    static_assert(cuda::std::is_same_v<void, decltype(coop::invoke_one(group, callable))>);

    coop::invoke_one(group, callable);

    check_and_reset_invoke_count(group);
  }

  // invoke_one callable with value return type
  {
    auto callable = []() -> int {
      update_invoke_count();
      return 1;
    };

    static_assert(cuda::std::is_same_v<cuda::std::optional<int>, decltype(coop::invoke_one(group, callable))>);

    const auto ret = coop::invoke_one(group, callable);
    REQUIRE_DEVICE(ret.has_value() == coop::__elect_one(group));
    if (ret.has_value())
    {
      REQUIRE_DEVICE(ret == 1);
    }

    check_and_reset_invoke_count(group);
  }

  // invoke_one callable with l-value reference return type
  {
    auto callable = []() -> int& {
      update_invoke_count();
      return global_value;
    };

    static_assert(cuda::std::is_same_v<cuda::std::optional<int&>, decltype(coop::invoke_one(group, callable))>);

    const auto ret = coop::invoke_one(group, callable);
    REQUIRE_DEVICE(ret.has_value() == coop::__elect_one(group));
    if (ret.has_value())
    {
      REQUIRE_DEVICE(ret == 1);
      REQUIRE_DEVICE(&ret.value() == &global_value);
    }

    check_and_reset_invoke_count(group);
  }

  // invoke_one callable with r-value reference return type
  {
    auto callable = []() -> int&& {
      update_invoke_count();
      return cuda::std::move(global_value);
    };

    static_assert(cuda::std::is_same_v<cuda::std::optional<int>, decltype(coop::invoke_one(group, callable))>);

    const auto ret = coop::invoke_one(group, callable);
    REQUIRE_DEVICE(ret.has_value() == coop::__elect_one(group));
    if (ret.has_value())
    {
      REQUIRE_DEVICE(ret == 1);
    }

    check_and_reset_invoke_count(group);
  }

  // Check that invoke_one correctly forwards the arguments for invocable with void return type.
  {
    auto callable = [](auto&& arg1, auto&& arg2) -> void {
      static_assert(cuda::std::is_same_v<int&, decltype(arg1)>);
      static_assert(cuda::std::is_same_v<unsigned&&, decltype(arg2)>);

      REQUIRE_DEVICE(arg1 == 2);
      REQUIRE_DEVICE(arg2 == 20u);
    };

    int arg1{2};
    unsigned arg2{20};
    coop::invoke_one(group, callable, arg1, cuda::std::move(arg2));
  }

  // Check that invoke_one correctly forwards the arguments for invocable with non-void return type.
  {
    auto callable = [](auto&& arg1, auto&& arg2) -> int {
      static_assert(cuda::std::is_same_v<int&, decltype(arg1)>);
      static_assert(cuda::std::is_same_v<unsigned&&, decltype(arg2)>);

      REQUIRE_DEVICE(arg1 == 2);
      REQUIRE_DEVICE(arg2 == 20u);

      return 1;
    };

    int arg1{2};
    unsigned arg2{20};
    const auto ret = coop::invoke_one(group, callable, arg1, cuda::std::move(arg2));

    REQUIRE_DEVICE(ret.has_value() == coop::__elect_one(group));
    if (ret.has_value())
    {
      REQUIRE_DEVICE(ret == 1);
    }
  }
}

struct TestKernel
{
  template <class Config>
  __device__ void operator()(const Config& config)
  {
    // We want only 1 unit to be used for the test.

    // Test this groups.
    if (cuda::gpu_thread.rank(cuda::grid, config) == 0)
    {
      test_invoke_one(coop::this_thread{config});
    }
    if (cuda::warp.rank(cuda::grid, config) == 0)
    {
      test_invoke_one(coop::this_warp{config});
    }
    if (cuda::block.rank(cuda::grid, config) == 0)
    {
      test_invoke_one(coop::this_block{config});
    }
    if (cuda::cluster.rank(cuda::grid, config) == 0)
    {
      test_invoke_one(coop::this_cluster{config});
    }
    test_invoke_one(coop::this_grid{config});

    // Test custom groups.
    if (cuda::warp.rank(cuda::grid, config) == 0)
    {
      const coop::this_warp warp{config};
      const coop::generic_group group{
        cuda::gpu_thread, warp, coop::group_by{cuda::std::cw<4>}, coop::lane_synchronizer{}};

      if (group.rank(warp) == 0)
      {
        test_invoke_one(group);
      }
    }
  }
};

C2H_TEST("Invoke one", "[group]")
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
