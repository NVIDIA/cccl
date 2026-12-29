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
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include "../group_testing.h"

template <class Config, class... NonExhaustive>
__device__ void test_identity_mapping(Config config, const NonExhaustive&... non_exhaustive)
{
  using Mapping = coop::identity_mapping;

  // Test default constructor.
  {
    static_assert(cuda::std::is_trivially_default_constructible_v<Mapping>);
    static_assert(cuda::std::is_empty_v<Mapping>);

    [[maybe_unused]] const coop::identity_mapping mapping;
  }

  // Test map(...).
  {
    const coop::this_warp parent_group{config};
    const ThreadsInWarpMappingResult prev_mapping_result;

    static_assert(coop::__group_mapping_result<decltype(cuda::std::declval<const Mapping>().map(
                    non_exhaustive..., cuda::gpu_thread, parent_group, prev_mapping_result))>);

    const Mapping mapping;
    // NOLINTNEXTLINE(misc-const-correctness)
    auto result  = mapping.map(non_exhaustive..., cuda::gpu_thread, parent_group, prev_mapping_result);
    using Result = decltype(result);

    static_assert(cuda::std::is_same_v<Result, ThreadsInWarpMappingResult>);

    static_assert(Result::static_group_count() == ThreadsInWarpMappingResult::static_group_count());
    static_assert(Result::static_group_rank() == ThreadsInWarpMappingResult::static_group_rank());
    REQUIRE_DEVICE(result.group_count() == prev_mapping_result.group_count());
    REQUIRE_DEVICE(result.group_rank() == prev_mapping_result.group_rank());

    static_assert(Result::static_unit_count() == ThreadsInWarpMappingResult::static_unit_count());
    REQUIRE_DEVICE(result.unit_count() == prev_mapping_result.unit_count());
    REQUIRE_DEVICE(result.unit_rank() == prev_mapping_result.unit_rank());

    REQUIRE_DEVICE(result.lane_mask() == prev_mapping_result.lane_mask());

    REQUIRE_DEVICE(result.is_valid() == prev_mapping_result.is_valid());
    static_assert(Result::is_always_exhaustive() == ThreadsInWarpMappingResult::is_always_exhaustive());
    static_assert(Result::is_always_contiguous() == ThreadsInWarpMappingResult::is_always_contiguous());
  }
}

struct TestKernel
{
  template <class Config>
  __device__ void operator()(const Config& config)
  {
    test_identity_mapping(config);
    test_identity_mapping(config, coop::non_exhaustive);
  }
};

C2H_TEST("Identity mapping", "[group]")
{
  const auto device = cuda::devices[0];

  const cuda::stream stream{device};

  {
    const auto config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<8, 4>());
    cuda::launch(stream, config, TestKernel{});
  }
  {
    const auto config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims(dim3{8, 4}));
    cuda::launch(stream, config, TestKernel{});
  }

  stream.sync();
}
