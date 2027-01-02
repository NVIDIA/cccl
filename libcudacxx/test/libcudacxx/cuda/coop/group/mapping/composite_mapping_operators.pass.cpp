//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// The C2H test of composite_mapping does not run with NVRTC. This test composes three mappings with each operator|
// overload that takes a composite_mapping, so that NVRTC compiles them too.

// These mappings operate on individual CUDA threads.
// UNSUPPORTED: force-tile

#define _CCCL_ENABLE_GROUPS 1

#include <cuda/__coop/group>
#include <cuda/hierarchy>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/warp>

#include <nv/target>

#include "../group_testing.h"
#include "test_macros.h"

template <class Mapping, class Warp>
TEST_DEVICE_FUNC void test_mapping(Mapping mapping, const Warp& warp)
{
  // The first mapping excludes the incomplete group; the second excludes each group's last unit.
  const ThreadsInWarpMappingResult prev_mapping_result;
  const auto result = mapping.map(coop::non_exhaustive, cuda::gpu_thread, warp, prev_mapping_result);
  using Result      = decltype(result);

  static_assert(Result::static_group_count() == 10);
  static_assert(Result::static_unit_count() == 2);

  const auto lane         = cuda::gpu_thread.rank_as<unsigned>(cuda::warp);
  const auto is_valid_ref = lane < 30 && lane % 3 < 2;
  assert(result.is_valid() == is_valid_ref);
  if (is_valid_ref)
  {
    assert(result.group_rank() == lane / 3);
    assert(result.unit_rank() == lane % 3);
  }
}

TEST_DEVICE_FUNC void test()
{
  const cuda::hierarchy hierarchy{cuda::grid_dims(gridDim.x), cuda::block_dims<32>()};
  const coop::this_warp warp{hierarchy};

  const coop::group_by group_by{cuda::std::cw<3>};
  const coop::take take{cuda::std::cw<2>};
  const coop::identity_mapping identity{};
  using Expected = coop::composite_mapping<cuda::std::remove_cv_t<decltype(group_by)>,
                                           cuda::std::remove_cv_t<decltype(take)>,
                                           cuda::std::remove_cv_t<decltype(identity)>>;

  const auto composite_lhs = (group_by | take) | identity;
  static_assert(cuda::std::is_same_v<decltype(composite_lhs), const Expected>);
  test_mapping(composite_lhs, warp);

  const auto composite_rhs = group_by | (take | identity);
  static_assert(cuda::std::is_same_v<decltype(composite_rhs), const Expected>);
  test_mapping(composite_rhs, warp);

  const auto composite_both = coop::composite_mapping{group_by} | (take | identity);
  static_assert(cuda::std::is_same_v<decltype(composite_both), const Expected>);
  test_mapping(composite_both, warp);
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (cuda_thread_count = 32;), (test();))
  return 0;
}
