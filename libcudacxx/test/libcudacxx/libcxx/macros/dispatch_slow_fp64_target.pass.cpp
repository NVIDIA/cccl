//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// nvc++ only knows the target after preprocessing, so there _CCCL_DISPATCH_SLOW_FP64_TARGET is the dispatch below.
// UNSUPPORTED: nvhpc

#include <cuda/__cccl_config>
#include <cuda/std/cassert>

#include "test_macros.h"

// _CCCL_DISPATCH_SLOW_FP64_TARGET selects its branch when its header is preprocessed. This test compares that
// selection with a dispatch over the same targets at the point of use.

TEST_FUNC constexpr bool selected_branch()
{
  bool slow_fp64 = false;
  _CCCL_DISPATCH_SLOW_FP64_TARGET(slow_fp64 = true;)
  return slow_fp64;
}

TEST_FUNC constexpr bool dispatched_branch()
{
  bool slow_fp64 = false;
  NV_DISPATCH_TARGET(
    NV_IS_EXACTLY_SM_75,
    (slow_fp64 = true;),
    NV_IS_EXACTLY_SM_86,
    (slow_fp64 = true;),
    NV_IS_EXACTLY_SM_87,
    (slow_fp64 = true;),
    NV_IS_EXACTLY_SM_88,
    (slow_fp64 = true;),
    NV_IS_EXACTLY_SM_89,
    (slow_fp64 = true;),
    NV_HAS_FEATURE_SM_103a,
    (slow_fp64 = true;),
    NV_IS_EXACTLY_SM_110,
    (slow_fp64 = true;),
    NV_IS_EXACTLY_SM_120,
    (slow_fp64 = true;),
    NV_IS_EXACTLY_SM_121,
    (slow_fp64 = true;))
  return slow_fp64;
}

TEST_FUNC constexpr bool test()
{
  assert(selected_branch() == dispatched_branch());
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test(), "");
  return 0;
}
