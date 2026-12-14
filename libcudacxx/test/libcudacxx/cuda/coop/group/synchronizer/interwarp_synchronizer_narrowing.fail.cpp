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
#include <cuda/std/array>

#include "../group_testing.h"
#include "test_macros.h"

struct FloatingPointBarrierIds
{
  // Even exactly representable barrier IDs require an integer element type.
  static constexpr cuda::std::array<double, 2> value{0.0, 1.0};
};

TEST_DEVICE_FUNC void test_narrowing()
{
  // expected-note@*:* 0+ {{}}
  // expected-error@+1 {{no viable constructor or deduction guide}}
  [[maybe_unused]] const coop::interwarp_synchronizer synchronizer{FloatingPointBarrierIds{}};
}

int main(int, char**)
{
  return 0;
}
