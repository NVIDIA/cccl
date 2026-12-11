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
#include <cuda/std/utility>

#include "../group_testing.h"
#include "test_macros.h"

TEST_DEVICE_FUNC void test_negative_id()
{
  // expected-error@*:* {{Invalid native warp barrier id}}
  // expected-note@*:* 0+ {{}}
  [[maybe_unused]] const coop::interwarp_synchronizer synchronizer{cuda::std::integer_sequence<int, -1>{}};
}

int main(int, char**)
{
  return 0;
}
