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

TEST_DEVICE_FUNC void test_narrowing()
{
  // expected-error@*:* {{static range elements must be representable in the target type without narrowing}}
  // expected-note@*:* 0+ {{}}
  // expected-error@+1 0-1 {{no viable constructor or deduction guide}}
  [[maybe_unused]] const coop::group_as split{cuda::std::integer_sequence<int, -1, 12>{}};
}

int main(int, char**)
{
  return 0;
}
