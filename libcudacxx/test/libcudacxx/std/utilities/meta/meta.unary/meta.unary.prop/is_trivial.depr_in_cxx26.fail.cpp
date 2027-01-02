//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// REQUIRES: verify-support
// TREAT_WARNINGS_AS_ERRORS.

#include <cuda/std/type_traits>

#include "test_macros.h"

#if TEST_STD_VER > 2023
static_assert(cuda::std::is_trivial<int>::value); // expected-error {{'is_trivial<int>' is deprecated}}
static_assert(cuda::std::is_trivial_v<int>); // expected-error {{'is_trivial_v<int>' is deprecated}}
#else
// expected-no-diagnostics
static_assert(cuda::std::is_trivial<int>::value);
static_assert(cuda::std::is_trivial_v<int>);
#endif

int main(int, char**)
{
  return 0;
}
