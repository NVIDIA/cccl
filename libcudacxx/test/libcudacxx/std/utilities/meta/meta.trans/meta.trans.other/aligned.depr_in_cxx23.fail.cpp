//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// Check the C++23 deprecation diagnostics with Clang's -verify.
// REQUIRES: verify-support
// TREAT_WARNINGS_AS_ERRORS.

#include <cuda/std/type_traits>

#include "test_macros.h"

#if TEST_STD_VER >= 2023
using Storage = cuda::std::aligned_storage<8>::type; // expected-error {{'aligned_storage<8>' is deprecated}}
using Union   = cuda::std::aligned_union<8, int>::type; // expected-error {{'aligned_union<8, int>' is deprecated}}

// Clang started diagnosing deprecated alias templates in version 19.
#  if TEST_COMPILER(CLANG, >=, 19)
using StorageT = cuda::std::aligned_storage_t<8>; // expected-error {{'aligned_storage_t' is deprecated}}
using UnionT   = cuda::std::aligned_union_t<8, int>; // expected-error {{'aligned_union_t' is deprecated}}
#  endif
#else
// expected-no-diagnostics
static_assert(cuda::std::is_same_v<cuda::std::aligned_storage<8>::type, cuda::std::aligned_storage_t<8>>);
static_assert(cuda::std::is_same_v<cuda::std::aligned_union<8, int>::type, cuda::std::aligned_union_t<8, int>>);
#endif

int main(int, char**)
{
  return 0;
}
