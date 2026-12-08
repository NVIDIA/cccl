//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/version>

// Use a three-digit minor version to distinguish this encoding from the compiler encoding.
#define TEST_ENCODE_VERSION(_MAJOR, _MINOR) (((_MAJOR) * 1000) + (_MINOR))
#define TEST_PRESENT(_QUERY, ...)           _QUERY(TEST_ENCODE_VERSION, 1, 234, __VA_ARGS__)
#define TEST_ABSENT(...)                    0

#if !_CCCL_VERSION_COMPARE(TEST_PRESENT, <, 2, 0) || _CCCL_VERSION_COMPARE(TEST_ABSENT, !=, 0)
#  error "Incorrect product version comparison"
#endif

int main(int, char**)
{
  static_assert(_CCCL_VERSION_COMPARE(TEST_PRESENT));
  static_assert(_CCCL_VERSION_COMPARE(TEST_PRESENT, ==, 1));
  static_assert(!_CCCL_VERSION_COMPARE(TEST_PRESENT, >, 1));
  static_assert(_CCCL_VERSION_COMPARE(TEST_PRESENT, ==, 1, 234));
  static_assert(_CCCL_VERSION_COMPARE(TEST_PRESENT, >, 1, 233));

  static_assert(!_CCCL_VERSION_COMPARE(TEST_ABSENT));
  static_assert(!_CCCL_VERSION_COMPARE(TEST_ABSENT, <, 2));
  static_assert(!_CCCL_VERSION_COMPARE(TEST_ABSENT, !=, 1, 234));
  return 0;
}
