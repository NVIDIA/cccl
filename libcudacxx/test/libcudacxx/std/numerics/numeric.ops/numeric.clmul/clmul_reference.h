//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef LIBCUDACXX_TEST_STD_NUMERICS_NUMERIC_CLMUL_REFERENCE_H
#define LIBCUDACXX_TEST_STD_NUMERICS_NUMERIC_CLMUL_REFERENCE_H

#include <cuda/std/limits>
#include <cuda/std/numeric>

#include "test_macros.h"

template <class T>
TEST_FUNC constexpr cuda::std::wide_result<T> clmul_reference(T x, T y)
{
  constexpr int bits = cuda::std::numeric_limits<T>::digits;
  T low              = (y & 1) != 0 ? x : T{0};
  T high             = 0;
  for (int shift = 1; shift < bits; ++shift)
  {
    if (((y >> shift) & 1) != 0)
    {
      low ^= static_cast<T>(x << shift);
      high ^= static_cast<T>(x >> (bits - shift));
    }
  }
  return {high, low};
}

#endif // LIBCUDACXX_TEST_STD_NUMERICS_NUMERIC_CLMUL_REFERENCE_H
