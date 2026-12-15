//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function from a __host__ __device__ __tile__ function is not allowed

// ilogb and logb of subnormal numbers return the exponent of the leading bit, e.g. ilogb(FLT_TRUE_MIN) == -149,
// and logb of numbers below 1 is negative.

#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cfloat>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "test_macros.h"

#if _LIBCUDACXX_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
#  include <cuda_bf16.h>
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class T>
TEST_FUNC constexpr bool check(T x, int expected)
{
  static_assert(cuda::std::is_same_v<decltype(cuda::std::ilogb(x)), int>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::logb(x)), T>);
  assert(cuda::std::ilogb(x) == expected);
  assert(cuda::std::logb(x) == T(expected));
  assert(cuda::std::ilogb(-x) == expected);
  assert(cuda::std::logb(-x) == T(expected));
  return true;
}

TEST_FUNC constexpr bool test_float()
{
  check(FLT_MIN, -126);
  check(FLT_MIN / 2, -127);
  check(cuda::std::numeric_limits<float>::denorm_min(), -149);
  check(3 * cuda::std::numeric_limits<float>::denorm_min(), -148);
  check(0x1.fffffcp-127f, -127);
  check(0.75f, -1);
  check(0x1p-100f, -100);
  return true;
}

TEST_FUNC constexpr bool test_double()
{
  check(DBL_MIN, -1022);
  check(DBL_MIN / 2, -1023);
  check(cuda::std::numeric_limits<double>::denorm_min(), -1074);
  check(0x1p-1030, -1030);
  check(0.75, -1);
  check(0x1p-600, -600);
  return true;
}

template <class T>
TEST_FUNC void test_bits(cuda::std::uint16_t bits, int expected)
{
  const T x = cuda::std::bit_cast<T>(bits);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::ilogb(x)), int>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::logb(x)), T>);
  assert(cuda::std::ilogb(x) == expected);
  assert(cuda::std::logb(x) == T(static_cast<float>(expected)));
}

TEST_FUNC void test()
{
  test_float();
  test_double();
#if _CCCL_HAS_CONSTEXPR_BIT_CAST()
  static_assert(test_float());
  static_assert(test_double());
#endif // _CCCL_HAS_CONSTEXPR_BIT_CAST()
#if _LIBCUDACXX_HAS_NVFP16()
  test_bits<__half>(0x0400, -14); // smallest normal
  test_bits<__half>(0x0200, -15);
  test_bits<__half>(0x0001, -24); // smallest subnormal
  test_bits<__half>(0x8003, -23);
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test_bits<__nv_bfloat16>(0x0080, -126);
  test_bits<__nv_bfloat16>(0x0040, -127);
  test_bits<__nv_bfloat16>(0x0001, -133);
#endif // _LIBCUDACXX_HAS_NVBF16()
}

int main(int, char**)
{
  test();
  return 0;
}
