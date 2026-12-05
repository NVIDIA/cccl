//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// [numeric.clmul], widening_clmul

#include <cuda/std/cassert>
#include <cuda/std/limits>
#include <cuda/std/numeric>
#include <cuda/std/type_traits>

#include "test_macros.h"

struct widening_clmul_function
{
  template <class T, class U>
  TEST_FUNC auto operator()(T x, U y) const -> decltype(cuda::std::widening_clmul(x, y));
};

static_assert(!cuda::std::is_invocable_v<widening_clmul_function, bool, bool>);
static_assert(!cuda::std::is_invocable_v<widening_clmul_function, int, int>);
static_assert(!cuda::std::is_invocable_v<widening_clmul_function, char, char>);
static_assert(!cuda::std::is_invocable_v<widening_clmul_function, char16_t, char16_t>);
static_assert(!cuda::std::is_invocable_v<widening_clmul_function, float, float>);
static_assert(!cuda::std::is_invocable_v<widening_clmul_function, unsigned, unsigned long>);

template <class T>
TEST_FUNC constexpr void check_product(T x, T y, T high, T low)
{
  if (!cuda::std::__cccl_default_is_constant_evaluated())
  {
    DoNotOptimize(x);
    DoNotOptimize(y);
  }
  const auto product = cuda::std::widening_clmul(x, y);
  assert(product.high() == high);
  assert(product.low() == low);
}

template <class T>
TEST_FUNC constexpr void test()
{
  static_assert(cuda::std::is_same_v<decltype(cuda::std::widening_clmul(T{}, T{})), cuda::std::wide_result<T>>);
  static_assert(noexcept(cuda::std::widening_clmul(T{}, T{})));

  constexpr T ones        = cuda::std::numeric_limits<T>::max();
  constexpr T highest_bit = T{1} << (cuda::std::numeric_limits<T>::digits - 1);
  constexpr T middle_bit  = T{1} << (cuda::std::numeric_limits<T>::digits / 2);
  constexpr T alternating = ones / 3; // 0101...0101

  check_product<T>(0, ones, 0, 0);
  check_product<T>(ones, 1, 0, ones);
  check_product<T>(0b1011, 0b1101, 0, 0b1111111);
  check_product<T>(highest_bit, 2, 1, 0);
  check_product<T>(highest_bit, highest_bit, highest_bit >> 1, 0);
  check_product<T>(3, ones, 1, 1);
  check_product<T>(ones, ones, alternating, alternating);

  // Isolate each cross product, with nonzero bits in both halves of the result.
  check_product<T>(highest_bit | middle_bit, 3, 1, highest_bit | (middle_bit * 3));
  check_product<T>(3, highest_bit | middle_bit, 1, highest_bit | (middle_bit * 3));
  check_product<T>(middle_bit, middle_bit, 1, 0);

  // Cross terms from the two half-width limbs cancel on both sides of the word boundary.
  check_product<T>(highest_bit | middle_bit | 3, (middle_bit << 1) | 5, middle_bit, highest_bit | (middle_bit * 3) | 15);
}

TEST_FUNC constexpr bool test()
{
  test<unsigned char>();
  test<unsigned short>();
  test<unsigned int>();
  test<unsigned long>();
  test<unsigned long long>();
#if _CCCL_HAS_INT128()
  test<__uint128_t>();
#endif // _CCCL_HAS_INT128()

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
