//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: fast-math
// --use_fast_math flushes subnormal float results to zero on device

// template <class T>
//   constexpr T __constexpr_scalbn(T x, int exp) noexcept;

#include <cuda/std/cassert>
#include <cuda/std/climits>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "test_macros.h"

template <class T>
TEST_FUNC constexpr bool is_zero(T val, bool negative)
{
#if !_CCCL_HAS_CONSTEXPR_BIT_CAST()
  // signbit needs a constexpr bit_cast, so only the value can be checked in a constant expression
  if (TEST_IS_CONSTANT_EVALUATED())
  {
    return val == T(0);
  }
#endif // !_CCCL_HAS_CONSTEXPR_BIT_CAST()
  return val == T(0) && cuda::std::signbit(val) == negative;
}

template <class T>
TEST_FUNC constexpr bool test_finite()
{
  using limits = cuda::std::numeric_limits<T>;

  static_assert(cuda::std::is_same_v<decltype(cuda::std::__constexpr_scalbn(T{}, int{})), T>);
  static_assert(noexcept(cuda::std::__constexpr_scalbn(T{}, int{})));

  // exponents of the smallest subnormal, the smallest normal and the largest power of two
  constexpr int exp_denorm = limits::min_exponent - limits::digits;
  constexpr int exp_min    = limits::min_exponent - 1;
  constexpr int exp_max    = limits::max_exponent - 1;

  { // results that are exact
    assert(cuda::std::__constexpr_scalbn(T(1), 0) == T(1));
    assert(cuda::std::__constexpr_scalbn(T(1), 3) == T(8));
    assert(cuda::std::__constexpr_scalbn(T(-3), -1) == T(-1.5));
    assert(cuda::std::__constexpr_scalbn(T(1), exp_min) == limits::min());
    assert(cuda::std::__constexpr_scalbn(T(1), exp_denorm) == limits::denorm_min());
    assert(cuda::std::__constexpr_scalbn(limits::max(), -exp_max) == T(2) - limits::epsilon());
    assert(cuda::std::__constexpr_scalbn(T(2) - limits::epsilon(), exp_max) == limits::max());
  }

  { // exponents that are larger than the exponent range of the type
    assert(cuda::std::__constexpr_scalbn(limits::denorm_min(), exp_max - exp_denorm) * (T(2) - limits::epsilon())
           == limits::max());
    assert(cuda::std::__constexpr_scalbn(-limits::max(), exp_min - exp_max)
           == (limits::epsilon() - T(2)) * limits::min());
    assert(cuda::std::__constexpr_scalbn(limits::min(), -2 * exp_min) * limits::min() == T(1));
  }

  { // results that are rounded exactly once
    // (1 - epsilon / 2) * denorm_min
    assert(cuda::std::__constexpr_scalbn(limits::max(), exp_denorm - exp_max - 1) == limits::denorm_min());
    // 0.625 * denorm_min, which becomes zero if 1.25 * denorm_min is rounded first
    assert(cuda::std::__constexpr_scalbn(T(5), exp_denorm - 3) == limits::denorm_min());
    assert(cuda::std::__constexpr_scalbn(T(-5), exp_denorm - 3) == -limits::denorm_min());
    // 1.5 * denorm_min and 2.5 * denorm_min are ties, which are rounded to even
    assert(cuda::std::__constexpr_scalbn(T(3), exp_denorm - 1) == T(2) * limits::denorm_min());
    assert(cuda::std::__constexpr_scalbn(T(5), exp_denorm - 1) == T(2) * limits::denorm_min());
  }

  { // zero keeps its sign, whatever the exponent
    assert(is_zero(cuda::std::__constexpr_scalbn(T(0), 5), false));
    assert(is_zero(cuda::std::__constexpr_scalbn(-T(0), -5), true));
    assert(is_zero(cuda::std::__constexpr_scalbn(T(0), INT_MAX), false));
    assert(is_zero(cuda::std::__constexpr_scalbn(-T(0), INT_MIN), true));
  }

  { // infinity and NaN
    assert(cuda::std::__constexpr_scalbn(limits::infinity(), 5) == limits::infinity());
    assert(cuda::std::__constexpr_scalbn(limits::infinity(), INT_MIN) == limits::infinity());
    assert(cuda::std::__constexpr_scalbn(-limits::infinity(), INT_MAX) == -limits::infinity());
    assert(cuda::std::isnan(cuda::std::__constexpr_scalbn(limits::quiet_NaN(), 5)));
    assert(cuda::std::isnan(cuda::std::__constexpr_scalbn(limits::quiet_NaN(), INT_MIN)));
  }

  return true;
}

// gcc does not accept an overflow and nvcc does not accept an underflow to zero in a constant expression
template <class T>
TEST_FUNC void test_out_of_range()
{
  using limits = cuda::std::numeric_limits<T>;

  constexpr int exp_denorm = limits::min_exponent - limits::digits;
  constexpr int exp_max    = limits::max_exponent - 1;

  { // overflow
    assert(cuda::std::__constexpr_scalbn(T(1), exp_max + 1) == limits::infinity());
    assert(cuda::std::__constexpr_scalbn(limits::max(), 1) == limits::infinity());
    assert(cuda::std::__constexpr_scalbn(-limits::max(), 1) == -limits::infinity());
    assert(cuda::std::__constexpr_scalbn(limits::denorm_min(), exp_max - exp_denorm + 1) == limits::infinity());
    assert(cuda::std::__constexpr_scalbn(limits::denorm_min(), INT_MAX) == limits::infinity());
    assert(cuda::std::__constexpr_scalbn(-limits::denorm_min(), INT_MAX) == -limits::infinity());
  }

  { // underflow
    // (0.5 - epsilon / 4) * denorm_min
    assert(is_zero(cuda::std::__constexpr_scalbn(limits::max(), exp_denorm - exp_max - 2), false));
    assert(is_zero(cuda::std::__constexpr_scalbn(limits::denorm_min(), -1), false));
    assert(is_zero(cuda::std::__constexpr_scalbn(-limits::denorm_min(), -2), true));
    assert(is_zero(cuda::std::__constexpr_scalbn(limits::max(), INT_MIN), false));
    assert(is_zero(cuda::std::__constexpr_scalbn(-limits::max(), INT_MIN), true));
  }
}

TEST_FUNC constexpr bool test()
{
  test_finite<float>();
  test_finite<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test_finite<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()

  return true;
}

int main(int, char**)
{
  test();
  test_out_of_range<float>();
  test_out_of_range<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test_out_of_range<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS()
  static_assert(test());
#endif // _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS()

  return 0;
}
