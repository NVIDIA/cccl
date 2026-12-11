//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_OPTIONS_HOST: -fext-numeric-literals
// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_GCC_HAS_EXTENDED_NUMERIC_LITERALS

// <cmath>

// constexpr float lerp(float a, float b, float t) noexcept;
// constexpr double lerp(double a, double b, double t) noexcept;
// constexpr long double lerp(long double a, long double b, long double t) noexcept;
// constexpr __float128 lerp(__float128 a, __float128 b, __float128 t) noexcept; // extension

#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "cuda_fp_types.h"
#include "fp_compare.h"
#include "test_macros.h"

template <typename T>
TEST_FUNC constexpr bool constexpr_test()
{
  constexpr T maxV = cuda::std::numeric_limits<T>::max();
  constexpr T inf  = cuda::std::numeric_limits<T>::infinity();
  // The distance between maxV and its predecessor
  constexpr T ulp = maxV / (T(2) / cuda::std::numeric_limits<T>::epsilon() - T(1));
  return cuda::std::lerp(T(0.0), T(12), T(0.0)) == T(0.0) && cuda::std::lerp(T(12), T(0.0), T(0.5)) == T(6)
      && cuda::std::lerp(T(0.0), T(12), T(2)) == T(24) && cuda::std::lerp(T(0.0), T(12), inf) == inf
      && cuda::std::lerp(T(12), T(0.0), inf) == -inf && cuda::std::lerp(T(12), T(24), -inf) == -inf
      && cuda::std::lerp(-maxV, maxV, T(0.0)) == -maxV && cuda::std::lerp(-maxV, maxV, T(0.5)) == T(0.0)
      && cuda::std::lerp(-maxV, maxV, T(1)) == maxV && cuda::std::lerp(maxV, -maxV, inf) == -inf
      && cuda::std::lerp(T(1.5) * ulp, maxV, T(1)) == maxV && cuda::std::lerp(T(-1.5) * ulp, -maxV, T(1)) == -maxV;
}

template <typename T>
TEST_FUNC void test()
{
  static_assert(cuda::std::is_same_v<T, decltype(cuda::std::lerp(T(), T(), T()))>);
  static_assert(noexcept(cuda::std::lerp(T(), T(), T())));

  const T maxV = cuda::std::numeric_limits<T>::max();
  const T inf  = cuda::std::numeric_limits<T>::infinity();
  const T nan  = cuda::std::numeric_limits<T>::quiet_NaN();

  //  Things that can be compared exactly
  assert((cuda::std::lerp(T(0.0), T(12), T(0.0)) == T(0.0)));
  assert((cuda::std::lerp(T(0.0), T(12), T(1)) == T(12)));
  assert((cuda::std::lerp(T(12), T(0.0), T(0.0)) == T(12)));
  assert((cuda::std::lerp(T(12), T(0.0), T(1)) == T(0.0)));

  assert((cuda::std::lerp(T(0.0), T(12), T(0.5)) == T(6)));
  assert((cuda::std::lerp(T(12), T(0.0), T(0.5)) == T(6)));
  assert((cuda::std::lerp(T(0.0), T(12), T(2)) == T(24)));
  assert((cuda::std::lerp(T(12), T(0.0), T(2)) == T(-12)));

  assert((cuda::std::lerp(maxV, maxV / T(10), T(0.0)) == maxV));
  assert((cuda::std::lerp(maxV / T(10), maxV, T(1)) == maxV));

  // The difference of the endpoints overflows
  assert(cuda::std::lerp(-maxV, maxV, T(0.0)) == -maxV);
  assert(cuda::std::lerp(-maxV, maxV, T(0.5)) == T(0.0));
  assert(cuda::std::lerp(-maxV, maxV, T(1)) == maxV);
  assert(cuda::std::lerp(maxV, -maxV, T(1)) == -maxV);

  // The sum `a + (b - a)` overflows, because the difference and the sum are both rounded away from zero
  const T ulp = maxV / (T(2) / cuda::std::numeric_limits<T>::epsilon() - T(1));
  assert(cuda::std::lerp(T(1.5) * ulp, maxV, T(1)) == maxV);
  assert(cuda::std::lerp(T(-1.5) * ulp, -maxV, T(1)) == -maxV);

  assert(cuda::std::lerp(T(0.0), T(0.0), T(23)) == T(0.0));
  assert(cuda::std::lerp(T(2.3), T(2.3), T(23)) == T(2.3));

  // An infinite weight gives the infinity in the direction from a to b, also if one of them is zero
  assert(cuda::std::lerp(T(0.0), T(12), inf) == inf);
  assert(cuda::std::lerp(T(0.0), T(12), -inf) == -inf);
  assert(cuda::std::lerp(T(12), T(0.0), inf) == -inf);
  assert(cuda::std::lerp(T(12), T(0.0), -inf) == inf);
  assert(cuda::std::lerp(T(0.0), T(-12), inf) == -inf);
  assert(cuda::std::lerp(T(-12), T(0.0), inf) == inf);
  assert(cuda::std::lerp(T(-0.0), T(12), inf) == inf);
  assert(cuda::std::lerp(T(12), T(-0.0), inf) == -inf);
  assert(cuda::std::lerp(T(-12), T(12), inf) == inf);
  assert(cuda::std::lerp(T(-12), T(12), -inf) == -inf);
  assert(cuda::std::lerp(T(12), T(-12), inf) == -inf);
  assert(cuda::std::lerp(-maxV, maxV, inf) == inf);
  assert(cuda::std::lerp(T(12), T(24), inf) == inf);
  assert(cuda::std::lerp(T(12), T(24), -inf) == -inf);
  assert(cuda::std::lerp(T(24), T(12), inf) == -inf);
  assert(cuda::std::lerp(T(-12), T(-24), inf) == -inf);

  // An infinite weight gives NaN if the endpoints are equal
  assert(cuda::std::isnan(cuda::std::lerp(T(0.0), T(0.0), inf)));
  assert(cuda::std::isnan(cuda::std::lerp(T(0.0), T(0.0), -inf)));
  assert(cuda::std::isnan(cuda::std::lerp(T(-0.0), T(0.0), inf)));
  assert(cuda::std::isnan(cuda::std::lerp(T(2.3), T(2.3), inf)));
  assert(cuda::std::isnan(cuda::std::lerp(T(2.3), T(2.3), -inf)));
  assert(cuda::std::isnan(cuda::std::lerp(T(-2.3), T(-2.3), inf)));

  // A NaN weight gives NaN
  assert(cuda::std::isnan(cuda::std::lerp(T(0.0), T(12), nan)));
  assert(cuda::std::isnan(cuda::std::lerp(T(12), T(24), nan)));
  assert(cuda::std::isnan(cuda::std::lerp(T(24), T(12), nan)));
  assert(cuda::std::isnan(cuda::std::lerp(T(-12), T(12), nan)));
  assert(cuda::std::isnan(cuda::std::lerp(-maxV, maxV, nan)));
  assert(cuda::std::isnan(cuda::std::lerp(T(2.3), T(2.3), nan)));
}

int main(int, char**)
{
  test<float>();
  test<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _LIBCUDACXX_HAS_NVFP16()
  test<__half>();
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test<__nv_bfloat16>();
#endif // _LIBCUDACXX_HAS_NVBF16()
#if _CCCL_HAS_FLOAT128()
  test<__float128>();
#endif // _CCCL_HAS_FLOAT128()

  static_assert(constexpr_test<float>());
  static_assert(constexpr_test<double>());
#if _CCCL_HAS_FLOAT128()
  static_assert(constexpr_test<__float128>());
#endif // _CCCL_HAS_FLOAT128()

  return 0;
}
