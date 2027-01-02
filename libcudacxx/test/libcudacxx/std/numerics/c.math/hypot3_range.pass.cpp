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

// The three argument hypot neither overflows nor underflows when the result is representable.

#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>

#include "test_macros.h"

template <class T>
TEST_FUNC void test()
{
  using lim                   = cuda::std::numeric_limits<T>;
  constexpr int half_exponent = lim::max_exponent / 2;

  // Just below the overflow threshold the sum of three squares used to overflow
  constexpr T big = cuda::std::ldexp(T(0.75), half_exponent);
  assert(cuda::std::hypot(big, T(0), T(0)) == big);
  assert(cuda::std::isfinite(cuda::std::hypot(big, big, big)));
  assert(cuda::std::isfinite(cuda::std::hypot(big, -big, T(0))));
  assert(cuda::std::hypot(T(3) * big / T(4), T(0), big) == T(1.25) * big);
  const T k = big / T(6); // 2k, 3k, 6k form a triangle with hypotenuse 7k
  assert(cuda::std::hypot(T(2) * k, T(3) * k, T(6) * k) == T(7) * k);

  // Just above the underflow threshold the squares used to be subnormal
  constexpr T small = cuda::std::ldexp(T(1.5), -half_exponent);
  assert(cuda::std::hypot(small, T(0), T(0)) == small);
  assert(cuda::std::hypot(T(3) * small, T(4) * small, T(0)) == T(5) * small);

  // Subnormal arguments used to underflow to zero
  const T tiny = lim::denorm_min();
  assert(cuda::std::hypot(tiny, T(0), T(0)) == tiny);
  assert(cuda::std::hypot(T(0), -tiny, T(0)) == tiny);
  assert(cuda::std::hypot(T(3) * tiny, T(0), T(4) * tiny) == T(5) * tiny);
  assert(cuda::std::hypot(lim::min(), T(0), T(0)) == lim::min());

  // An infinity gives +inf even if another argument is NaN
  const T inf = lim::infinity();
  const T nan = lim::quiet_NaN();
  assert(cuda::std::hypot(inf, nan, T(1)) == inf);
  assert(cuda::std::hypot(nan, T(1), -inf) == inf);
  assert(cuda::std::hypot(T(1), -inf, nan) == inf);
  assert(cuda::std::isnan(cuda::std::hypot(nan, T(1), T(2))));

  // The largest values still work
  assert(cuda::std::hypot(lim::max(), T(0), T(0)) == lim::max());
  assert(cuda::std::isinf(cuda::std::hypot(lim::max(), lim::max(), T(0))));
}

int main(int, char**)
{
  test<float>();
  test<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()
  return 0;
}
