//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a host device function in tile mode

// <cuda/std/simd>

// [simd.math], frexp

#include <cuda/std/cassert>
#include <cuda/std/simd>
#include <cuda/std/type_traits>

#include "../simd_test_utils.h"
#include "math_test_utils.h"
#include "test_macros.h"

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_wrapper()
{
  using V = simd::vec<T, N>;
  const explicit_math_wrapper<V> x{V(T{4})};
  simd::rebind_t<int, V> exponents;
  static_assert(noexcept(simd::frexp(x, &exponents)));

  check_math_values(simd::frexp(x, &exponents), T{0.5});
  check_math_values(exponents, 3);
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_type()
{
  test_wrapper<T, N>();
  using Vec    = simd::basic_vec<T, simd::fixed_size<N>>;
  using IntVec = simd::rebind_t<int, Vec>;
  Vec vec(positive_math_values<T>{});

  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::frexp(vec, cuda::std::declval<IntVec*>())), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::frexp(vec, cuda::std::declval<IntVec*>())), Vec>);
  static_assert(noexcept(cuda::std::simd::frexp(vec, cuda::std::declval<IntVec*>())));

  IntVec exponents;
  Vec frexp_result = cuda::std::simd::frexp(vec, &exponents);
  for (int i = 0; i < N; ++i)
  {
    int exponent = 0;
    assert(frexp_result[i] == cuda::std::frexp(vec[i], &exponent));
    assert(exponents[i] == exponent);
  }
}

DEFINE_SIMD_MATH_FLOATING_TEST()
DEFINE_SIMD_MATH_FLOATING_TEST_RUNTIME()

int main(int, char**)
{
  assert(test());
  assert(test_runtime());
  return 0;
}
