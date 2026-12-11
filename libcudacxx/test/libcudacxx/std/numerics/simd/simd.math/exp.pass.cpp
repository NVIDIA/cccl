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

// [simd.math], exponential functions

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
  static_assert(noexcept(simd::exp(x)));

  check_math_values(simd::exp(x), static_cast<T>(cuda::std::exp(T{4})));
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_type()
{
  test_wrapper<T, N>();
  using Vec = simd::basic_vec<T, simd::fixed_size<N>>;
  Vec vec(positive_math_values<T>{});

  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::exp(vec)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::exp2(vec)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::expm1(vec)), Vec>);

  static_assert(cuda::std::is_same_v<decltype(cuda::std::exp(vec)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::exp2(vec)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::expm1(vec)), Vec>);

  static_assert(noexcept(cuda::std::simd::exp(vec)));
  static_assert(noexcept(cuda::std::simd::exp2(vec)));
  static_assert(noexcept(cuda::std::simd::expm1(vec)));

  Vec exp_result   = cuda::std::simd::exp(vec);
  Vec exp2_result  = cuda::std::simd::exp2(vec);
  Vec expm1_result = cuda::std::simd::expm1(vec);
  T tolerance      = T{1e-5};
  for (int i = 0; i < N; ++i)
  {
    assert(almost_equal(exp_result[i], cuda::std::exp(vec[i]), tolerance));
    assert(almost_equal(exp2_result[i], cuda::std::exp2(vec[i]), tolerance));
    assert(almost_equal(expm1_result[i], cuda::std::expm1(vec[i]), tolerance));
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
