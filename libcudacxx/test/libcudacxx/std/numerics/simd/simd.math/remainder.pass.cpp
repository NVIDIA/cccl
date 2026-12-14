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

// [simd.math], remainder

#include <cuda/std/cassert>
#include <cuda/std/simd>
#include <cuda/std/type_traits>

#include "../simd_test_utils.h"
#include "test_macros.h"

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_non_scalar()
{
  using Vec = simd::basic_vec<T, simd::fixed_size<N>>;
  Vec lhs(positive_math_values<T>{});
  Vec rhs(T{0.5});

  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::remainder(lhs, rhs)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::remainder(lhs, rhs)), Vec>);
  static_assert(noexcept(cuda::std::simd::remainder(lhs, rhs)));

  Vec remainder_result = cuda::std::simd::remainder(lhs, rhs);
  for (int i = 0; i < N; ++i)
  {
    assert(remainder_result[i] == cuda::std::remainder(lhs[i], rhs[i]));
  }
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_scalar()
{
  using Vec = simd::basic_vec<T, simd::fixed_size<N>>;
  Vec lhs(positive_math_values<T>{});
  Vec rhs(T{0.5});
  T scalar{0.5};

  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::remainder(lhs, scalar)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::remainder(scalar, rhs)), Vec>);
  static_assert(noexcept(cuda::std::simd::remainder(lhs, scalar)));
  static_assert(noexcept(cuda::std::simd::remainder(scalar, rhs)));

  Vec remainder_vs = cuda::std::simd::remainder(lhs, scalar);
  Vec remainder_sv = cuda::std::simd::remainder(scalar, rhs);
  for (int i = 0; i < N; ++i)
  {
    assert(remainder_vs[i] == cuda::std::remainder(lhs[i], scalar));
    assert(remainder_sv[i] == cuda::std::remainder(scalar, rhs[i]));
  }
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_type()
{
  test_non_scalar<T, N>();
  test_scalar<T, N>();
}

DEFINE_SIMD_MATH_FLOATING_TEST()
DEFINE_SIMD_MATH_FLOATING_TEST_RUNTIME()

int main(int, char**)
{
  assert(test());
  assert(test_runtime());
  return 0;
}
