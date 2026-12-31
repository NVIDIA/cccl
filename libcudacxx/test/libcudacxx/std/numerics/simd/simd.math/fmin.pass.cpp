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

// [simd.math], fmin

#include <cuda/std/cassert>
#include <cuda/std/simd>
#include <cuda/std/type_traits>

#include "../simd_test_utils.h"
#include "math_test_utils.h"
#include "test_macros.h"

template <int N>
TEST_HOST_DEVICE_FUNC void test_mixed_arguments()
{
  using F = simd::vec<float, N>;
  using D = simd::vec<double, N>;
  const F x(4.0f);
  const D y(2.0);
  const D minimum = simd::fmin(x, y);
  check_math_values(minimum, 2.0);
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_non_scalar()
{
  using Vec = simd::basic_vec<T, simd::fixed_size<N>>;
  const Vec lhs(positive_math_values<T>{});
  const Vec rhs(T{0.5});

  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::fmin(lhs, rhs)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::fmin(lhs, rhs)), Vec>);
  static_assert(noexcept(cuda::std::simd::fmin(lhs, rhs)));

  const Vec fmin_result = cuda::std::simd::fmin(lhs, rhs);
  for (int i = 0; i < N; ++i)
  {
    assert(fmin_result[i] == cuda::std::fmin(lhs[i], rhs[i]));
  }

  for (const auto& [x, y] : min_max_inputs<T>())
  {
    check_min_max_values(simd::fmin(Vec{x}, Vec{y}), cuda::std::fmin(x, y));
  }
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_scalar()
{
  using Vec = simd::basic_vec<T, simd::fixed_size<N>>;
  const Vec lhs(positive_math_values<T>{});
  const Vec rhs(math_values<T>{});
  T scalar{0.5};

  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::fmin(lhs, scalar)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::fmin(scalar, rhs)), Vec>);
  static_assert(noexcept(cuda::std::simd::fmin(lhs, scalar)));
  static_assert(noexcept(cuda::std::simd::fmin(scalar, rhs)));

  const Vec fmin_vec_scalar = cuda::std::simd::fmin(lhs, scalar);
  const Vec fmin_scalar_vec = cuda::std::simd::fmin(scalar, rhs);
  for (int i = 0; i < N; ++i)
  {
    assert(fmin_vec_scalar[i] == cuda::std::fmin(lhs[i], scalar));
    assert(fmin_scalar_vec[i] == cuda::std::fmin(scalar, rhs[i]));
  }
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_type()
{
  test_mixed_arguments<N>();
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
