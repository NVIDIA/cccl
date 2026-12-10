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
// SIMD vectors have host and device constructors.

#include <cuda/std/cassert>
#include <cuda/std/simd>
#include <cuda/std/type_traits>

#include "test_macros.h"

namespace simd = cuda::std::simd;

struct clmul_function
{
  template <typename T, typename U>
  TEST_HOST_DEVICE_FUNC auto operator()(const T& x, const U& y) const -> decltype(simd::clmul(x, y));
};

using Vec = simd::vec<unsigned, 3>;

struct derived_vec : Vec
{};

struct convertible_to_vec
{
  TEST_HOST_DEVICE_FUNC operator Vec() const;
};

static_assert(cuda::std::is_invocable_v<clmul_function, Vec, derived_vec>);
static_assert(cuda::std::is_invocable_v<clmul_function, derived_vec, Vec>);
static_assert(!cuda::std::is_invocable_v<clmul_function, derived_vec, derived_vec>);
static_assert(cuda::std::is_invocable_v<clmul_function, Vec, convertible_to_vec>);
static_assert(cuda::std::is_invocable_v<clmul_function, convertible_to_vec, Vec>);
static_assert(!cuda::std::is_invocable_v<clmul_function, convertible_to_vec, convertible_to_vec>);
static_assert(!cuda::std::is_invocable_v<clmul_function, unsigned, unsigned>);
static_assert(!cuda::std::is_invocable_v<clmul_function, Vec, simd::vec<unsigned, 4>>);
static_assert(!cuda::std::is_invocable_v<clmul_function, simd::vec<int, 3>, simd::vec<int, 3>>);
static_assert(!cuda::std::is_invocable_v<clmul_function, simd::vec<float, 3>, simd::vec<float, 3>>);
static_assert(!cuda::std::is_invocable_v<clmul_function, simd::vec<char16_t, 3>, simd::vec<char16_t, 3>>);
static_assert(!cuda::std::is_invocable_v<clmul_function, simd::vec<unsigned, 0>, unsigned>);

template <typename T, int N>
TEST_HOST_DEVICE_FUNC constexpr void test_type()
{
  using V = simd::vec<T, N>;

  constexpr T x_lanes[]                = {3, 6, 9, 12};
  constexpr T y_lanes[]                = {5, 6, 7, 8};
  constexpr T expected_product[]       = {15, 20, 63, 96};
  constexpr T expected_scalar_vector[] = {27, 18, 21, 56};
  constexpr T expected_vector_scalar[] = {9, 18, 63, 36};

  auto x   = simd::unchecked_load<V>(x_lanes);
  auto y   = simd::unchecked_load<V>(y_lanes);
  T scalar = 7;

  static_assert(cuda::std::is_same_v<decltype(simd::clmul(x, y)), V>);
  static_assert(cuda::std::is_same_v<decltype(simd::clmul(scalar, y)), V>);
  static_assert(cuda::std::is_same_v<decltype(simd::clmul(x, scalar)), V>);
  static_assert(noexcept(simd::clmul(x, y)));
  static_assert(noexcept(simd::clmul(scalar, y)));
  static_assert(noexcept(simd::clmul(x, scalar)));

  if (!cuda::std::__cccl_default_is_constant_evaluated())
  {
    DoNotOptimize(x);
    DoNotOptimize(y);
    DoNotOptimize(scalar);
  }

  const auto product       = cuda::std::clmul(x, y);
  const auto scalar_vector = cuda::std::clmul(scalar, y);
  const auto vector_scalar = cuda::std::clmul(x, scalar);
  for (int i = 0; i < N; ++i)
  {
    assert(product[i] == expected_product[i]);
    assert(scalar_vector[i] == expected_scalar_vector[i]);
    assert(vector_scalar[i] == expected_vector_scalar[i]);
  }
}

TEST_HOST_DEVICE_FUNC constexpr bool test()
{
  test_type<unsigned char, 3>();
  test_type<unsigned, 1>();
  test_type<unsigned, 3>();
  test_type<unsigned long long, 4>();

  constexpr unsigned short narrow_lanes[] = {3, 6, 9};
  constexpr unsigned wide_lanes[]         = {4, 5, 6};
  constexpr unsigned expected[]           = {12, 30, 54};

  simd::vec<unsigned short, 3> narrow(narrow_lanes);
  Vec wide(wide_lanes);

  static_assert(cuda::std::is_same_v<decltype(simd::clmul(narrow, wide)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(simd::clmul(wide, narrow)), Vec>);

  if (!cuda::std::__cccl_default_is_constant_evaluated())
  {
    DoNotOptimize(narrow);
    DoNotOptimize(wide);
  }

  const auto lhs = simd::clmul(narrow, wide);
  const auto rhs = simd::clmul(wide, narrow);
  for (int i = 0; i < 3; ++i)
  {
    assert(lhs[i] == expected[i]);
    assert(rhs[i] == expected[i]);
  }
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
