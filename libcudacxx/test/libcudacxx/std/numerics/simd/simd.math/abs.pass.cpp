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

// [simd.math], abs, fabs

#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/simd>
#include <cuda/std/type_traits>

#include "../simd_test_utils.h"
#include "math_test_utils.h"
#include "test_macros.h"

template <typename T>
struct signed_values
{
  template <typename I>
  TEST_HOST_DEVICE_FUNC constexpr T operator()(I i) const noexcept
  {
    return static_cast<T>(static_cast<int>(i) - 2);
  }
};

// floating point types
template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_wrapper()
{
  using V = simd::vec<T, N>;
  const explicit_math_wrapper<V> x{V(T{4})};
  static_assert(cuda::std::is_same_v<decltype(simd::abs(x)), V>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::abs(x)), V>);
  static_assert(noexcept(simd::abs(x)));
  static_assert(noexcept(simd::fabs(x)));
  static_assert(noexcept(cuda::std::abs(x)));

  check_math_values(simd::abs(x), T{4});
  check_math_values(simd::fabs(x), T{4});
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_type()
{
  test_wrapper<T, N>();
  using Vec = simd::basic_vec<T, simd::fixed_size<N>>;
  Vec vec(math_values<T>{});

  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::abs(vec)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::fabs(vec)), Vec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::abs(vec)), Vec>);

  static_assert(noexcept(cuda::std::simd::abs(vec)));
  static_assert(noexcept(cuda::std::simd::fabs(vec)));

  Vec abs_result  = cuda::std::simd::abs(vec);
  Vec fabs_result = cuda::std::simd::fabs(vec);
  for (int i = 0; i < N; ++i)
  {
    assert(abs_result[i] == cuda::std::abs(vec[i]));
    assert(fabs_result[i] == cuda::std::fabs(vec[i]));
  }
}

template <typename V, typename = void>
inline constexpr bool has_simd_fabs = false;

template <typename V>
inline constexpr bool has_simd_fabs<V, cuda::std::void_t<decltype(cuda::std::simd::fabs(cuda::std::declval<V>()))>> =
  true;

template <typename T, int N>
TEST_HOST_DEVICE_FUNC constexpr bool test_signed_integral_type()
{
  using Vec = simd::basic_vec<T, simd::fixed_size<N>>;
  Vec vec(signed_values<T>{});

  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::abs(vec)), Vec>);
  static_assert(noexcept(cuda::std::simd::abs(vec)));
  static_assert(!has_simd_fabs<Vec>); // check that fabs is not supported for signed integral types

  Vec result = cuda::std::simd::abs(vec);
  for (int i = 0; i < N; ++i)
  {
    assert(result[i] == (vec[i] < 0 ? -vec[i] : vec[i]));
  }
  return true;
}

TEST_HOST_DEVICE_FUNC void test_signed_integral()
{
  test_signed_integral_type<int8_t, 1>();
  test_signed_integral_type<int8_t, 2>();
  test_signed_integral_type<int8_t, 3>();
  test_signed_integral_type<int8_t, 4>();
  test_signed_integral_type<int8_t, 5>();
  test_signed_integral_type<int16_t, 4>();
  test_signed_integral_type<int32_t, 4>();
  test_signed_integral_type<int64_t, 4>();
#if _CCCL_HAS_INT128()
  test_signed_integral_type<__int128_t, 4>();
#endif // _CCCL_HAS_INT128()
}

DEFINE_SIMD_MATH_FLOATING_TEST()
DEFINE_SIMD_MATH_FLOATING_TEST_RUNTIME()

int main(int, char**)
{
  test_wrapper<float, 1>();
  test_wrapper<float, 3>();
  test_wrapper<double, 1>();
  test_wrapper<double, 3>();
  assert(test());
  assert(test_runtime());
  static_assert(test_signed_integral_type<int8_t, 5>());
  test_signed_integral();
  return 0;
}
