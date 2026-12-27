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

// <cuda/simd>

#include <cuda/simd>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/complex>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

template <typename V, typename... Init>
using sum_abs_diff_result =
  decltype(cuda::simd::sum_abs_diff(cuda::std::declval<V>(), cuda::std::declval<V>(), cuda::std::declval<Init>()...));

template <typename, typename...>
inline constexpr bool has_sum_abs_diff_impl = false;

template <typename V, typename... Init>
inline constexpr bool has_sum_abs_diff_impl<cuda::std::void_t<sum_abs_diff_result<V, Init...>>, V, Init...> = true;

template <typename V, typename... Init>
inline constexpr bool has_sum_abs_diff = has_sum_abs_diff_impl<void, V, Init...>;

TEST_HOST_DEVICE_FUNC constexpr void test_participation()
{
  static_assert(!has_sum_abs_diff<cuda::std::simd::vec<char, 4>>);
  static_assert(!has_sum_abs_diff<cuda::std::simd::vec<char16_t, 4>>);
  static_assert(!has_sum_abs_diff<cuda::std::simd::vec<float, 4>>);

  using int_vec = cuda::std::simd::vec<int, 4>;
  static_assert(cuda::std::is_same_v<sum_abs_diff_result<int_vec, int>, int>);
  static_assert(!has_sum_abs_diff<int_vec, bool>);
  static_assert(!has_sum_abs_diff<int_vec, char>);
  static_assert(!has_sum_abs_diff<int_vec, float>);
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC constexpr void test_size()
{
  using V        = cuda::std::simd::vec<T, N>;
  constexpr T lo = cuda::std::numeric_limits<T>::min();
  constexpr T hi = cuda::std::numeric_limits<T>::max();

  cuda::std::array<T, N> a{};
  cuda::std::array<T, N> b{};
  unsigned expected{};
  for (int i = 0; i < N; ++i)
  {
    a[i]        = i % 2 == 0 ? lo : hi;
    b[i]        = i % 3 == 0 ? hi : T{1};
    const int d = static_cast<int>(a[i]) - static_cast<int>(b[i]);
    expected += static_cast<unsigned>(d < 0 ? -d : d);
  }
  const V lhs(a);
  const V rhs(b);

  static_assert(cuda::std::is_same_v<decltype(cuda::simd::sum_abs_diff(lhs, rhs)), unsigned>);
  static_assert(noexcept(cuda::simd::sum_abs_diff(lhs, rhs)));

  assert(cuda::simd::sum_abs_diff(lhs, rhs) == expected);
  assert(cuda::simd::sum_abs_diff(rhs, lhs) == expected);

  constexpr auto init_32b = cuda::std::numeric_limits<unsigned>::max() - 5u;
  constexpr auto init_64b = (cuda::std::uint64_t{1} << 40) - 1;

  assert(cuda::simd::sum_abs_diff(lhs, rhs, init_32b) == init_32b + expected);
  assert(cuda::simd::sum_abs_diff(lhs, rhs, init_64b) == init_64b + expected);
  assert(cuda::simd::sum_abs_diff(lhs, rhs, -100) == static_cast<int>(expected) - 100);
  assert(cuda::simd::sum_abs_diff(lhs, rhs, int64_t{-20000}) == static_cast<int64_t>(expected) - 20000);

  constexpr auto init8 = uint8_t{7};
  static_assert(cuda::std::is_same_v<sum_abs_diff_result<V, uint8_t>, uint8_t>);
  assert(cuda::simd::sum_abs_diff(lhs, rhs, init8) == static_cast<uint8_t>(init8 + expected));
  assert(cuda::simd::sum_abs_diff(lhs, lhs) == 0);
  assert(cuda::simd::sum_abs_diff(lhs, lhs, init_64b) == init_64b);
}

template <typename T>
TEST_HOST_DEVICE_FUNC constexpr void test_type()
{
  test_size<T, 1>();
  test_size<T, 3>();
  test_size<T, 4>();
  test_size<T, 5>();
}

template <typename T>
TEST_HOST_DEVICE_FUNC constexpr void test_integer_limits()
{
  using V        = cuda::std::simd::vec<T, 2>;
  using U        = cuda::std::make_unsigned_t<decltype(+T{})>;
  constexpr T lo = cuda::std::numeric_limits<T>::lowest();
  constexpr T hi = cuda::std::numeric_limits<T>::max();
  const V lhs{cuda::std::array<T, 2>{lo, hi}};
  const V rhs{cuda::std::array<T, 2>{hi, lo}};
  constexpr U difference = cuda::std::numeric_limits<cuda::std::make_unsigned_t<T>>::max();
  static_assert(cuda::std::is_same_v<decltype(cuda::simd::sum_abs_diff(lhs, rhs)), U>);
  assert(cuda::simd::sum_abs_diff(lhs, rhs) == difference + difference);
}

TEST_HOST_DEVICE_FUNC constexpr void test_accumulator()
{
  using V = cuda::std::simd::vec<int, 2>;
  const V lhs{cuda::std::numeric_limits<int>::lowest()};
  const V rhs{cuda::std::numeric_limits<int>::max()};
  const V zeros{0};
  assert(cuda::simd::sum_abs_diff(zeros, rhs, cuda::std::numeric_limits<int>::lowest())
         == cuda::std::numeric_limits<int>::max() - 1);

  using byte_vec      = cuda::std::simd::vec<int8_t, 1>;
  const auto byte_min = cuda::std::numeric_limits<int8_t>::lowest();
  const auto byte_max = cuda::std::numeric_limits<int8_t>::max();
  assert(cuda::simd::sum_abs_diff(byte_vec{byte_min}, byte_vec{byte_max}, byte_min) == byte_max);

  constexpr auto init = cuda::std::uint64_t{10};
  assert(cuda::simd::sum_abs_diff(lhs, rhs, init)
         == (2 * cuda::std::uint64_t{cuda::std::numeric_limits<unsigned>::max()}) + init);
  assert(cuda::simd::sum_abs_diff(lhs, rhs, uint8_t{7}) == 5);
}

TEST_HOST_DEVICE_FUNC constexpr bool test()
{
  test_participation();
  test_accumulator();

  test_type<signed char>();
  test_type<unsigned char>();
  test_type<short>();
  test_type<unsigned short>();

  test_integer_limits<short>();
  test_integer_limits<unsigned>();
  test_integer_limits<long long>();
#if _CCCL_HAS_INT128()
  test_integer_limits<__int128_t>();
#endif // _CCCL_HAS_INT128()
  return true;
}

int main(int, char**)
{
  static_assert(test());
  assert(test()); // NOLINT(misc-static-assert)
  return 0;
}
