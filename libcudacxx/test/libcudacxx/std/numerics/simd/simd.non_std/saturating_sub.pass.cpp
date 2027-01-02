//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/simd>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/limits>
#include <cuda/std/numeric>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

namespace simd = cuda::std::simd;

template <class T, int N>
using vec = simd::basic_vec<T, simd::fixed_size<N>>;

template <class V, class = void>
inline constexpr bool has_saturation_sub = false;

template <class V>
inline constexpr bool has_saturation_sub<
  V,
  cuda::std::void_t<decltype(cuda::simd::saturating_sub(cuda::std::declval<V>(), cuda::std::declval<V>()))>> = true;

template <class T, int N>
TEST_FUNC constexpr void test_size()
{
  using V              = vec<T, N>;
  constexpr T lo       = cuda::std::numeric_limits<T>::min();
  constexpr T hi       = cuda::std::numeric_limits<T>::max();
  constexpr T values[] = {lo, static_cast<T>(lo + 1), static_cast<T>(-1), T{0}, T{1}, static_cast<T>(hi - 1), hi};
  constexpr int count  = sizeof(values) / sizeof(T);

  static_assert(noexcept(cuda::simd::saturating_sub(V{}, V{})));
  static_assert(cuda::std::is_same_v<decltype(cuda::simd::saturating_sub(V{}, V{})), V>);

  for (int i = 0; i < count; ++i)
  {
    cuda::std::array<T, N> array_lhs{};
    for (int lane = 0; lane < N; ++lane)
    {
      array_lhs[lane] = values[(i + lane) % count];
    }
    V lhs{array_lhs};
    for (int j = 0; j < count; ++j)
    {
      cuda::std::array<T, N> array_rhs{};
      for (int lane = 0; lane < N; ++lane)
      {
        array_rhs[lane] = values[(j + lane) % count];
      }
      V rhs{array_rhs};
      auto diff = cuda::simd::saturating_sub(lhs, rhs);
      for (int lane = 0; lane < N; ++lane)
      {
        assert(diff[lane] == cuda::std::saturating_sub(array_lhs[lane], b[lane]));
      }
    }
  }
}

TEST_FUNC constexpr bool test()
{
  static_assert(!has_saturation_sub<vec<float, 4>>);

  test_size<signed char, 1>();
  test_size<unsigned char, 2>();
  test_size<signed char, 4>();
  test_size<unsigned char, 5>();
  test_size<short, 1>();
  test_size<short, 2>();
  test_size<short, 3>();
  test_size<unsigned short, 3>();
  test_size<int, 1>();
  test_size<unsigned long long, 2>();
  test_size<long long, 3>();
#if _CCCL_HAS_INT128()
  test_size<__int128_t, 1>();
  test_size<__uint128_t, 1>();
#endif // _CCCL_HAS_INT128()

  return true;
}

int main(int, char**)
{
  assert(test()); // NOLINT(misc-static-assert)
  static_assert(test());
  return 0;
}
