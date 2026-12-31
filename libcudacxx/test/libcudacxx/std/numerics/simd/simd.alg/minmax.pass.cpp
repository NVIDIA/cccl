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

// [simd.alg], algorithms
//
// template<class T, class Abi> constexpr pair<basic_vec<T, Abi>, basic_vec<T, Abi>>
// minmax(const basic_vec<T, Abi>& a, const basic_vec<T, Abi>& b) noexcept;

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/limits>
#include <cuda/std/simd>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../simd_test_utils.h"
#include "test_macros.h"

template <typename T, int N>
TEST_HOST_DEVICE_FUNC constexpr void test_limits()
{
  using Vec  = simd::vec<T, N>;
  const T lo = cuda::std::numeric_limits<T>::lowest();
  const T hi = cuda::std::numeric_limits<T>::max();
  cuda::std::array<T, N> a{};
  cuda::std::array<T, N> b{};
  for (int i = 0; i < N; ++i)
  {
    const int value = i + 1;
    a[i]            = i % 2 == 0 ? lo : hi;
    b[i]            = static_cast<T>(value);
  }
  const auto result = simd::minmax(Vec{a}, Vec{b});
  for (int i = 0; i < N; ++i)
  {
    assert(result.first[i] == (i % 2 == 0 ? lo : b[i]));
    assert(result.second[i] == (i % 2 == 0 ? b[i] : hi));
  }
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC constexpr void test_type()
{
  using Vec  = simd::basic_vec<T, simd::fixed_size<N>>;
  using Pair = cuda::std::pair<Vec, Vec>;
  const Vec a(T{6});
  const Vec b(T{3});
  unused(a, b);

  static_assert(cuda::std::is_same_v<decltype(simd::minmax(a, b)), Pair>);
  static_assert(noexcept(simd::minmax(a, b)));

  const Vec ia = make_iota_vec<T, N>();
  const Vec ib = make_iota_reverse_vec<T, N>();
  const Pair q = simd::minmax(ia, ib);
  for (int i = 0; i < N; ++i)
  {
    assert(q.first[i] == cuda::std::min(ia[i], ib[i]));
    assert(q.second[i] == cuda::std::max(ia[i], ib[i]));
  }

  test_limits<T, N>();
  if constexpr (N == 4)
  {
    // The shared tests cover widths 1 and 4. Check the other widths once per type.
    test_limits<T, 2>();
    test_limits<T, 3>();
    test_limits<T, 5>();
  }
}

DEFINE_BASIC_VEC_TEST()
DEFINE_BASIC_VEC_TEST_RUNTIME()

int main(int, char**)
{
  assert(test()); // NOLINT(misc-static-assert)
  static_assert(test());
  assert(test_runtime());
  return 0;
}
