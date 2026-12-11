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

// [simd.math], ilogb, logb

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
  static_assert(cuda::std::is_same_v<decltype(simd::ilogb(x)), simd::rebind_t<int, V>>);
  static_assert(noexcept(simd::ilogb(x)));

  check_math_values(simd::ilogb(x), 2);
}

template <typename T, int N>
TEST_HOST_DEVICE_FUNC void test_type()
{
  test_wrapper<T, N>();
  using Vec    = simd::basic_vec<T, simd::fixed_size<N>>;
  using IntVec = simd::rebind_t<int, Vec>;
  Vec vec(positive_math_values<T>{});

  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::ilogb(vec)), IntVec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::simd::logb(vec)), Vec>);

  static_assert(cuda::std::is_same_v<decltype(cuda::std::ilogb(vec)), IntVec>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::logb(vec)), Vec>);

  static_assert(noexcept(cuda::std::simd::ilogb(vec)));
  static_assert(noexcept(cuda::std::simd::logb(vec)));

  IntVec ilogb_result = cuda::std::simd::ilogb(vec);
  Vec logb_result     = cuda::std::simd::logb(vec);
  for (int i = 0; i < N; ++i)
  {
    assert(ilogb_result[i] == cuda::std::ilogb(vec[i]));
    assert(logb_result[i] == cuda::std::logb(vec[i]));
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
