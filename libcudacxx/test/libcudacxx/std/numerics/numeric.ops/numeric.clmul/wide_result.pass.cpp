//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// [numeric.clmul], wide_result

#include <cuda/std/cassert>
#include <cuda/std/numeric>
#include <cuda/std/type_traits>

#include "test_comparisons.h"
#include "test_macros.h"

template <class T>
TEST_FUNC constexpr void test()
{
  using R = cuda::std::wide_result<T>;
  static_assert(cuda::std::is_trivially_copyable_v<R>);
  static_assert(cuda::std::is_standard_layout_v<R>);

  const R result{1, 2};
  static_assert(noexcept(R{1, 2}));
  static_assert(noexcept(result.high()));
  static_assert(noexcept(result.low()));

  static_assert(cuda::std::is_same_v<decltype(result.high()), T>);
  static_assert(cuda::std::is_same_v<decltype(result.low()), T>);

  assert(result.high() == 1);
  assert(result.low() == 2);

  assert(testComparisons(result, R{1, 2}, true, false));
  assert(testComparisons(result, R{1, 3}, false, true));
  assert(testComparisons(result, R{2, 0}, false, true));
}

TEST_FUNC constexpr bool test()
{
  test<unsigned char>();
  test<unsigned long long>();
#if _CCCL_HAS_INT128()
  test<__uint128_t>();
#endif // _CCCL_HAS_INT128()

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
