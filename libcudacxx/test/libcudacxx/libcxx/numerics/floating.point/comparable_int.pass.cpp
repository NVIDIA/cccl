//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// clang-format off
#include <disable_nvfp_conversions_and_operators.h> // IWYU pragma: keep
// clang-format on

#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "cuda_fp_types.h" // IWYU pragma: keep
#include "test_macros.h"

template <class T>
TEST_FUNC constexpr bool test()
{
  using Int _CCCL_NODEBUG = cuda::std::make_signed_t<decltype(cuda::std::__fp_get_storage(T{}))>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::__fp_to_comparable_int(T{})), Int>);
  using limits _CCCL_NODEBUG = cuda::std::numeric_limits<T>;
  using cuda::std::__fp_neg;
  const auto zero = cuda::std::__fp_zero<T>();
  const auto one  = cuda::std::__fp_one<T>();
  // clang-format off
  const T values[] = {
    __fp_neg(limits::quiet_NaN()),  // -NaN
    __fp_neg(limits::infinity()),   // -inf
    limits::lowest(),               // -max
    __fp_neg(one),                  // -1.0
    __fp_neg(limits::min()),        // -min
    __fp_neg(limits::denorm_min()), // -denorm_min
    __fp_neg(zero),                 // -0.0
    zero,                           // +0.0
    limits::denorm_min(),           // denorm_min
    limits::min(),                  // min
    one,                            // +1.0
    limits::max(),                  // max
    limits::infinity(),             // +inf
    limits::quiet_NaN()};           // +NaN
  // clang-format on
  for (cuda::std::size_t i = 0; i < sizeof(values) / sizeof(T); ++i)
  {
    auto input = values[i];
    if (!cuda::std::__cccl_default_is_constant_evaluated())
    {
      DoNotOptimize(input);
    }
    auto key   = cuda::std::__fp_to_comparable_int(input);
    auto value = cuda::std::__fp_from_comparable_int<T>(key);
    assert(cuda::std::__fp_get_storage(value) == cuda::std::__fp_get_storage(values[i]));
    if (i > 0)
    {
      assert(cuda::std::__fp_to_comparable_int(values[i - 1]) < key);
    }
  }
  return true;
}

int main(int, char**) // NOLINT(misc-include-cleaner) The test harness defines main.
{
  test<float>();
  test<double>();
#if _CCCL_HAS_CONSTEXPR_BIT_CAST()
  static_assert(test<float>());
  static_assert(test<double>());
#endif // _CCCL_HAS_CONSTEXPR_BIT_CAST()
#if _CCCL_HAS_NVFP16()
  test<__half>();
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
  test<__nv_bfloat16>();
#endif // _CCCL_HAS_NVBF16()
#if _CCCL_HAS_FLOAT128()
  test<__float128>();
#endif // _CCCL_HAS_FLOAT128()
  return 0;
}
