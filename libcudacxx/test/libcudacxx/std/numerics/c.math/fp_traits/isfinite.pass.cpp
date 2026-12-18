//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_IGNORE_DEPRECATED_API

// <cmath>

// clang-format off
#include <disable_nvfp_conversions_and_operators.h>
// clang-format on

#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "cuda_fp_types.h"
#include "test_macros.h"

// numeric_limits::has_denorm has been deprecated since C++23
#if _CCCL_STD_VER >= 2023
_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
#endif // _CCCL_STD_VER >= 2023

template <class T>
TEST_FUNC constexpr void test_isfinite(const T pos, bool expected)
{
  assert(cuda::std::isfinite(pos) == expected);

  if constexpr (cuda::std::numeric_limits<T>::is_signed)
  {
    T neg{};

    if constexpr (cuda::std::numeric_limits<T>::is_integer)
    {
      // handle integer overflow when negating the minimum value
      neg = (pos == cuda::std::numeric_limits<T>::min()) ? cuda::std::numeric_limits<T>::max() : -pos;
    }
    else if constexpr (cuda::std::is_floating_point_v<T>)
    {
      neg = -pos;
    }
#if _CCCL_HAS_FLOAT128()
    else if constexpr (cuda::std::is_same_v<T, __float128>)
    {
      neg = -pos;
    }
#endif // _CCCL_HAS_FLOAT128()
    else // nvfp types
    {
      neg = cuda::std::copysign(pos, cuda::std::numeric_limits<T>::lowest());
    }

    assert(cuda::std::isfinite(neg) == expected);
  }
}

template <class T>
TEST_FUNC constexpr void test_type()
{
  static_assert(cuda::std::is_same_v<bool, decltype(cuda::std::isfinite(T{}))>);

  // __nv_fp8_e8m0 cannot represent 0
#if _CCCL_HAS_NVFP8_E8M0()
  if constexpr (!cuda::std::is_same_v<T, __nv_fp8_e8m0>)
#endif // _CCCL_HAS_NVFP8_E8M0
  {
    test_isfinite(T{}, true);
  }
  test_isfinite(cuda::std::numeric_limits<T>::min(), true);
  test_isfinite(cuda::std::numeric_limits<T>::max(), true);

  if constexpr (cuda::std::numeric_limits<T>::has_infinity)
  {
    test_isfinite(cuda::std::numeric_limits<T>::infinity(), false);
  }

  if constexpr (cuda::std::numeric_limits<T>::has_quiet_NaN)
  {
    test_isfinite(cuda::std::numeric_limits<T>::quiet_NaN(), false);
  }

  if constexpr (cuda::std::numeric_limits<T>::has_signaling_NaN)
  {
    test_isfinite(cuda::std::numeric_limits<T>::signaling_NaN(), false);
  }

  if constexpr (cuda::std::numeric_limits<T>::has_denorm)
  {
    test_isfinite(cuda::std::numeric_limits<T>::denorm_min(), true);
  }
}

TEST_FUNC constexpr bool test()
{
  test_type<float>();
  test_type<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test_type<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _CCCL_HAS_FLOAT128()
  test_type<__float128>();
#endif // _CCCL_HAS_FLOAT128()
#if _CCCL_HAS_NVFP16()
  test_type<__half>();
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
  test_type<__nv_bfloat16>();
#endif // _CCCL_HAS_NVBF16()
#if _CCCL_HAS_NVFP8_E4M3()
  test_type<__nv_fp8_e4m3>();
#endif // _CCCL_HAS_NVFP8_E4M3
#if _CCCL_HAS_NVFP8_E5M2()
  test_type<__nv_fp8_e5m2>();
#endif // _CCCL_HAS_NVFP8_E5M2
#if _CCCL_HAS_NVFP8_UE5M3()
  test_type<__nv_fp8_ue5m3>();
#endif // _CCCL_HAS_NVFP8_UE5M3
#if _CCCL_HAS_NVFP8_E8M0()
  test_type<__nv_fp8_e8m0>();
#endif // _CCCL_HAS_NVFP8_E8M0
#if _CCCL_HAS_NVFP6_E2M3()
  test_type<__nv_fp6_e2m3>();
#endif // _CCCL_HAS_NVFP6_E2M3
#if _CCCL_HAS_NVFP6_E3M2()
  test_type<__nv_fp6_e3m2>();
#endif // _CCCL_HAS_NVFP6_E3M2
#if _CCCL_HAS_NVFP4_E2M1()
  test_type<__nv_fp4_e2m1>();
#endif // _CCCL_HAS_NVFP4_E2M1

  test_type<signed char>();
  test_type<unsigned char>();
  test_type<signed short>();
  test_type<unsigned short>();
  test_type<signed int>();
  test_type<unsigned int>();
  test_type<signed long>();
  test_type<unsigned long>();
  test_type<signed long long>();
  test_type<unsigned long long>();
#if _CCCL_HAS_INT128()
  test_type<__int128_t>();
  test_type<__uint128_t>();
#endif // _CCCL_HAS_INT128()

  return true;
}

// Values read through volatile are not folded at compile time, so the runtime code path runs
template <class T>
TEST_FUNC void test_runtime()
{
  using limits        = cuda::std::numeric_limits<T>;
  volatile T values[] = {
    T(0.0),
    T(-0.0),
    limits::denorm_min(),
    limits::min(),
    T(1.0),
    limits::max(),
    limits::infinity(),
    -limits::infinity(),
    limits::quiet_NaN(),
    -limits::quiet_NaN(),
    limits::signaling_NaN()};
  constexpr bool expected[] = {true, true, true, true, true, true, false, false, false, false, false};
  for (int i = 0; i < 11; ++i)
  {
    T x = values[i];
    assert(cuda::std::isfinite(x) == expected[i]);
  }
}

int main(int, char**)
{
  test();
  test_runtime<float>();
  test_runtime<double>();
  static_assert(test());
  return 0;
}
