//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cmath>

// ilogb and logb of subnormal values return the true exponent, not the exponent of the smallest normal number.

#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <nv/target>

#include "cuda_fp_types.h"
#include "test_macros.h"

template <class T>
TEST_FUNC _CCCL_CONSTEXPR_BIT_CAST void test_subnormals(const T smallest)
{
  using limits = cuda::std::numeric_limits<T>;

  // denorm_min() is 2^(min_exponent - digits), the smallest value of the format
  constexpr int min_exp = limits::min_exponent - limits::digits;

  assert(cuda::std::ilogb(smallest) == min_exp);
  assert(cuda::std::ilogb(-smallest) == min_exp);
  assert(cuda::std::logb(smallest) == static_cast<T>(min_exp));
  assert(cuda::std::logb(-smallest) == static_cast<T>(min_exp));

  // 3 * denorm_min() is 1.5 * 2^(min_exp + 1)
  const T three = smallest + smallest + smallest;
  assert(cuda::std::ilogb(three) == min_exp + 1);
  assert(cuda::std::logb(three) == static_cast<T>(min_exp + 1));

  // the largest subnormal is just below min(), whose exponent is min_exponent - 1
  const T largest_subnormal = limits::min() - smallest;
  assert(cuda::std::ilogb(largest_subnormal) == limits::min_exponent - 2);
  assert(cuda::std::logb(largest_subnormal) == static_cast<T>(limits::min_exponent - 2));
}

template <class T>
TEST_FUNC _CCCL_CONSTEXPR_BIT_CAST void test_type()
{
  using limits = cuda::std::numeric_limits<T>;

  // --use_fast_math makes device code flush float subnormals to zero, so there is nothing to classify there
  bool check_subnormals = true;
  if constexpr (TEST_HAS_CUDA_FAST_MATH && cuda::std::is_same_v<T, float>)
  {
    NV_IF_TARGET(NV_IS_DEVICE, (check_subnormals = false;))
  }
#if TEST_COMPILER(NVHPC)
  // NVHPC flushes subnormals to zero on some architectures (nvbug 6303102)
  check_subnormals = false;
#endif // TEST_COMPILER(NVHPC)

  const T smallest = limits::denorm_min();
  if (check_subnormals)
  {
    test_subnormals<T>(smallest);
  }

  // the smallest normal number is unchanged
  assert(cuda::std::ilogb(limits::min()) == limits::min_exponent - 1);
  assert(cuda::std::logb(limits::min()) == static_cast<T>(limits::min_exponent - 1));
}

// Checks every subnormal of a format that is at most 16 bits wide. A subnormal is mantissa * denorm_min(), and
// denorm_min() is min() * 2^(1 - digits). min() is normal, so its conversion to double is exact also when device code
// flushes float subnormals.
template <class T>
TEST_FUNC void test_subnormal_exponents()
{
  using limits  = cuda::std::numeric_limits<T>;
  using storage = cuda::std::conditional_t<sizeof(T) == 1, cuda::std::uint8_t, cuda::std::uint16_t>;

  // the mantissa field of a subnormal has digits - 1 bits and is never zero
  const int last    = (1 << (limits::digits - 1)) - 1;
  const int min_exp = cuda::std::ilogb(cuda::std::__fp_cast<double>(limits::min())) - (limits::digits - 1);
  assert(cuda::std::bit_cast<storage>(limits::denorm_min()) == storage{1});
  for (int mantissa = 1; mantissa <= last; ++mantissa)
  {
    const T x          = cuda::std::bit_cast<T>(static_cast<storage>(mantissa));
    const int expected = static_cast<int>(cuda::std::bit_width(static_cast<unsigned>(mantissa))) - 1 + min_exp;
    assert(cuda::std::ilogb(x) == expected);
    if constexpr (limits::is_signed)
    {
      assert(cuda::std::ilogb(cuda::std::__fp_neg(x)) == expected);
      // logb returns infinity for zero, so it needs a format with infinity, and it returns the exponent as a value of T
      if constexpr (limits::has_infinity)
      {
        const T exponent = cuda::std::__fp_cast<T>(static_cast<double>(expected));
        // formats with a short mantissa cannot hold every exponent, those are skipped
        if (cuda::std::__fp_cast<double>(exponent) == static_cast<double>(expected))
        {
          assert(cuda::std::bit_cast<storage>(cuda::std::logb(x)) == cuda::std::bit_cast<storage>(exponent));
          assert(cuda::std::bit_cast<storage>(cuda::std::logb(cuda::std::__fp_neg(x)))
                 == cuda::std::bit_cast<storage>(exponent));
        }
      }
    }
  }
}

template <class T>
TEST_FUNC void test_extended_type()
{
  bool check_subnormals = true;
#if TEST_COMPILER(NVHPC)
  // NVHPC flushes subnormals to zero on some architectures (nvbug 6303102)
  check_subnormals = false;
#endif // TEST_COMPILER(NVHPC)
  if (check_subnormals)
  {
    test_subnormal_exponents<T>();
  }
}

TEST_FUNC _CCCL_CONSTEXPR_BIT_CAST bool test()
{
  test_type<float>();
  test_type<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test_type<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()
  return true;
}

// The conversions of the CUDA extended types are not constant expressions, so these run at run time only.
TEST_FUNC void test_extended()
{
#if _LIBCUDACXX_HAS_NVFP16()
  test_extended_type<__half>();
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test_extended_type<__nv_bfloat16>();
#endif // _LIBCUDACXX_HAS_NVBF16()
#if _CCCL_HAS_NVFP8_E4M3()
  test_extended_type<__nv_fp8_e4m3>();
#endif // _CCCL_HAS_NVFP8_E4M3
#if _CCCL_HAS_NVFP8_E5M2()
  test_extended_type<__nv_fp8_e5m2>();
#endif // _CCCL_HAS_NVFP8_E5M2
#if _CCCL_HAS_NVFP8_UE5M3()
  test_extended_type<__nv_fp8_ue5m3>();
#endif // _CCCL_HAS_NVFP8_UE5M3
#if _CCCL_HAS_NVFP6_E2M3()
  test_extended_type<__nv_fp6_e2m3>();
#endif // _CCCL_HAS_NVFP6_E2M3
#if _CCCL_HAS_NVFP6_E3M2()
  test_extended_type<__nv_fp6_e3m2>();
#endif // _CCCL_HAS_NVFP6_E3M2
#if _CCCL_HAS_NVFP4_E2M1()
  test_extended_type<__nv_fp4_e2m1>();
#endif // _CCCL_HAS_NVFP4_E2M1
}

int main(int, char**)
{
  test();
  test_extended();
#if _CCCL_HAS_CONSTEXPR_BIT_CAST()
  static_assert(test());
#endif // _CCCL_HAS_CONSTEXPR_BIT_CAST()
  return 0;
}
