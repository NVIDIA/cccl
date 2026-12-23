// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: cuda::std::numeric_limits<fpmp2> specialization.
//
//  Validates the numeric_limits<> specialization for the double-word types
//  fp32mp2 (double-float) and fp64mp2 (double-double). Compile-time static_asserts
//  cover every reported characteristic (integer traits and the exact power-of-two
//  hi/lo components of min()/max()/lowest()/epsilon(), plus cv-qualified and
//  accuracy-variant forwarding). The run_test() then exercises the value members
//  at runtime, and neighbors() checks them against nextafter: max() and lowest()
//  are the values next to the infinities, and denorm_min() is the step of
//  nextafter from 0 and from 1, far below epsilon().
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/limits>

#include "test_macros.h"

namespace cs = cuda::std;

template <class T>
using nl = cs::numeric_limits<T>;

//==========================================================================================
// Compile-time checks (evaluated for both host and device builds)
//==========================================================================================

// ----- fp32mp2 (double-float) -----
static_assert(nl<cuda::fp32mp2>::is_specialized, "fp32mp2 must be specialized");
static_assert(nl<cuda::fp32mp2>::is_signed, "fp32mp2 is signed");
static_assert(!nl<cuda::fp32mp2>::is_integer, "fp32mp2 is not integer");
static_assert(!nl<cuda::fp32mp2>::is_exact, "fp32mp2 is not exact");
static_assert(nl<cuda::fp32mp2>::radix == 2, "fp32mp2 radix is 2");
static_assert(nl<cuda::fp32mp2>::digits == 48, "fp32mp2 has 2*24 = 48 mantissa bits");
static_assert(nl<cuda::fp32mp2>::digits10 == 14, "fp32mp2 digits10");
static_assert(nl<cuda::fp32mp2>::max_digits10 == 16, "fp32mp2 max_digits10");
static_assert(nl<cuda::fp32mp2>::max_exponent == nl<float>::max_exponent, "fp32mp2 shares float's max exponent");
static_assert(nl<cuda::fp32mp2>::min_exponent == nl<float>::min_exponent + nl<float>::digits, "fp32mp2 min exponent");
static_assert(!nl<cuda::fp32mp2>::is_iec559, "double-word is not an IEEE-754 format");
static_assert(nl<cuda::fp32mp2>::is_bounded, "fp32mp2 is bounded");
static_assert(nl<cuda::fp32mp2>::has_infinity, "fp32mp2 has infinity");
static_assert(nl<cuda::fp32mp2>::has_quiet_NaN, "fp32mp2 has quiet NaN");
static_assert(nl<cuda::fp32mp2>::round_style == cs::round_to_nearest, "fp32mp2 rounds to nearest");

// exact (hi, lo) constants -- all powers of two, so equality is exact.
static_assert(nl<cuda::fp32mp2>::epsilon().hi() == 0x1p-47f, "fp32mp2 epsilon = 2^(1-48) = 2^-47");
static_assert(nl<cuda::fp32mp2>::epsilon().lo() == 0.0f, "fp32mp2 epsilon lo is zero");
static_assert(nl<cuda::fp32mp2>::max().hi() == nl<float>::max(), "fp32mp2 max hi = FLT_MAX");
static_assert(nl<cuda::fp32mp2>::max().lo() == nl<float>::max() * 0x1p-25f, "fp32mp2 max lo");
static_assert(nl<cuda::fp32mp2>::min().hi() == 0x1p-102f, "fp32mp2 min hi = 2^-102 (smallest all-normal)");
static_assert(nl<cuda::fp32mp2>::lowest().hi() == -nl<float>::max(), "fp32mp2 lowest = -max");
static_assert(nl<cuda::fp32mp2>::round_error().hi() == 0.5f, "fp32mp2 round_error = 0.5");

// ----- fp64mp2 (double-double) -----
static_assert(nl<cuda::fp64mp2>::is_specialized, "fp64mp2 must be specialized");
static_assert(nl<cuda::fp64mp2>::is_signed, "fp64mp2 is signed");
static_assert(nl<cuda::fp64mp2>::radix == 2, "fp64mp2 radix is 2");
static_assert(nl<cuda::fp64mp2>::digits == 106, "fp64mp2 has 2*53 = 106 mantissa bits");
static_assert(nl<cuda::fp64mp2>::digits10 == 31, "fp64mp2 digits10");
static_assert(nl<cuda::fp64mp2>::max_digits10 == 33, "fp64mp2 max_digits10");
static_assert(nl<cuda::fp64mp2>::max_exponent == nl<double>::max_exponent, "fp64mp2 shares double's max exponent");
static_assert(nl<cuda::fp64mp2>::min_exponent == nl<double>::min_exponent + nl<double>::digits, "fp64mp2 min exponent");
static_assert(nl<cuda::fp64mp2>::min_exponent == -968, "fp64mp2 min exponent matches __ibm128 (-968)");
static_assert(!nl<cuda::fp64mp2>::is_iec559, "double-word is not an IEEE-754 format");
static_assert(nl<cuda::fp64mp2>::has_infinity, "fp64mp2 has infinity");
static_assert(nl<cuda::fp64mp2>::has_quiet_NaN, "fp64mp2 has quiet NaN");

// exact (hi, lo) constants.
static_assert(nl<cuda::fp64mp2>::epsilon().hi() == 0x1p-105, "fp64mp2 epsilon = 2^(1-106) = 2^-105");
static_assert(nl<cuda::fp64mp2>::max().hi() == nl<double>::max(), "fp64mp2 max hi = DBL_MAX");
static_assert(nl<cuda::fp64mp2>::max().lo() == nl<double>::max() * 0x1p-54, "fp64mp2 max lo");
static_assert(nl<cuda::fp64mp2>::min().hi() == 0x1p-969, "fp64mp2 min hi = 2^-969 (matches __ibm128)");
static_assert(nl<cuda::fp64mp2>::lowest().hi() == -nl<double>::max(), "fp64mp2 lowest = -max");

// ----- accuracy variants and cv-qualified forwarding -----
static_assert(nl<cuda::fp32mp2_low>::digits == 48, "low variant is specialized");
static_assert(nl<cuda::fp32mp2_high>::is_specialized, "high variant is specialized");
static_assert(nl<cuda::fp64mp2_low>::digits == 106, "low variant is specialized");
static_assert(nl<cuda::fp64mp2_high>::max_exponent == nl<double>::max_exponent, "high variant is specialized");
static_assert(nl<const cuda::fp32mp2>::digits == 48, "const-qualified forwards to the specialization");
static_assert(nl<volatile cuda::fp64mp2>::digits == 106, "volatile-qualified forwards to the specialization");

// the value members are usable in a constexpr context (they use the constexpr (hi, lo) ctor).
static constexpr cuda::fp32mp2 kEps32 = nl<cuda::fp32mp2>::epsilon();
static constexpr cuda::fp64mp2 kMax64 = nl<cuda::fp64mp2>::max();
static_assert(kEps32.hi() > 0.0f && kMax64.hi() > 0.0, "constexpr value members");

//==========================================================================================
// Runtime checks (host + device)
//==========================================================================================

// Labeled per-check helper: returns the predicate so callers can accumulate.
TEST_HOST_DEVICE_FUNC inline bool fp_check(const char* label, bool pass)
{
  (void) label;
  return pass;
}

// (1 + epsilon) != 1, infinity() > max(), quiet_NaN() != quiet_NaN(), lowest() < 0.
// Each check is run unconditionally (no short-circuit) so every diagnostic is
// evaluated even when an earlier check fails; the results are combined at the end.
TEST_HOST_DEVICE_FUNC bool run_test()
{
  const cuda::fp32mp2 one32(1.0f);
  const bool c_eps32 = fp_check("fp32mp2: (1 + epsilon) != 1", (one32 + nl<cuda::fp32mp2>::epsilon()) != one32);

  const cuda::fp64mp2 one64(1.0);
  const bool c_eps64 = fp_check("fp64mp2: (1 + epsilon) != 1", (one64 + nl<cuda::fp64mp2>::epsilon()) != one64);

  const bool c_inf32 =
    fp_check("fp32mp2: infinity() > max()", (double) nl<cuda::fp32mp2>::infinity() > (double) nl<cuda::fp32mp2>::max());

  const double nan64 = (double) nl<cuda::fp64mp2>::quiet_NaN();
  const bool c_nan64 = fp_check("fp64mp2: quiet_NaN() != quiet_NaN()", nan64 != nan64);

  const bool c_low64 = fp_check("fp64mp2: lowest() < 0", (double) nl<cuda::fp64mp2>::lowest() < 0.0);

  return c_eps32 && c_eps64 && c_inf32 && c_nan64 && c_low64;
}

// The limits and nextafter, which steps to the next pair: denorm_min() away from a limb, at 1
// as at 0. epsilon() is the spacing at 1 of the numbers of `digits` significand digits, which is
// far wider.
template <class T>
TEST_HOST_DEVICE_FUNC void neighbors()
{
  const T zero(0.0);
  const T one(1.0);
  assert(nextafter(nl<T>::max(), nl<T>::infinity()) == nl<T>::infinity());
  assert(nextafter(nl<T>::infinity(), zero) == nl<T>::max());
  assert(nextafter(nl<T>::lowest(), -nl<T>::infinity()) == -nl<T>::infinity());
  assert(nextafter(-nl<T>::infinity(), zero) == nl<T>::lowest());
  assert(nextafter(nl<T>::max(), zero) < nl<T>::max());
#if !TEST_HAS_CUDA_FAST_MATH
  // --use_fast_math flushes subnormal float limbs to zero on the device (FTZ).
  assert(nextafter(zero, one) == nl<T>::denorm_min());
  assert(nextafter(zero, -one) == -nl<T>::denorm_min());
  assert(nextafter(one, T(2.0)) - one == nl<T>::denorm_min());
  assert(one - nextafter(one, zero) == nl<T>::denorm_min());
  assert(nl<T>::min() - nextafter(nl<T>::min(), zero) == nl<T>::denorm_min());
  assert(nextafter(one, T(2.0)) > one && nextafter(one, T(2.0)) < one + nl<T>::epsilon());
#endif // !TEST_HAS_CUDA_FAST_MATH
}

TEST_HOST_DEVICE_FUNC void test()
{
  assert(run_test());
  neighbors<cuda::fp32mp2>();
  neighbors<cuda::fp32mp2_high>();
  neighbors<cuda::fp64mp2>();
  neighbors<cuda::fp64mp2_high>();
}

int main(int, char**)
{
  test();

  return 0;
}
