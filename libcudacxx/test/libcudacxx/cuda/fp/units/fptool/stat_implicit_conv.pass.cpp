// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fpmp2_stat converts from a scalar exactly as fpmp2 does.
//
//  fpmp2_stat stands in for fpmp2, so a scalar must reach it under the same rules
//  and with the same value: implicitly where fpmp2 converts implicitly, by a cast
//  where fpmp2 asks for one, and through both limbs whenever the value needs them.
//  A source that needs the low limb must never be narrowed to one limb on the way.
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_ENABLE_FPTOOL
// note: fptool is opt-in, because its types carry mutable state at namespace scope;
// see <cuda/__fp/fptool_common.h>

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fptool>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include "test_macros.h"

template <class A, class B>
TEST_HOST_DEVICE_FUNC bool same(const A& a, const B& b)
{
  return a.hi() == b.hi() && a.lo() == b.lo();
}

// ============================== traits ===============================

// The wrapper accepts a source in a given way exactly when the wrapped type does.
template <class Stat, class Base, class Tp>
inline constexpr bool parity_v =
  ::cuda::std::is_convertible_v<Tp, Stat> == ::cuda::std::is_convertible_v<Tp, Base>
  && ::cuda::std::is_constructible_v<Stat, Tp> == ::cuda::std::is_constructible_v<Base, Tp>
  && ::cuda::std::is_assignable_v<Stat&, Tp> == ::cuda::std::is_assignable_v<Base&, Tp>;

// Class types that convert to a scalar: fpmp2 takes them only where its constructor has a
// fixed parameter type (a double into a float pair), and only by direct initialization.
struct to_float
{
  TEST_HOST_DEVICE_FUNC constexpr operator float() const
  {
    return 1.5f;
  }
};
struct to_double
{
  TEST_HOST_DEVICE_FUNC constexpr operator double() const
  {
    return 1.2345678901234567;
  }
};
struct to_int64
{
  TEST_HOST_DEVICE_FUNC constexpr operator long long() const
  {
    return (1LL << 40) + 1;
  }
};
enum unscoped
{
  three = 3
};

template <class Stat, class Base>
inline constexpr bool scalar_parity_v =
  parity_v<Stat, Base, float> && parity_v<Stat, Base, double> && parity_v<Stat, Base, bool>
  && parity_v<Stat, Base, char> && parity_v<Stat, Base, short> && parity_v<Stat, Base, int>
  && parity_v<Stat, Base, unsigned> && parity_v<Stat, Base, long> && parity_v<Stat, Base, unsigned long>
  && parity_v<Stat, Base, long long> && parity_v<Stat, Base, unsigned long long> && parity_v<Stat, Base, long double>
  && parity_v<Stat, Base, to_float> && parity_v<Stat, Base, to_double> && parity_v<Stat, Base, to_int64>
  && parity_v<Stat, Base, unscoped>
#if _CCCL_HAS_INT128()
  && parity_v<Stat, Base, __int128_t> && parity_v<Stat, Base, __uint128_t>
#endif // _CCCL_HAS_INT128()
#if _CCCL_FPMP_FP128_ENABLE == 1
  && parity_v<Stat, Base, cuda::__fpmp_fp128>
#endif // _CCCL_FPMP_FP128_ENABLE == 1
  ;

static_assert(scalar_parity_v<cuda::fp32mp2_stat, cuda::fp32mp2>);
static_assert(scalar_parity_v<cuda::fp64mp2_stat, cuda::fp64mp2>);
static_assert(scalar_parity_v<cuda::fpmp2_stat<float, cuda::fpmp2_accuracy::low>, cuda::fp32mp2_low>);
static_assert(scalar_parity_v<cuda::fpmp2_stat<float, cuda::fpmp2_accuracy::high>, cuda::fp32mp2_high>);
static_assert(scalar_parity_v<cuda::fpmp2_stat<double, cuda::fpmp2_accuracy::low>, cuda::fp64mp2_low>);
static_assert(scalar_parity_v<cuda::fpmp2_stat<double, cuda::fpmp2_accuracy::high>, cuda::fp64mp2_high>);

// The cases the parity is there for, spelled out for the default CCCL_FPMP_EXPLICIT_CASTS=1:
// a source that needs both limbs of a float pair has no implicit path, only the cast.
#if CCCL_FPMP_EXPLICIT_CASTS == 1
static_assert(!::cuda::std::is_convertible_v<double, cuda::fp32mp2_stat>,
              "double -> fp32mp2_stat must be explicit: an implicit path would narrow it to float");
static_assert(!::cuda::std::is_convertible_v<long long, cuda::fp32mp2_stat>);
static_assert(!::cuda::std::is_convertible_v<unsigned long long, cuda::fp32mp2_stat>);
// Assignment follows: no implicit path either.
static_assert(!::cuda::std::is_assignable_v<cuda::fp32mp2_stat&, double>);
static_assert(!::cuda::std::is_assignable_v<cuda::fp32mp2_stat&, long long>);
#endif // CCCL_FPMP_EXPLICIT_CASTS == 1
static_assert(::cuda::std::is_constructible_v<cuda::fp32mp2_stat, double>);
static_assert(::cuda::std::is_constructible_v<cuda::fp32mp2_stat, long long>);
static_assert(::cuda::std::is_convertible_v<float, cuda::fp32mp2_stat>);
static_assert(::cuda::std::is_convertible_v<int, cuda::fp32mp2_stat>);
static_assert(::cuda::std::is_convertible_v<double, cuda::fp64mp2_stat>);
static_assert(::cuda::std::is_convertible_v<long long, cuda::fp64mp2_stat>);
static_assert(::cuda::std::is_constructible_v<cuda::fp32mp2_stat, to_double>);
static_assert(!::cuda::std::is_convertible_v<to_double, cuda::fp32mp2_stat>);

// The single-limb conversions stay usable in a constant expression.
constexpr cuda::fp32mp2_stat kLimb = 1.5f;
static_assert(kLimb.hi() == 1.5f && kLimb.lo() == 0.0f);
constexpr cuda::fp32mp2_stat kCast = static_cast<cuda::fp32mp2_stat>(1.2345678901234567);
static_assert(kCast.hi() == 1.23456788f && kCast.lo() != 0.0f);
constexpr cuda::fp32mp2_stat kClass(to_double{});
static_assert(kClass.hi() == kCast.hi() && kClass.lo() == kCast.lo());

// ============================== runtime ==============================

TEST_HOST_DEVICE_FUNC void test(double d, ::cuda::std::int32_t i32, long long i64)
{
  using ffloat       = cuda::fp32mp2;
  using ffloat_stat  = cuda::fp32mp2_stat;
  using ddouble      = cuda::fp64mp2;
  using ddouble_stat = cuda::fp64mp2_stat;

  // An int32 beyond 2^24 needs the low limb of a float pair and converts implicitly.
  const ffloat_stat i32_implicit = i32;
  const ffloat i32_base          = i32;
  assert(same(i32_implicit, i32_base));
  assert(i32_implicit.lo() != 0.0f);

  // An int64 beyond 2^53 needs the low limb of a double pair and converts implicitly.
  const ddouble_stat i64_implicit = i64;
  const ddouble i64_base          = i64;
  assert(same(i64_implicit, i64_base));
  assert(i64_implicit.lo() != 0.0);

  // The casts keep both limbs.
  assert(same(ffloat_stat(d), ffloat(d)));
  assert(ffloat_stat(d).lo() != 0.0f);
  assert(same(static_cast<ffloat_stat>(i64), ffloat(i64)));

  // Assignment goes through the wrapped type's assignment and accepts what that accepts.
  // A double or an int64 assigned to a float pair needs the cast, as in an initialization.
  ffloat_stat s(1.5f);
  ffloat b(1.5f);
  s = ffloat_stat(d);
  b = ffloat(d);
  assert(same(s, b));
  assert(s.lo() != 0.0f);
  s = i32;
  b = i32;
  assert(same(s, b));
  assert(s.lo() != 0.0f);
  s = static_cast<ffloat_stat>(i64);
  b = static_cast<ffloat>(i64);
  assert(same(s, b));

  // A source one limb holds exactly still takes the single-limb path.
  s = 0.5f;
  assert(s.hi() == 0.5f && s.lo() == 0.0f);
  s = 3;
  assert(s.hi() == 3.0f && s.lo() == 0.0f);
  const ddouble_stat w = d;
  assert(w.hi() == d && w.lo() == 0.0);
}

int main(int, char**)
{
  // Read through volatile so that neither pass can fold the conversions away.
  volatile double d                 = 1.2345678901234567;
  volatile ::cuda::std::int32_t i32 = (1 << 24) + 1;
  volatile long long i64            = (1LL << 53) + 1;
  test(d, i32, i64);
  return 0;
}
