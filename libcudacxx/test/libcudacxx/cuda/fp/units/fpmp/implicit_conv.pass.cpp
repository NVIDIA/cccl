// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: no implicit conversion into fpmp2 may lose the low limb.
//
//  A narrowing source must not reach an fpmp2 implicitly, because the only
//  constructor it could reach that way is the single-limb one, which zeroes lo
//  and reports nothing. Under CCCL_FPMP_EXPLICIT_CASTS=1 such a source is
//  therefore not convertible at all, only constructible, so the cast has to be
//  written out. Under =0 it converts implicitly, but still through the accurate
//  two-limb path, so the result is identical to direct-initialization either way.
//
//  A source the pair represents exactly for every value of its type is not
//  narrowing and stays implicit under both settings. That covers int32_t and
//  narrower into either width, and every standard integer into fp64mp2, so the
//  ordinary `fp64mp2 acc = 0;` spelling keeps working.
//
//  A long double is a source of its own, because a floating-point literal operator
//  can take nothing else. It is constructible into either width, explicit like the
//  other sources that need both limbs, and the pair of a literal is a constant.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cfloat>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/utility>

#include <nv/target>

#include "test_macros.h"

using ffloat  = cuda::fp32mp2;
using ddouble = cuda::fp64mp2;

// ============================ conversions ============================

// Every source stays constructible whatever the knob does: making a conversion
// explicit must remove it from copy-initialization, not from the type.
static_assert(::cuda::std::is_constructible_v<ffloat, double>);
static_assert(::cuda::std::is_constructible_v<ffloat, long long>);
static_assert(::cuda::std::is_constructible_v<ffloat, unsigned long long>);
static_assert(::cuda::std::is_constructible_v<ddouble, double>);
// long double is what a floating-point literal operator receives, so each width has to
// take it. Without a constructor of its own it reached the double one, the 128-bit
// floating-point ones and the deleted 128-bit integer ones by one conversion each, and
// the call was ambiguous.
static_assert(::cuda::std::is_constructible_v<ffloat, long double>);
static_assert(::cuda::std::is_constructible_v<ddouble, long double>);

// That constructor takes a long double and nothing that converts to one. Otherwise a
// class type converting to any scalar would build an fp64mp2 through it wherever fp64mp2
// has no other constructor with a fixed parameter type (MSVC), and an int64 would lose
// its low bits on the way. (Without the 128-bit integers, the binary128 constructor is
// alone in taking such a source, hence the condition.)
struct to_int64
{
  TEST_HOST_DEVICE_FUNC constexpr operator long long() const
  {
    return (1LL << 60) + 1;
  }
};
struct to_float
{
  TEST_HOST_DEVICE_FUNC constexpr operator float() const
  {
    return 1.5f;
  }
};
#if _CCCL_HAS_INT128() || _CCCL_FPMP_FP128_ENABLE == 0
static_assert(!::cuda::std::is_constructible_v<ddouble, to_int64>,
              "a class type converting to a scalar must not reach the long double constructor");
static_assert(!::cuda::std::is_constructible_v<ddouble, to_float>,
              "a class type converting to a scalar must not reach the long double constructor");
#endif // _CCCL_HAS_INT128() || _CCCL_FPMP_FP128_ENABLE == 0

// Exact for every value of the source type, so implicit under both settings.
static_assert(::cuda::std::is_convertible_v<float, ffloat>);
static_assert(::cuda::std::is_convertible_v<float, ddouble>);
static_assert(::cuda::std::is_convertible_v<double, ddouble>);
static_assert(::cuda::std::is_convertible_v<bool, ffloat>);
static_assert(::cuda::std::is_convertible_v<char, ffloat>);
static_assert(::cuda::std::is_convertible_v<short, ffloat>);
static_assert(::cuda::std::is_convertible_v<::cuda::std::int32_t, ffloat>);
static_assert(::cuda::std::is_convertible_v<::cuda::std::uint32_t, ffloat>);
static_assert(::cuda::std::is_convertible_v<long long, ddouble>);
static_assert(::cuda::std::is_convertible_v<unsigned long long, ddouble>);

// Narrowing: needs bits the pair may not have, so the knob decides.
#if CCCL_FPMP_EXPLICIT_CASTS == 1
static_assert(!::cuda::std::is_convertible_v<double, ffloat>,
              "double -> fp32mp2 must be explicit under EXPLICIT_CASTS=1: the implicit path would drop lo");
static_assert(!::cuda::std::is_convertible_v<long long, ffloat>,
              "int64 -> fp32mp2 must be explicit under EXPLICIT_CASTS=1: 63 bits exceed the float pair");
static_assert(!::cuda::std::is_convertible_v<unsigned long long, ffloat>);
static_assert(!::cuda::std::is_convertible_v<long double, ffloat>);
static_assert(!::cuda::std::is_convertible_v<long double, ddouble>,
              "long double -> fp64mp2 must be explicit under EXPLICIT_CASTS=1: its range exceeds the pair's");
#else
static_assert(::cuda::std::is_convertible_v<double, ffloat>);
static_assert(::cuda::std::is_convertible_v<long long, ffloat>);
static_assert(::cuda::std::is_convertible_v<unsigned long long, ffloat>);
static_assert(::cuda::std::is_convertible_v<long double, ffloat>);
static_assert(::cuda::std::is_convertible_v<long double, ddouble>);
#endif

// ============================ assignment =============================

// Assignment follows initialization. A double or a 64-bit integer must not reach a float
// pair through an implicit fp64mp2 and the narrowing assignment from fp64mp2.
static_assert(::cuda::std::is_assignable_v<ffloat&, float>);
static_assert(::cuda::std::is_assignable_v<ffloat&, int>);
static_assert(::cuda::std::is_assignable_v<ddouble&, double>);
static_assert(::cuda::std::is_assignable_v<ddouble&, long long>);
static_assert(::cuda::std::is_assignable_v<ffloat&, ddouble>, "the narrowing assignment itself stays");
#if CCCL_FPMP_EXPLICIT_CASTS == 1
static_assert(!::cuda::std::is_assignable_v<ffloat&, double>,
              "fp32mp2 = double must not compile under EXPLICIT_CASTS=1, as fp32mp2 x = double does not");
static_assert(!::cuda::std::is_assignable_v<ffloat&, long long>);
static_assert(!::cuda::std::is_assignable_v<ffloat&, unsigned long long>);
#else
static_assert(::cuda::std::is_assignable_v<ffloat&, double>);
static_assert(::cuda::std::is_assignable_v<ffloat&, long long>);
static_assert(::cuda::std::is_assignable_v<ffloat&, unsigned long long>);
#endif

// ==================== scalar compound assignment =====================

// operator+=(scalar) takes the scalars operator+ takes, and none of them through a bare
// component-type parameter: that would beat operator+=(const fpmp2&) for any narrowing
// source by standard conversion, then accumulate a value whose low limb was already gone.
// A double or a 64-bit integer added to a float pair is converted to the pair with both
// limbs, as in the binary operator; run_test() checks the values.
template <class _Tp, class _Up, class = void>
inline constexpr bool has_plus_equal_v = false;
template <class _Tp, class _Up>
inline constexpr bool
  has_plus_equal_v<_Tp, _Up, decltype(void(::cuda::std::declval<_Tp&>() += ::cuda::std::declval<_Up>()))> = true;

static_assert(has_plus_equal_v<ffloat, float>);
static_assert(has_plus_equal_v<ffloat, int>);
static_assert(has_plus_equal_v<ddouble, double>);
static_assert(has_plus_equal_v<ffloat, double>, "fp32mp2 += double compiles, as fp32mp2 + double does");
static_assert(has_plus_equal_v<ffloat, long long>, "fp32mp2 += int64 compiles, as fp32mp2 + int64 does");
static_assert(has_plus_equal_v<ffloat, long double>, "fp32mp2 += long double compiles, as fp32mp2 + long double does");
static_assert(has_plus_equal_v<ddouble, long double>, "fp64mp2 += long double compiles, as fp64mp2 + long double does");

// ========================= compile-time value ========================

// The written-out cast is a constant expression and keeps both limbs, so a
// coefficient table can hold full-precision values without a runtime pass.
constexpr ffloat kCast = static_cast<ffloat>(1.2345678901234567);
static_assert(kCast.hi() == 1.23456788f, "hi limb must be folded at compile time");
static_assert(kCast.lo() != 0.0f, "low limb must survive the compile-time conversion");

#if CCCL_FPMP_EXPLICIT_CASTS == 0
// When the knob lets it through, the implicit form must land on the same value:
// permitting the conversion must not also mean taking the lossy path.
constexpr ffloat kImplicit = 1.2345678901234567;
static_assert(kImplicit.hi() == kCast.hi() && kImplicit.lo() == kCast.lo(),
              "implicit conversion must use the same two-limb path as the cast");
#endif

// ============================ long double ============================

// NVRTC's <cfloat> stops at double, and long double is a double there.
#if defined(LDBL_MANT_DIG)
#  define TEST_LDBL_MANT_DIG LDBL_MANT_DIG
#  define TEST_LDBL_MAX_EXP  LDBL_MAX_EXP
#else // ^^^ LDBL_MANT_DIG ^^^ / vvv !LDBL_MANT_DIG vvv
#  define TEST_LDBL_MANT_DIG DBL_MANT_DIG
#  define TEST_LDBL_MAX_EXP  DBL_MAX_EXP
#endif // !LDBL_MANT_DIG

constexpr float kFltMax  = (::cuda::std::numeric_limits<float>::max)();
constexpr float kFltInf  = ::cuda::std::numeric_limits<float>::infinity();
constexpr double kDblMax = (::cuda::std::numeric_limits<double>::max)();
constexpr double kDblInf = ::cuda::std::numeric_limits<double>::infinity();

// A user-defined floating-point literal arrives as long double, and the pair it makes is
// a constant.
// nvcc passes operator""_x to the host compiler as operator "" _x, which was deprecated in CWG 2521 (nvbug 5507437)
// clang 20 already warns about this, so we need to suppress the warning here
_CCCL_DIAG_PUSH
#if _CCCL_COMPILER(CLANG, >=, 20)
_CCCL_DIAG_SUPPRESS_CLANG("-Wdeprecated-literal-operator")
#endif // _CCCL_COMPILER(CLANG, >=, 20)
TEST_HOST_DEVICE_FUNC constexpr ffloat operator""_ff(long double v) noexcept
{
  return ffloat(v);
}
TEST_HOST_DEVICE_FUNC constexpr ddouble operator""_dd(long double v) noexcept
{
  return ddouble(v);
}
_CCCL_DIAG_POP

// fp32mp2 takes it through double, so this literal is the pair of the same double literal.
constexpr ffloat kLitFF = 1.2345678901234567_ff;
static_assert(kLitFF.hi() == kCast.hi() && kLitFF.lo() == kCast.lo(),
              "an fp32mp2 literal must be the pair of the same double literal");
// 1 + 1e-19 is 1 + 2^-63 in the x87 format, which a float pair holds, and 1 as a double:
// the low limb is gone on the way.
constexpr ffloat kLitFFWide = 1.0000000000000000001_ff;
static_assert(kLitFFWide.hi() == 1.0f && kLitFFWide.lo() == 0.0f, "fp32mp2 must take a long double through double");

// fp64mp2 holds a long double exactly wherever its significand fits the pair: the 64 bits
// of the x87 format, or the 53 of a long double that is a double. Binary128 (aarch64) is
// rounded to the pair by the same constructor, which is the library's fp128 type there.
constexpr long double kLdTenth  = 0.1L;
constexpr ddouble kLitDD        = 0.1_dd;
constexpr ddouble kLitDDAllBits = 1.0000000000000000001_dd;
static_assert(kLitDD.hi() == 0.1, "the high limb of an fp64mp2 literal is the double literal");
#if TEST_LDBL_MANT_DIG <= 2 * DBL_MANT_DIG
constexpr long double kLdAllBits = 1.0000000000000000001L; // 1 + 2^-63, or 1 as a double
static_assert(static_cast<long double>(kLitDD.hi()) + static_cast<long double>(kLitDD.lo()) == kLdTenth,
              "fp64mp2 must hold a long double exactly");
static_assert(static_cast<long double>(kLitDDAllBits.hi()) + static_cast<long double>(kLitDDAllBits.lo()) == kLdAllBits,
              "fp64mp2 must hold a long double exactly");
#endif // TEST_LDBL_MANT_DIG <= 2 * DBL_MANT_DIG

// Beyond the range of double, which the x87 format and binary128 both reach, the pair is
// an infinity with a zero low limb. Where long double is a double only an infinity is.
constexpr long double kLdBeyond =
  (TEST_LDBL_MAX_EXP > DBL_MAX_EXP) ? static_cast<long double>(kDblMax) * 4 : static_cast<long double>(kDblInf);
constexpr ffloat kLdHugeFF(kLdBeyond);
constexpr ddouble kLdHugeDD(kLdBeyond);
constexpr ddouble kLdNegHugeDD(-kLdBeyond);
constexpr ddouble kLdInfDD(static_cast<long double>(kDblInf));
static_assert(kLdHugeFF.hi() == kFltInf && kLdHugeFF.lo() == 0.0f, "a long double beyond FLT_MAX must convert to +inf");
static_assert(kLdHugeDD.hi() == kDblInf && kLdHugeDD.lo() == 0.0, "a long double beyond DBL_MAX must convert to +inf");
static_assert(kLdNegHugeDD.hi() == -kDblInf && kLdNegHugeDD.lo() == 0.0,
              "a long double below -DBL_MAX must convert to -inf");
static_assert(kLdInfDD.hi() == kDblInf && kLdInfDD.lo() == 0.0, "an infinite long double must convert at compile time");

// 1e300 is beyond the range of float and a finite double, so of these sources it is the
// one that is finite under every long double. The edge of float is the edge of a double
// source, since fp32mp2 takes a long double through double: FLT_MAX + 2^102 still rounds
// to FLT_MAX, and FLT_MAX + 2^103, the tie, is the first value that does not.
constexpr ffloat kLdBigFF(1e300L);
constexpr ffloat kLdNegBigFF(-1e300L);
constexpr ffloat kLdEdgeFF(0x1.fffffe8p+127L);
constexpr ffloat kLdOverFF(0x1.ffffffp+127L);
static_assert(kLdBigFF.hi() == kFltInf && kLdBigFF.lo() == 0.0f, "a long double beyond FLT_MAX must convert to +inf");
static_assert(kLdNegBigFF.hi() == -kFltInf && kLdNegBigFF.lo() == 0.0f,
              "a long double below -FLT_MAX must convert to -inf");
static_assert(kLdEdgeFF.hi() == kFltMax && kLdEdgeFF.lo() == 0x1p+102f, "the low limb must survive next to FLT_MAX");
static_assert(kLdOverFF.hi() == kFltInf && kLdOverFF.lo() == 0.0f, "the tie above FLT_MAX must round to +inf");

#if TEST_LDBL_MAX_EXP > DBL_MAX_EXP
// The same edge of double, where long double reaches it: DBL_MAX + 2^969 rounds to
// DBL_MAX, DBL_MAX + 2^970 does not.
constexpr ddouble kLdEdgeDD(static_cast<long double>(kDblMax) + 0x1p+969L);
constexpr ddouble kLdOverDD(static_cast<long double>(kDblMax) + 0x1p+970L);
static_assert(kLdEdgeDD.hi() == kDblMax && kLdEdgeDD.lo() == 0x1p+969, "the low limb must survive next to DBL_MAX");
static_assert(kLdOverDD.hi() == kDblInf && kLdOverDD.lo() == 0.0, "the tie above DBL_MAX must round to +inf");
#endif // TEST_LDBL_MAX_EXP > DBL_MAX_EXP

// NaN stays NaN, with a zero low limb.
constexpr ffloat kLdNaNFF(static_cast<long double>(::cuda::std::numeric_limits<double>::quiet_NaN()));
constexpr ddouble kLdNaNDD(static_cast<long double>(::cuda::std::numeric_limits<double>::quiet_NaN()));
static_assert(kLdNaNFF.hi() != kLdNaNFF.hi() && kLdNaNFF.lo() == 0.0f,
              "a NaN long double must convert at compile time");
static_assert(kLdNaNDD.hi() != kLdNaNDD.hi() && kLdNaNDD.lo() == 0.0, "a NaN long double must convert at compile time");

// ============================== runtime ==============================

// Whatever the knob, an allowed conversion must produce what direct-init produces.
// The integer constructors are not constexpr, so these run.
TEST_HOST_DEVICE_FUNC void run_test()
{
  // int32 does not fit one float but does fit a float pair, so lo must carry the
  // remainder rather than being zeroed.
  const ::cuda::std::int32_t i32 = (1 << 24) + 1; // first int32 a float cannot hold
  const ffloat i32_direct{i32};
  const ffloat i32_implicit = i32;
  assert(i32_direct.hi() == i32_implicit.hi());
  assert(i32_direct.lo() == i32_implicit.lo());
  assert(i32_implicit.lo() != 0.0f);
  assert(static_cast<double>(i32_implicit.hi()) + static_cast<double>(i32_implicit.lo()) == 16777217.0);

  // Same story one width up: int64 beyond 2^53 needs the low limb of a double pair.
  const long long i64 = (1LL << 53) + 1;
  const ddouble i64_direct{i64};
  const ddouble i64_implicit = i64;
  assert(i64_direct.hi() == i64_implicit.hi());
  assert(i64_direct.lo() == i64_implicit.lo());
  assert(i64_implicit.lo() != 0.0);
  assert(i64_implicit.hi() + i64_implicit.lo() == 9007199254740993.0);

  // An integer that one limb already holds exactly must take the single-component path,
  // leaving lo untouched at zero rather than computing a residual that is always zero.
  // int32_t fits a double limb, so this is the shape of `fp64mp2 acc = 0;` in a hot loop.
  const ddouble i32_wide = i32;
  assert(i32_wide.hi() == 16777217.0);
  assert(i32_wide.lo() == 0.0);

  // Small integers must still be plainly usable as an accumulator seed.
  ddouble acc = 0;
  assert(acc.hi() == 0.0 && acc.lo() == 0.0);
  acc += 1;
  assert(acc.hi() == 1.0);

  // The explicit cast keeps both limbs at runtime too, matching the constexpr result.
  const double d       = 1.2345678901234567;
  const ffloat as_pair = static_cast<ffloat>(d);
  assert(as_pair.hi() == kCast.hi());
  assert(as_pair.lo() == kCast.lo());
  assert(as_pair.lo() != 0.0f);

  // Compound assignment with a double is the binary operator followed by an assignment:
  // a run-time double reaches the float pair with both limbs. Adding it as a float would
  // be off by the rounding error of that float, about 1e-8 here.
  volatile double unknown = d;
  const double rd         = unknown;
  ffloat sum(1.5f);
  sum += rd;
  const ffloat binary = ffloat(1.5f) + rd;
  assert(sum.hi() == binary.hi() && sum.lo() == binary.lo());
  const double err = static_cast<double>(sum.hi()) + static_cast<double>(sum.lo()) - (1.5 + rd);
  assert(err < 1e-12 && err > -1e-12);

  // The same for a 64-bit integer, which a float pair does not hold exactly either.
  ffloat isum(1.5f);
  isum += i64;
  const ffloat ibinary = ffloat(1.5f) + i64;
  assert(isum.hi() == ibinary.hi() && isum.lo() == ibinary.lo());

  // A literal is folded where it is written, in device code as well: no long double is
  // left for the device, which has none.
  const ffloat lit_ff = 1.2345678901234567_ff;
  assert(lit_ff.hi() == kLitFF.hi() && lit_ff.lo() == kLitFF.lo());
  const ddouble lit_dd = 0.1_dd;
  assert(lit_dd.hi() == kLitDD.hi() && lit_dd.lo() == kLitDD.lo());
  // ... and as an operand, the way a literal is usually written.
  const ddouble all_bits_dd = 1.0000000000000000001_dd;
  assert(all_bits_dd.hi() == kLitDDAllBits.hi() && all_bits_dd.lo() == kLitDDAllBits.lo());
  const ddouble sum_dd     = lit_dd + 1.0000000000000000001_dd;
  const ddouble sum_dd_ref = lit_dd + all_bits_dd;
  assert(sum_dd.hi() == sum_dd_ref.hi() && sum_dd.lo() == sum_dd_ref.lo());
}

// The rest is host-only, and NVRTC has no host functions.
#if !TEST_CUDA_COMPILER(NVRTC)

// A long double that is not a constant is a double in device code, and nvcc says so
// wherever one is used.
void run_long_double()
{
  volatile long double tenth_vol  = kLdTenth;
  volatile long double beyond_vol = kLdBeyond;
  volatile long double inf_vol    = static_cast<long double>(kDblInf);
  volatile long double nan_vol    = static_cast<long double>(::cuda::std::numeric_limits<double>::quiet_NaN());
  const long double tenth         = tenth_vol;
  const long double beyond        = beyond_vol;
  const long double inf           = inf_vol;
  const long double qnan          = nan_vol;

  // The same pairs as at compile time
  const ffloat tenth_ff(tenth);
  const ffloat tenth_ff_ref(static_cast<double>(tenth));
  assert(tenth_ff.hi() == tenth_ff_ref.hi() && tenth_ff.lo() == tenth_ff_ref.lo());
  const ddouble tenth_dd(tenth);
  assert(tenth_dd.hi() == kLitDD.hi() && tenth_dd.lo() == kLitDD.lo());
  // The low limb is what the high one leaves of the long double: all of it for the x87
  // format, the nearest double for binary128, nothing where long double is a double.
  assert(tenth_dd.lo() == static_cast<double>(tenth - static_cast<long double>(tenth_dd.hi())));
#  if TEST_LDBL_MANT_DIG > DBL_MANT_DIG
  assert(tenth_dd.lo() != 0.0);
#  endif // TEST_LDBL_MANT_DIG > DBL_MANT_DIG

  // A source beyond the range, an infinity and a NaN
  const ffloat beyond_ff(beyond);
  assert(beyond_ff.hi() == kFltInf && beyond_ff.lo() == 0.0f);
  assert(cuda::isinf(beyond_ff) && !cuda::isnan(beyond_ff));
  const ddouble beyond_dd(beyond);
  assert(beyond_dd.hi() == kDblInf && beyond_dd.lo() == 0.0);
  assert(cuda::isinf(beyond_dd) && !cuda::isnan(beyond_dd));
  const ddouble neg_beyond_dd(-beyond);
  assert(neg_beyond_dd.hi() == -kDblInf && neg_beyond_dd.lo() == 0.0);
  const ddouble inf_dd(inf);
  assert(inf_dd.hi() == kDblInf && inf_dd.lo() == 0.0);
  const ffloat neg_inf_ff(-inf);
  assert(neg_inf_ff.hi() == -kFltInf && neg_inf_ff.lo() == 0.0f);
  const ffloat nan_ff(qnan);
  assert(nan_ff.hi() != nan_ff.hi() && nan_ff.lo() == 0.0f);
  const ddouble nan_dd(qnan);
  assert(nan_dd.hi() != nan_dd.hi() && nan_dd.lo() == 0.0);

  // A long double operand of mixed arithmetic is converted to the pair the same way.
  // Before the constructor existed the operator was found and then failed on that
  // conversion.
  const ffloat three_ff(3.0f);
  const ffloat prod_ff     = three_ff * tenth;
  const ffloat prod_ff_ref = three_ff * tenth_ff;
  assert(prod_ff.hi() == prod_ff_ref.hi() && prod_ff.lo() == prod_ff_ref.lo());
  const ddouble three_dd(3.0);
  const ddouble sum_dd     = tenth + three_dd;
  const ddouble sum_dd_ref = tenth_dd + three_dd;
  assert(sum_dd.hi() == sum_dd_ref.hi() && sum_dd.lo() == sum_dd_ref.lo());

  // The compound forms follow the binary operators for a long double as well.
  ffloat acc_ff(3.0f);
  acc_ff *= tenth;
  assert(acc_ff.hi() == prod_ff.hi() && acc_ff.lo() == prod_ff.lo());
  ddouble acc_dd(3.0);
  acc_dd += tenth;
  const ddouble acc_dd_ref = three_dd + tenth;
  assert(acc_dd.hi() == acc_dd_ref.hi() && acc_dd.lo() == acc_dd_ref.lo());
}

#endif // !TEST_CUDA_COMPILER(NVRTC)

int main(int, char**)
{
  run_test();
  NV_IF_TARGET(NV_IS_HOST, (run_test();))
#if !TEST_CUDA_COMPILER(NVRTC)
  NV_IF_TARGET(NV_IS_HOST, (run_long_double();))
#endif // !TEST_CUDA_COMPILER(NVRTC)
  return 0;
}
