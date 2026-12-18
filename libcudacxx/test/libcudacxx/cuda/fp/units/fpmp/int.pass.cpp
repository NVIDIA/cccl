// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: integer conversions of fp32mp2 (float-float) and fp64mp2
//  (double-double), at every accuracy level.
//
//  integer -> pair:
//    - The high limb is the integer rounded to nearest and the low limb the rest,
//      so the pair is the one the arithmetic produces for that value (hi + lo
//      rounds to hi) and compares equal to it: x == x * 1, and an int32_t gives
//      the pair its double does.
//    - Exact, round trip included, for the 32-bit types, for a 64-bit integer in
//      fp64mp2 and for one below 2^48 in fp32mp2. Covers the limb's precision
//      limit and the ends of each integer type, where the high limb rounds up to
//      2^31, 2^32, 2^63 or 2^64.
//    - All standard integer types (short/int/long/long long + unsigned) construct
//      and convert back, and same-width types agree with the fixed-width path.
//
//  pair -> integer:
//    - Truncates the value of the pair toward zero, for either sign of the low
//      limb: 19.99999991... is {20.0, -8.77e-8} and gives 19, and 2^24 - 0.75 is
//      {2^24, -0.75} and gives 2^24 - 1.
//    - Covers a high limb of 2^31, 2^32, 2^63 or 2^64 under a pair the integer
//      type still holds: {2^63, -1} is INT64_MAX.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "test_macros.h"

using ffloat = cuda::fp32mp2;

#if _CCCL_HAS_INT128()
// 128-bit integer construction and conversion are deliberately deleted: they would
// silently truncate to 64 bits. Verify fp32mp2 neither constructs from nor converts
// to __int128 while the standard integer widths remain usable.
static_assert(!::cuda::std::is_constructible_v<ffloat, __int128_t>, "");
static_assert(!::cuda::std::is_constructible_v<ffloat, __uint128_t>, "");
static_assert(!::cuda::std::is_constructible_v<__int128_t, ffloat>, "");
static_assert(!::cuda::std::is_constructible_v<__uint128_t, ffloat>, "");
static_assert(::cuda::std::is_constructible_v<ffloat, int64_t>, "");
static_assert(::cuda::std::is_constructible_v<int64_t, ffloat>, "");
#endif // _CCCL_HAS_INT128()

#if _CCCL_FPMP_FP128_ENABLE == 1
// Unlike the single-double emulated types (fpemu), the double-double fp64mp2 has
// enough mantissa (~106 bits) to hold a 128-bit float, so quad construction and
// conversion are deliberately SUPPORTED (not deleted). __fpmp_fp128 is __float128
// wherever _CCCL_HAS_FLOAT128() and long double on IEEE-128 long double platforms.
static_assert(::cuda::std::is_constructible_v<cuda::fp64mp2, cuda::__fpmp_fp128>, "");
static_assert(::cuda::std::is_constructible_v<cuda::__fpmp_fp128, cuda::fp64mp2>, "");
#  if _CCCL_FPMP_HAS_IEC_FLOAT128 == 1
// GCC's _Float128 is often a second binary128 type (distinct from __fpmp_fp128
// on both x86 __float128 and aarch64 long double). The extra members cover that
// spelling; when the types coincide these asserts still hold via __fpmp_fp128.
static_assert(::cuda::std::is_constructible_v<cuda::fp64mp2, _Float128>, "");
static_assert(::cuda::std::is_constructible_v<_Float128, cuda::fp64mp2>, "");
#  endif // _CCCL_FPMP_HAS_IEC_FLOAT128 == 1

// fp32mp2 carries ~48 bits, fewer than a double, so quad is not its interchange
// type: both directions are deliberately deleted, like the 128-bit integers above.
// Without the deletions the constructor would report an ambiguity and the
// conversion would silently route through operator double().
static_assert(!::cuda::std::is_constructible_v<ffloat, cuda::__fpmp_fp128>, "");
static_assert(!::cuda::std::is_constructible_v<cuda::__fpmp_fp128, ffloat>, "");
#  if _CCCL_FPMP_HAS_IEC_FLOAT128 == 1
static_assert(!::cuda::std::is_constructible_v<ffloat, _Float128>, "");
static_assert(!::cuda::std::is_constructible_v<_Float128, ffloat>, "");
#  endif // _CCCL_FPMP_HAS_IEC_FLOAT128 == 1
// The double image stays reachable, spelled out.
static_assert(::cuda::std::is_constructible_v<cuda::__fpmp_fp128, double>, "");
#endif // _CCCL_FPMP_FP128_ENABLE == 1

// The pair of an integer: hi + lo rounds to hi, as for a pair the arithmetic produced, and
// a multiplication by one returns the same limbs. Where the pair holds the integer exactly,
// the high limb is the integer rounded to nearest and the conversion back returns it.
template <class MP2, class L, class Int>
TEST_HOST_DEVICE_FUNC void check_from_integer(Int v, bool exact)
{
  MP2 x(v);
  assert(x.hi() + x.lo() == x.hi());
  assert(x * L(1) == x);
  if (exact)
  {
    assert(x.hi() == static_cast<L>(v));
    assert(static_cast<Int>(x) == v);
  }
  if constexpr (sizeof(Int) == 4)
  {
    // an int32_t or uint32_t is a double exactly
    assert(x == MP2(static_cast<double>(v)));
  }
}

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_from_integer()
{
  using ::cuda::std::int32_t;
  using ::cuda::std::int64_t;
  using ::cuda::std::uint32_t;
  using ::cuda::std::uint64_t;
  constexpr bool fp32 = sizeof(L) == 4;

  // INT32_MIN is spelled -2147483647 - 1 because -2147483648 is unary minus on a literal too
  // large for int, which MSVC types as unsigned long and then rejects as a narrowing conversion.
  {
    int32_t vals[] = {
      0,           1,
      -1,          42,
      -42,         16777215,
      16777216,    16777217,
      16777219, // a tie under an odd float: {2^24 + 4, -1}
      -16777215,   -16777216,
      -16777217,   -16777219,
      33554435, // {2^25 + 4, -1}
      -33554435,
      2147483615, // 2^31 - 33: the float below 2^31
      2147483616, // 2^31 - 32: a tie, the float is 2^31
      2147483647, // {2^31, -1}
      -2147483647, -2147483647 - 1};
    for (int32_t v : vals)
    {
      check_from_integer<MP2, L>(v, true);
    }
    assert(MP2(int32_t{2147483647}).lo() == (fp32 ? L(-1) : L(0)));
    assert(MP2(int32_t{33554435}).lo() == (fp32 ? L(-1) : L(0)));
  }
  {
    uint32_t vals[] = {
      0u,
      1u,
      42u,
      16777215u,
      16777216u,
      16777217u,
      16777219u,
      33554435u,
      2147483647u,
      2147483648u,
      4294967167u, // 2^32 - 129: the float below 2^32
      4294967168u, // 2^32 - 128: a tie, the float is 2^32
      4294967295u}; // {2^32, -1}
    for (uint32_t v : vals)
    {
      check_from_integer<MP2, L>(v, true);
    }
    assert(MP2(uint32_t{4294967295u}).lo() == (fp32 ? L(-1) : L(0)));
  }
  {
    int64_t max    = ::cuda::std::numeric_limits<int64_t>::max();
    int64_t min    = ::cuda::std::numeric_limits<int64_t>::min();
    int64_t one    = 1;
    int64_t vals[] = {
      0,
      -1,
      (one << 24) + 3,
      (one << 25) + 3,
      -(one << 25) - 3,
      (one << 47) + (one << 23) + 1,
      (one << 48) - 1,
      (one << 53) + 1,
      (one << 53) + 3, // {2^53 + 4, -1} in fp64mp2
      (one << 54) + 3,
      -(one << 54) - 3,
      (one << 60) + (one << 36) - 1, // fp32mp2: the low limb rounds up to half an ulp of an even float
      (one << 60) + (one << 37) + (one << 36) - 1, // fp32mp2: ... of an odd float
      (one << 62) + (one << 9) + 1,
      max - 512, // 2^63 - 513: the double below 2^63
      max - 511, // 2^63 - 512: a tie, the double is 2^63
      max, // {2^63, -1}
      min + 1,
      min};
    for (int64_t v : vals)
    {
      check_from_integer<MP2, L>(v, !fp32 || (v < (one << 48) && v > -(one << 48)));
    }
    assert(MP2(max).hi() == L(0x1p63f) && MP2(max).lo() == L(-1));
    assert(MP2(min + 1).hi() == L(-0x1p63f) && MP2(min + 1).lo() == L(1));
    assert(MP2(min).hi() == L(-0x1p63f) && MP2(min).lo() == L(0));
    if constexpr (fp32)
    {
      MP2 even((one << 60) + (one << 36) - 1);
      MP2 odd((one << 60) + (one << 37) + (one << 36) - 1);
      assert(even.hi() == L(0x1p60f) && even.lo() == L(0x1p36f));
      assert(odd.hi() == L(0x1.000004p60f) && odd.lo() == L(-0x1p36f));
    }
  }
  {
    uint64_t max    = ::cuda::std::numeric_limits<uint64_t>::max();
    uint64_t one    = 1;
    uint64_t vals[] = {
      0u,
      (one << 25) + 3,
      (one << 48) - 1,
      (one << 53) + 3,
      (one << 54) + 3,
      (one << 63) - 1,
      one << 63,
      (one << 63) + 1,
      (one << 63) + (one << 10) + 1,
      max - 1024, // 2^64 - 1025: the double below 2^64
      max - 1023, // 2^64 - 1024: a tie, the double is 2^64
      max - 1, // {2^64, -2}
      max}; // {2^64, -1}
    for (uint64_t v : vals)
    {
      check_from_integer<MP2, L>(v, !fp32 || v < (one << 48));
    }
    assert(MP2(max).hi() == L(0x1p64f) && MP2(max).lo() == L(-1));
    assert(MP2(max - 1).hi() == L(0x1p64f) && MP2(max - 1).lo() == L(-2));
    assert(MP2((one << 63) - 1).hi() == L(0x1p63f) && MP2((one << 63) - 1).lo() == L(-1));
  }
}

template <class MP2, class L, class Int>
TEST_HOST_DEVICE_FUNC void check_to_integer(L hi, L lo, Int expect)
{
  assert(static_cast<Int>(MP2(hi, lo)) == expect);
}

// Pairs given by their limbs: p is the limb's precision, so that 2^p is the first high limb
// whose low limb can have a fraction of the other sign.
template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_to_integer()
{
  using ::cuda::std::int32_t;
  using ::cuda::std::int64_t;
  using ::cuda::std::uint32_t;
  using ::cuda::std::uint64_t;
  constexpr bool fp32 = sizeof(L) == 4;
  int64_t one         = 1;
  int64_t max64       = ::cuda::std::numeric_limits<int64_t>::max();
  int64_t min64       = ::cuda::std::numeric_limits<int64_t>::min();
  uint64_t umax64     = ::cuda::std::numeric_limits<uint64_t>::max();
  L two_p             = fp32 ? L(0x1p24f) : L(0x1p53);
  int64_t two_p_i     = one << (fp32 ? 24 : 53);

  // around 2^p, each sign of each limb
  check_to_integer<MP2, L, int64_t>(two_p, L(-0.75), two_p_i - 1);
  check_to_integer<MP2, L, int64_t>(two_p, L(0.75), two_p_i);
  check_to_integer<MP2, L, int64_t>(-two_p, L(0.75), -two_p_i + 1);
  check_to_integer<MP2, L, int64_t>(-two_p, L(-0.75), -two_p_i);
  check_to_integer<MP2, L, int64_t>(two_p, L(-0x1p-20f), two_p_i - 1);
  check_to_integer<MP2, L, int64_t>(two_p, L(-1), two_p_i - 1);
  check_to_integer<MP2, L, int64_t>(L(4) * two_p, L(-1.5), 4 * two_p_i - 2);
  check_to_integer<MP2, L, int64_t>(L(-4) * two_p, L(1.5), -4 * two_p_i + 2);
  check_to_integer<MP2, L, uint64_t>(two_p, L(-0.75), static_cast<uint64_t>(two_p_i - 1));
  check_to_integer<MP2, L, uint64_t>(two_p, L(0.75), static_cast<uint64_t>(two_p_i));
  check_to_integer<MP2, L, uint64_t>(L(4) * two_p, L(-1.5), static_cast<uint64_t>(4 * two_p_i - 2));
  if constexpr (fp32)
  {
    check_to_integer<MP2, L, int32_t>(two_p, L(-0.75), 16777215);
    check_to_integer<MP2, L, int32_t>(-two_p, L(0.75), -16777215);
    check_to_integer<MP2, L, int32_t>(-two_p, L(-0.75), -16777216);
    check_to_integer<MP2, L, int32_t>(L(2e7f), L(-0.75), 19999999);
    check_to_integer<MP2, L, uint32_t>(two_p, L(-0.75), 16777215u);
    check_to_integer<MP2, L, uint32_t>(L(2e7f), L(-0.75), 19999999u);
  }

  // the ends of int32_t and uint32_t
  check_to_integer<MP2, L, int32_t>(L(0x1p31f), L(-0.5), 2147483647);
  check_to_integer<MP2, L, int32_t>(L(0x1p31f), L(-1), 2147483647);
  check_to_integer<MP2, L, int32_t>(L(0x1p31f), L(-64), 2147483584);
  check_to_integer<MP2, L, int32_t>(L(-0x1p31f), L(0.5), -2147483647);
  check_to_integer<MP2, L, int32_t>(L(-0x1p31f), L(0), -2147483647 - 1);
  check_to_integer<MP2, L, int32_t>(L(-0x1p31f), L(-0.5), -2147483647 - 1);
  check_to_integer<MP2, L, uint32_t>(L(0x1p31f), L(-0.5), 2147483647u);
  check_to_integer<MP2, L, uint32_t>(L(0x1p31f), L(0.5), 2147483648u);
  check_to_integer<MP2, L, uint32_t>(L(0x1p32f), L(-0.5), 4294967295u);
  check_to_integer<MP2, L, uint32_t>(L(0x1p32f), L(-1), 4294967295u);
  check_to_integer<MP2, L, uint32_t>(L(0x1p32f), L(-128), 4294967168u);

  // the ends of int64_t and uint64_t
  check_to_integer<MP2, L, int64_t>(L(0x1p63f), L(-0.5), max64);
  check_to_integer<MP2, L, int64_t>(L(0x1p63f), L(-1), max64);
  check_to_integer<MP2, L, int64_t>(L(0x1p63f), L(-1024), max64 - 1023);
  check_to_integer<MP2, L, int64_t>(L(-0x1p63f), L(0.5), min64 + 1);
  check_to_integer<MP2, L, int64_t>(L(-0x1p63f), L(1024), min64 + 1024);
  check_to_integer<MP2, L, int64_t>(L(-0x1p63f), L(0), min64);
  check_to_integer<MP2, L, int64_t>(L(-0x1p63f), L(-0.5), min64);
  check_to_integer<MP2, L, uint64_t>(L(0x1p63f), L(-0.5), static_cast<uint64_t>(max64));
  check_to_integer<MP2, L, uint64_t>(L(0x1p63f), L(0.5), static_cast<uint64_t>(max64) + 1);
  check_to_integer<MP2, L, uint64_t>(L(0x1p63f), L(1024), static_cast<uint64_t>(max64) + 1025);
  check_to_integer<MP2, L, uint64_t>(L(0x1.8p63f), L(-0.5), (static_cast<uint64_t>(3) << 62) - 1);
  check_to_integer<MP2, L, uint64_t>(L(0x1p64f), L(-0.5), umax64);
  check_to_integer<MP2, L, uint64_t>(L(0x1p64f), L(-1), umax64);
  check_to_integer<MP2, L, uint64_t>(L(0x1p64f), L(-1024), umax64 - 1023);

  // the same through the arithmetic and the constructor from double
  assert(static_cast<int64_t>(MP2(two_p) - MP2(L(0.75))) == two_p_i - 1);
  assert(static_cast<int64_t>(MP2(L(0.75)) - MP2(two_p)) == -two_p_i + 1);
  assert(static_cast<int32_t>(MP2(19999999.25)) == 19999999);
  assert(static_cast<int64_t>(MP2(-19999999.25)) == -19999999);
  assert(static_cast<uint32_t>(MP2(19999999.25)) == 19999999u);
  assert(static_cast<int64_t>(MP2(max64) - MP2(L(0.5))) == max64 - 1);
  assert(static_cast<uint64_t>(MP2(umax64) - MP2(L(0.5))) == umax64 - 1);
  assert(static_cast<int64_t>(MP2(L(0x1p62f)) * L(2) - L(1)) == max64);
  assert(static_cast<uint64_t>(MP2(L(0x1p63f)) * L(2) - L(1)) == umax64);
}

TEST_HOST_DEVICE_FUNC void run_test()
{
  using ::cuda::std::int32_t;
  using ::cuda::std::int64_t;
  using ::cuda::std::uint32_t;

  // All standard integer types construct and convert back; long / long long
  // must agree with the fixed-width int64_t path.
  {
    const long long vals[] = {0, 1, -1, 42, -42, 65535, -65536, 1048576, -1048576};
    for (long long v : vals)
    {
      const short s      = static_cast<short>(v % 30000);
      const int i        = static_cast<int>(v);
      const long l       = static_cast<long>(v);
      const long long l2 = v;

      assert(static_cast<short>(ffloat(s)) == s && static_cast<int>(ffloat(i)) == i && static_cast<long>(ffloat(l)) == l
             && static_cast<long long>(ffloat(l2)) == l2
             && static_cast<long long>(ffloat(l2)) == static_cast<int64_t>(ffloat(static_cast<int64_t>(v))));

      if (v >= 0)
      {
        const unsigned int ui        = static_cast<unsigned int>(v);
        const unsigned long ul       = static_cast<unsigned long>(v);
        const unsigned long long ull = static_cast<unsigned long long>(v);
        assert(static_cast<unsigned int>(ffloat(ui)) == ui && static_cast<unsigned long>(ffloat(ul)) == ul
               && static_cast<unsigned long long>(ffloat(ull)) == ull);
      }
    }
  }

  // Truncation toward zero.
  {
    const double vals[]    = {2.7, 2.3, -2.7, -2.3, 0.9, -0.9};
    const int32_t expect[] = {2, 2, -2, -2, 0, 0};
    for (int i = 0; i < 6; ++i)
    {
      ffloat x(vals[i]);
      assert(static_cast<int32_t>(x) == expect[i]);
    }
  }

  // Negative low part: hi+lo must be summed before truncation.
  {
    const double vals[] = {
      1.9999999123341809E+01,
      9.999999523162842E+00,
      1.9999998807907104E+00,
      9.9999999E+01,
      1.23E+02,
      1.234567890123E+02,
      -1.9999999123341809E+01,
      -9.999999523162842E+00,
      2.9999999E+00,
      -2.9999999E+00,
    };
    const int32_t expect[] = {19, 9, 1, 99, 123, 123, -19, -9, 2, -2};
    for (int i = 0; i < 10; ++i)
    {
      ffloat x(vals[i]);
      assert(static_cast<int32_t>(x) == expect[i]);
    }
  }
}

TEST_HOST_DEVICE_FUNC void test()
{
  run_test();
  test_from_integer<cuda::fp32mp2_low, float>();
  test_from_integer<cuda::fp32mp2, float>();
  test_from_integer<cuda::fp32mp2_high, float>();
  test_from_integer<cuda::fp64mp2_low, double>();
  test_from_integer<cuda::fp64mp2, double>();
  test_from_integer<cuda::fp64mp2_high, double>();
  test_to_integer<cuda::fp32mp2_low, float>();
  test_to_integer<cuda::fp32mp2, float>();
  test_to_integer<cuda::fp32mp2_high, float>();
  test_to_integer<cuda::fp64mp2_low, double>();
  test_to_integer<cuda::fp64mp2, double>();
  test_to_integer<cuda::fp64mp2_high, double>();
}

#if _CCCL_FPMP_FP128_ENABLE == 1 && _CCCL_FPMP_HAS_IEC_FLOAT128 == 1
// Host-only: nvcc rejects _Float128 in device code below sm_100, and the extra
// conversion members are host functions there anyway.
void run_iec_float128()
{
  // 1 + 2^-80 is exact in binary128 and in fp64mp2 (~104 bits), but not in
  // double. A conversion that kept only hi would round-trip to 1.
  const _Float128 q = static_cast<_Float128>(1) + static_cast<_Float128>(0x1p-80);
  const cuda::fp64mp2 x(q);
  assert(x.lo() != 0);
  assert(static_cast<_Float128>(x) == q);
  const cuda::fp64mp2 y = x / cuda::fp64mp2(static_cast<_Float128>(1));
  assert(static_cast<_Float128>(y) == q);
}
#endif // _CCCL_FPMP_FP128_ENABLE == 1 && _CCCL_FPMP_HAS_IEC_FLOAT128 == 1

int main(int, char**)
{
  test();
#if _CCCL_FPMP_FP128_ENABLE == 1 && _CCCL_FPMP_HAS_IEC_FLOAT128 == 1
  NV_IF_TARGET(NV_IS_HOST, (run_iec_float128();))
#endif // _CCCL_FPMP_FP128_ENABLE == 1 && _CCCL_FPMP_HAS_IEC_FLOAT128 == 1

  return 0;
}
