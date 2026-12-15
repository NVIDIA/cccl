// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: the free conversion functions __float2double, __int2double,
//  __uint2double, __ll2double and __ull2double.
//
//  These functions have no fpemu argument to dispatch on, and the packed (fpemu)
//  and unpacked (fpemu_unpacked) overloads would differ in their return type
//  alone, so the result type is the explicit template argument:
//
//    cuda::fp64emu_high          a = cuda::__int2double<cuda::fp64emu_high>(5);
//    cuda::fp64emu_unpacked_low  b = cuda::__ll2double<cuda::fp64emu_unpacked_low>(5ll);
//
//  Verifies, for both representations and every accuracy level, that each call is
//  unambiguous, returns exactly the requested type, and yields the same value as
//  the converting constructor of that type (and, for the correctly rounded high
//  accuracy, the same value as the native cast to double).
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// fpemu helpers are host/device functions and are not supported in tile mode.

#include <cuda/fpemu>
#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include "test_macros.h"

TEST_HOST_DEVICE_FUNC bool same_bits(double a, double b)
{
  return cuda::std::bit_cast<uint64_t>(a) == cuda::std::bit_cast<uint64_t>(b);
}

// One overload per free function, so that the checks below can be written once.
template <class Fp>
TEST_HOST_DEVICE_FUNC Fp convert(float v)
{
  return cuda::__float2double<Fp>(v);
}
template <class Fp>
TEST_HOST_DEVICE_FUNC Fp convert(int32_t v)
{
  return cuda::__int2double<Fp>(v);
}
template <class Fp>
TEST_HOST_DEVICE_FUNC Fp convert(uint32_t v)
{
  return cuda::__uint2double<Fp>(v);
}
template <class Fp>
TEST_HOST_DEVICE_FUNC Fp convert(int64_t v)
{
  return cuda::__ll2double<Fp>(v);
}
template <class Fp>
TEST_HOST_DEVICE_FUNC Fp convert(uint64_t v)
{
  return cuda::__ull2double<Fp>(v);
}

template <class Fp>
inline constexpr bool is_high_accuracy_v =
  cuda::std::is_same_v<Fp, cuda::fp64emu_high> || cuda::std::is_same_v<Fp, cuda::fp64emu_unpacked_high>;

template <class Fp, class T>
TEST_HOST_DEVICE_FUNC void check(T v)
{
  static_assert(cuda::std::is_same_v<decltype(convert<Fp>(v)), Fp>);

  const Fp via_free = convert<Fp>(v);
  const Fp via_ctor(v);
  assert(same_bits(static_cast<double>(via_free), static_cast<double>(via_ctor)));

  if constexpr (is_high_accuracy_v<Fp>)
  {
    // Correctly rounded, so it must agree with the native conversion, including the
    // round-to-nearest-even cases of the 64-bit integers above 2^53.
    assert(same_bits(static_cast<double>(via_free), static_cast<double>(v)));
  }
}

template <class Fp, class T, int N>
TEST_HOST_DEVICE_FUNC void check_all(const T (&vals)[N])
{
  for (int i = 0; i < N; i++)
  {
    check<Fp>(vals[i]);
  }
}

template <class Fp>
TEST_HOST_DEVICE_FUNC void test_type()
{
  const float float_vals[] = {
    0.0f, 1.0f, -1.0f, 0.5f, 2.5f, -2.5f, 3.14159274f, 123456.789f, 1e-30f, -1e-30f, 3.0e38f, -3.0e38f, 1.17549435e-38f};
  check_all<Fp>(float_vals);

  const int32_t int32_vals[] = {0, 1, -1, 12345678, -12345678, INT32_MAX, INT32_MIN, INT32_MIN + 1};
  check_all<Fp>(int32_vals);

  const uint32_t uint32_vals[] = {0u, 1u, 12345678u, 0x80000000u, UINT32_MAX};
  check_all<Fp>(uint32_vals);

  const int64_t int64_vals[] = {
    0,
    1,
    -1,
    int64_t{INT32_MAX} + 1,
    int64_t{INT32_MIN} - 1,
    (int64_t{1} << 53) - 1,
    (int64_t{1} << 53),
    (int64_t{1} << 53) + 1, // not representable: rounds to even
    -(int64_t{1} << 53) - 1,
    123456789012345,
    INT64_MAX,
    INT64_MIN,
  };
  check_all<Fp>(int64_vals);

  const uint64_t uint64_vals[] = {
    0u,
    1u,
    uint64_t{UINT32_MAX} + 1,
    (uint64_t{1} << 53) - 1,
    (uint64_t{1} << 53) + 1, // not representable: rounds to even
    (uint64_t{1} << 63),
    9999999999999999u,
    UINT64_MAX - 1,
    UINT64_MAX,
  };
  check_all<Fp>(uint64_vals);
}

TEST_HOST_DEVICE_FUNC void test()
{
  // fp64emu is fpemu<double, def> and def == high, so it is the same type as fp64emu_high.
  static_assert(cuda::std::is_same_v<cuda::fp64emu, cuda::fp64emu_high>);

  test_type<cuda::fp64emu_high>();
  test_type<cuda::fp64emu_mid>();
  test_type<cuda::fp64emu_low>();

  test_type<cuda::fp64emu_unpacked_high>();
  test_type<cuda::fp64emu_unpacked_mid>();
  test_type<cuda::fp64emu_unpacked_low>();

  // The exact snippet from the bug report, with the result type spelled out.
  cuda::fp64emu a                = cuda::__int2double<cuda::fp64emu>(5);
  cuda::fpemu_unpacked<double> b = cuda::__ll2double<cuda::fpemu_unpacked<double>>(5ll);
  assert(static_cast<double>(a) == 5.0);
  assert(static_cast<double>(b) == 5.0);
}

int main(int, char**)
{
  test();

  return 0;
}
