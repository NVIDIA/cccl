//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// seed_seq allocates with new[], which tile mode does not support (same as lcg.pass.cpp)

// linear_congruential_engine with m == 0 (the modulus is 2^w, [rand.eng.lcong]/3) and with parameters for which
// a * x + c does not fit in result_type and Schrage's algorithm does not apply. The 10000th values come from an
// independent computation with exact 128-bit arithmetic.

#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/random>

#include "test_macros.h"

template <class Engine>
TEST_HOST_DEVICE_FUNC void test_10000th(typename Engine::result_type expected)
{
  Engine e;
  typename Engine::result_type v{};
  for (int i = 0; i < 10000; ++i)
  {
    v = e();
  }
  assert(v == expected);

  // discard must land on the same value
  Engine d;
  d.discard(9999);
  assert(d() == expected);

  // discard in pieces, including 0
  Engine p;
  p.discard(0);
  p.discard(1);
  p.discard(4998);
  p.discard(5000);
  assert(p() == expected);
}

// seed(seed_seq&) with m == 0 takes S mod 2^w ([rand.eng.lcong]/8)
TEST_HOST_DEVICE_FUNC void test_seed_seq_m0()
{
  {
    cuda::std::seed_seq q{1u, 2u, 3u};
    cuda::std::uint32_t ar[5] = {};
    q.generate(ar, ar + 5);
    const cuda::std::uint64_t s = ar[3] + (static_cast<cuda::std::uint64_t>(ar[4]) << 32);

    cuda::std::linear_congruential_engine<cuda::std::uint64_t, 6364136223846793005ull, 1442695040888963407ull, 0> e(q);
    assert(e() == 6364136223846793005ull * s + 1442695040888963407ull);
  }
  {
    cuda::std::seed_seq q{4u, 5u};
    cuda::std::uint32_t ar[4] = {};
    q.generate(ar, ar + 4);

    cuda::std::linear_congruential_engine<cuda::std::uint32_t, 1664525u, 1013904223u, 0> e(q);
    assert(e() == static_cast<cuda::std::uint32_t>(1664525u * ar[3] + 1013904223u));
  }
}

TEST_HOST_DEVICE_FUNC void test()
{
  // m == 0
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint32_t, 1664525u, 1013904223u, 0>>(4089345937u);
  test_10000th<
    cuda::std::linear_congruential_engine<cuda::std::uint64_t, 6364136223846793005ull, 1442695040888963407ull, 0>>(
    4650432495379556241ull);
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint16_t, 25173, 13849, 0>>(17841);
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint8_t, 5, 3, 0>>(145);

  // a * x + c overflows and Schrage's algorithm does not apply
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint32_t, 2147483649u, 0, 4294967291u>>(4005854997u);
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint64_t,
                                                     999999999999999999ull,
                                                     999999999999999997ull,
                                                     1000000000000000009ull>>(302017526282407952ull);
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint64_t, 4294967311ull, 0, 9223372036854775783ull>>(
    6627707967173237935ull);

  // a * x + c fits, but discard used to square values up to m in 64 bits
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint64_t, 3, 1, 5000000000000000000ull>>(
    2247157809828300001ull);

  // even moduli that are not powers of two: a * x + c must not be computed with wrapping arithmetic
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint64_t, 2, 0, 9223372036854775810ull>>(
    9223372036854513666ull);
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint64_t,
                                                     6364136223846793005ull,
                                                     1442695040888963407ull,
                                                     18446744073709551614ull>>(610852608410523033ull);
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint32_t, 2147483649u, 1, 4294967294u>>(524287u);

  // moduli above 2^32 that need the reciprocal-based reduction: m just above 2^32, m below and above 2^63, m near 2^64
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint64_t, 123456789ull, 987654321ull, 4294967311ull>>(
    2569569716ull);
  test_10000th<
    cuda::std::linear_congruential_engine<cuda::std::uint64_t, 555666287370ull, 3037000493ull, 1000000000039ull>>(
    682185750120ull);
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint64_t,
                                                     6364136223846793005ull,
                                                     1442695040888963407ull,
                                                     9223372036854775837ull>>(4872734681426551150ull);
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint64_t,
                                                     6364136223846793005ull,
                                                     1442695040888963407ull,
                                                     18446744073709551557ull>>(7296185396979924818ull);
  // a power of two above 2^32, where discard reduces with a mask
  test_10000th<cuda::std::linear_congruential_engine<cuda::std::uint64_t, 3, 5, 1099511627776ull>>(443955120993ull);

  // unchanged
  test_10000th<cuda::std::minstd_rand>(399268537u);
  test_10000th<cuda::std::minstd_rand0>(1043618065u);

  test_seed_seq_m0();
}

int main(int, char**)
{
  test();
  return 0;
}
