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
// error: calling a __host__ __device__ function from a __host__ __device__ __tile__ function is not allowed

// philox_engine with a word size other than 32 or 64. mulhi and mullo are the high and low w bits of the 2w-bit
// product ([rand.eng.philox]/4), and discard() must carry between counter words. The expected 10000th values come
// from an independent implementation of [rand.eng.philox] with exact 128-bit products; the same implementation
// reproduces the 10000th values the standard gives for philox4x32 and philox4x64.

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/random>

#include "test_macros.h"

#if _CCCL_HAS_INT128()
using u128 = __uint128_t;

TEST_HOST_DEVICE_FUNC constexpr u128 u128_of(unsigned long long hi, unsigned long long lo)
{
  return (static_cast<u128>(hi) << 64) | lo;
}

TEST_HOST_DEVICE_FUNC constexpr u128 low_bits(int w)
{
  return w == 128 ? ~u128{0} : (u128{1} << w) - 1;
}

constexpr u128 k0 = u128_of(0xD2B74407B1CE6E93ull, 0xBB1E3779B97F4A7Dull);
constexpr u128 k1 = u128_of(0x9E3779B97F4A7C15ull, 0xF39CC0605CEDC835ull);
constexpr u128 k2 = u128_of(0xBB67AE8584CAA73Bull, 0x2A9E8B6A8F4A9C21ull);
#endif // _CCCL_HAS_INT128()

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
}

// discard() with an increment whose middle counter word is max() and an incoming carry: the counter must carry into
// the next word, as if set_counter had been called with the result of the addition.
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 bool test_discard_carry()
{
  using E = cuda::std::philox_engine<cuda::std::uint16_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>;

  // counter X = {X0, X1, X2, X3} = {0xFFFF, 0, 0, 0}; set_counter takes {X3, X2, X1, X0}
  E a;
  a.set_counter(cuda::std::array<cuda::std::uint16_t, 4>{0, 0, 0, 0xFFFF});
  // advance the counter by 0xFFFF0001 blocks: X0 + 1 carries, then X1 + 0xFFFF + 1 carries again
  a.discard(4ull * 0xFFFF0001ull);

  E b;
  b.set_counter(cuda::std::array<cuda::std::uint16_t, 4>{0, 1, 0, 0});
  for (int i = 0; i < 8; ++i)
  {
    assert(a() == b());
  }
  return true;
}

// the 100th value, cheap enough for constant evaluation
template <class Engine>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 bool test_100th(typename Engine::result_type expected)
{
  Engine e;
  typename Engine::result_type v{};
  for (int i = 0; i < 100; ++i)
  {
    v = e();
  }
  assert(v == expected);
  Engine d;
  d.discard(99);
  assert(d() == expected);
  return true;
}

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 bool test_constexpr()
{
  test_100th<cuda::std::philox_engine<cuda::std::uint32_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>>(25954);
  test_100th<cuda::std::philox_engine<cuda::std::uint32_t, 17, 4, 10, 0x1CD9E, 0x09E37, 0x1D251, 0x0BB67>>(82959);
  test_100th<cuda::std::philox_engine<cuda::std::uint64_t, 48, 2, 7, 0xD2B74407B1CEull, 0x9E3779B97F4Aull>>(
    167022092898594ull);
  test_100th<cuda::std::philox_engine<cuda::std::uint8_t, 5, 4, 6, 0x1B, 0x13, 0x17, 0x0D>>(16);
  test_discard_carry();
  return true;
}

TEST_HOST_DEVICE_FUNC void test()
{
  test_10000th<cuda::std::philox_engine<cuda::std::uint32_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>>(18067);
  test_10000th<cuda::std::philox_engine<cuda::std::uint64_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>>(18067);
  test_10000th<cuda::std::philox_engine<cuda::std::uint16_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>>(18067);
  test_10000th<cuda::std::philox_engine<cuda::std::uint64_t, 48, 2, 7, 0xD2B74407B1CEull, 0x9E3779B97F4Aull>>(
    263233395363462ull);
  test_10000th<cuda::std::philox_engine<cuda::std::uint8_t, 5, 4, 6, 0x1B, 0x13, 0x17, 0x0D>>(26);
  test_10000th<cuda::std::philox_engine<cuda::std::uint8_t, 8, 2, 10, 0xD2, 0x9E>>(72);
  test_10000th<cuda::std::philox_engine<cuda::std::uint32_t, 17, 4, 10, 0x1CD9E, 0x09E37, 0x1D251, 0x0BB67>>(66647);
  test_10000th<cuda::std::philox_engine<cuda::std::uint64_t, 63, 2, 10, 0x52B74407B1CE6E93ull, 0x1E3779B97F4A7C15ull>>(
    8777761477712785415ull);
  // the standard engines are unchanged
  test_10000th<cuda::std::philox4x32>(1955073260u);
  test_10000th<cuda::std::philox4x64>(3409172418970261260ull);

#if _CCCL_HAS_INT128()
  // __uint128_t words, wider than any native multiplication; the constants are reduced to w bits
  test_10000th<cuda::std::philox_engine<u128, 128, 2, 10, k0, k1>>(
    u128_of(0xa63a9085d9b8b6c6ull, 0x49beea8302e97a0eull));
  test_10000th<
    cuda::std::
      philox_engine<u128, 100, 4, 10, k0 & low_bits(100), k1 & low_bits(100), k1 & low_bits(100), k2 & low_bits(100)>>(
    u128_of(0x00000006c2147e42ull, 0x66b5c641352045a5ull));
#endif // _CCCL_HAS_INT128()

  test_discard_carry();
  test_constexpr();
#if TEST_STD_VER >= 2020
  static_assert(test_constexpr());
#endif // TEST_STD_VER >= 2020
}

int main(int, char**)
{
  test();
  return 0;
}
