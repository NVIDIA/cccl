//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a host device math function

#include <cuda/iterator>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/random>

#include "test_macros.h"

struct zero_rng
{
  using result_type = cuda::std::uint32_t;
  TEST_HOST_DEVICE_FUNC result_type operator()()
  {
    return 0;
  }
  TEST_HOST_DEVICE_FUNC static constexpr result_type min()
  {
    return 0;
  }
  TEST_HOST_DEVICE_FUNC static constexpr result_type max()
  {
    return 0xffffffffu;
  }
};

TEST_HOST_DEVICE_FUNC void test_full_width()
{
  zero_rng rng;
  constexpr cuda::std::uint64_t half_domain = cuda::std::uint64_t{1} << 63;
  cuda::__feistel_bijection half(half_domain, rng);
  assert(half.size() == half_domain);
  cuda::__feistel_bijection full(half_domain + 1, rng);
  // Zero denotes the cardinality 2^64, which does not fit in cuda::std::uint64_t.
  assert(full.size() == 0);
  constexpr cuda::std::uint64_t inputs[] = {0, 1, 0xffffffff, 0x100000000, 0x8000000000000000, 0xffffffffffffffff};
  // Independent reference values for 24 balanced 32+32-bit Feistel rounds with zero keys.
  constexpr cuda::std::uint64_t expected[] = {
    0, 0x6f3cec1d76d7bbfb, 0xfb3c73cb4cd83b86, 0x6f8840e619c60aa7, 0x9a79f72b15b2e0b0, 0xfc2abe4796e72f97};
  for (int i = 0; i < 6; ++i)
  {
    assert(full(inputs[i]) == expected[i]);
  }
  cuda::__feistel_bijection largest(cuda::std::numeric_limits<cuda::std::uint64_t>::max(), rng);
  assert(largest.size() == 0);
  assert(largest(inputs[5]) == expected[5]);
}

TEST_HOST_DEVICE_FUNC void test()
{
  // Size is nearest power of two >= 256
  auto rng = cuda::std::philox4x64{};
  cuda::__feistel_bijection bijection(100, rng);
  assert(bijection.size() == 256);
  bijection = cuda::__feistel_bijection(256, rng);
  assert(bijection.size() == 256);
  bijection = cuda::__feistel_bijection(257, rng);
  assert(bijection.size() == 512);
  bijection = cuda::__feistel_bijection(1023, rng);
  assert(bijection.size() == 1024);
  bijection = cuda::__feistel_bijection(1024, rng);
  assert(bijection.size() == 1024);
  bijection = cuda::__feistel_bijection(1, rng);
  assert(bijection.size() == 256);
  bijection = cuda::__feistel_bijection(0, rng);
  assert(bijection.size() == 256);
}

int main(int, char**)
{
  test();
  test_full_width();
  return 0;
}
