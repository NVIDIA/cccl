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

#include <cuda/__random/quadratic_bijection.h>
#include <cuda/__random/random_bijection.h>
#include <cuda/std/__algorithm/adjacent_find.h>
#include <cuda/std/__algorithm/fill_n.h>
#include <cuda/std/__algorithm/sort.h>
#include <cuda/std/cassert>
#include <cuda/std/limits>
#include <cuda/std/random>

#include "test_macros.h"

template <class Bijection>
TEST_HOST_DEVICE_FUNC void test_size()
{
  // Size is nearest power of two >= 256
  auto rng = cuda::std::philox4x64{};
  Bijection bijection(100, rng);
  assert(bijection.size() == 256);
  bijection = Bijection(256, rng);
  assert(bijection.size() == 256);
  bijection = Bijection(257, rng);
  assert(bijection.size() == 512);
  bijection = Bijection(1023, rng);
  assert(bijection.size() == 1024);
  bijection = Bijection(1024, rng);
  assert(bijection.size() == 1024);
  bijection = Bijection(1, rng);
  assert(bijection.size() == 256);
  bijection = Bijection(0, rng);
  assert(bijection.size() == 256);
  bijection = Bijection(uint64_t{1} << 32, rng);
  assert(bijection.size() == uint64_t{1} << 32);
  bijection = Bijection((uint64_t{1} << 32) + 1, rng);
  assert(bijection.size() == uint64_t{1} << 33);
  // 2^64 wraps
  bijection = Bijection((uint64_t{1} << 63) + 1, rng);
  assert(bijection.size() == 0);
}

// Every power of two domain up to 2^12 and the sizes around it are permuted
template <class Bijection>
TEST_HOST_DEVICE_FUNC void test_is_bijection()
{
  auto rng = cuda::std::philox4x64{};
  bool seen[4097];
  for (uint64_t base = 2; base <= (1ull << 12); base *= 2)
  {
    for (uint64_t n : {(base - 1), base, (base + 1)})
    {
      cuda::random_bijection<uint64_t, Bijection> bijection(n, rng);
      cuda::std::fill_n(seen, n, false);
      for (uint64_t i = 0; i < n; ++i)
      {
        const uint64_t out = bijection(i);
        assert(out < n);
        assert(!seen[out]);
        seen[out] = true;
      }
    }
  }
}

// Test a few samples for larger bit counts
template <class Bijection>
TEST_HOST_DEVICE_FUNC void test_wide()
{
  auto rng = cuda::std::philox4x64{};
  for (uint64_t bits = 12; bits <= 64; ++bits)
  {
    const uint64_t n = (bits == 64) ? cuda::std::numeric_limits<uint64_t>::max() : ((1ull << bits) + 1);
    cuda::random_bijection<uint64_t, Bijection> bijection(n, rng);
    constexpr uint64_t num_samples = 32;
    uint64_t outputs[num_samples];
    constexpr uint64_t half = num_samples / 2;
    for (uint64_t i = 0; i < half; ++i)
    {
      outputs[i] = bijection(i);
      assert(outputs[i] < n);
    }
    for (uint64_t i = 0; i < half; ++i)
    {
      outputs[half + i] = bijection(n - 1 - i);
      assert(outputs[half + i] < n);
    }
    cuda::std::sort(outputs, outputs + num_samples);
    assert(cuda::std::adjacent_find(outputs, outputs + num_samples) == outputs + num_samples);
  }
}

int main(int, char**)
{
  test_size<cuda::__quadratic_bijection>();
  test_size<cuda::__quadratic_bijection_small>();
  test_is_bijection<cuda::__quadratic_bijection>();
  test_is_bijection<cuda::__quadratic_bijection_small>();
  test_wide<cuda::__quadratic_bijection>();
  test_wide<cuda::__quadratic_bijection_small>();
  return 0;
}
