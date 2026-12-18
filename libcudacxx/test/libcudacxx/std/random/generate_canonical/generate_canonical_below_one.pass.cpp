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

// generate_canonical returns a value in [0, 1) ([rand.util.canonical]) even when S / R^k rounds to 1 (LWG 2524),
// so distributions built on it, such as exponential_distribution, stay finite.

#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/random>

#include "test_macros.h"

// a generator that always returns the same value
template <class UInt, UInt Value>
struct const_gen
{
  using result_type = UInt;
  TEST_HOST_DEVICE_FUNC static constexpr result_type min()
  {
    return 0;
  }
  TEST_HOST_DEVICE_FUNC static constexpr result_type max()
  {
    return cuda::std::numeric_limits<UInt>::max();
  }
  TEST_HOST_DEVICE_FUNC constexpr result_type operator()()
  {
    return Value;
  }
};

template <class UInt>
using max_gen = const_gen<UInt, cuda::std::numeric_limits<UInt>::max()>;

// the canonical value itself, also in constant evaluation
template <class Real, class Gen>
TEST_HOST_DEVICE_FUNC constexpr bool test_canonical()
{
  constexpr Real below_one = Real(1) - cuda::std::numeric_limits<Real>::epsilon() / Real(2);
  Gen g{};
  const Real u = cuda::std::generate_canonical<Real, cuda::std::numeric_limits<Real>::digits>(g);
  assert(u < Real(1));
  assert(u == below_one);
  return true;
}

TEST_HOST_DEVICE_FUNC constexpr bool test_unchanged()
{
  const_gen<cuda::std::uint32_t, 0x80000000u> h{};
  assert((cuda::std::generate_canonical<float, 24>(h) == 0.5f));
  assert((cuda::std::generate_canonical<double, 32>(h) == 0.5));
  const_gen<cuda::std::uint32_t, 0> z{};
  assert((cuda::std::generate_canonical<float, 24>(z) == 0.0f));
  return true;
}

TEST_HOST_DEVICE_FUNC constexpr bool test_constexpr()
{
  test_canonical<float, max_gen<cuda::std::uint32_t>>();
  test_canonical<double, max_gen<cuda::std::uint32_t>>();
  test_canonical<float, max_gen<cuda::std::uint64_t>>();
  test_canonical<double, max_gen<cuda::std::uint64_t>>();
  test_unchanged();
  return true;
}

template <class Real, class Gen>
TEST_HOST_DEVICE_FUNC void test_below_one()
{
  constexpr Real below_one = Real(1) - cuda::std::numeric_limits<Real>::epsilon() / Real(2);

  Gen g;
  const Real u = cuda::std::generate_canonical<Real, cuda::std::numeric_limits<Real>::digits>(g);
  assert(u < Real(1));
  assert(u == below_one);

  cuda::std::uniform_real_distribution<Real> d(Real(0), Real(1));
  assert(d(g) < Real(1));

  cuda::std::exponential_distribution<Real> e(Real(1));
  const Real x = e(g);
  assert(x > Real(0) && x < cuda::std::numeric_limits<Real>::infinity());
}

TEST_HOST_DEVICE_FUNC void test()
{
  test_below_one<float, max_gen<cuda::std::uint32_t>>();
  test_below_one<double, max_gen<cuda::std::uint32_t>>();
  test_below_one<float, max_gen<cuda::std::uint64_t>>();
  test_below_one<double, max_gen<cuda::std::uint64_t>>();

  // values below 1 are unchanged
  test_unchanged();

  test_constexpr();
  static_assert(test_constexpr());
}

int main(int, char**)
{
  test();
  return 0;
}
