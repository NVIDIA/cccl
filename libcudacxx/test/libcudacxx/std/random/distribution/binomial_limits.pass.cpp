//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <random>

// class binomial_distribution

#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/random>

#include "test_macros.h"

struct fixed_rng
{
  using result_type = cuda::std::uint64_t;

  result_type value;

  TEST_HOST_DEVICE_FUNC static constexpr result_type min()
  {
    return 0;
  }

  TEST_HOST_DEVICE_FUNC static constexpr result_type max()
  {
    return (result_type{1} << 53) - 1;
  }

  TEST_HOST_DEVICE_FUNC result_type operator()()
  {
    return value;
  }
};

template <class Int>
TEST_HOST_DEVICE_FUNC void test()
{
  constexpr Int max_trials = cuda::std::numeric_limits<Int>::max();

  // A draw of zero selects the mode, computed from (t + 1) * p.
  cuda::std::binomial_distribution<Int> balanced(max_trials, 0.5);
  fixed_rng zero{0};
  assert(balanced(zero) == max_trials / 2 + 1);

  // The mode is t and the draw of 15/16 falls in the probability mass at t - 2.
  // Sampling must continue down from t without incrementing the upper candidate.
  constexpr double almost_one = 1.0 - 0.5 / (max_trials + 1.0);
  cuda::std::binomial_distribution<Int> near_upper_bound(max_trials, almost_one);
  fixed_rng upper_tail{fixed_rng::result_type{15} << 49};
  assert(near_upper_bound(upper_tail) == max_trials - 2);
}

int main(int, char**)
{
  test<cuda::std::int32_t>();
  test<cuda::std::uint32_t>();
  return 0;
}
