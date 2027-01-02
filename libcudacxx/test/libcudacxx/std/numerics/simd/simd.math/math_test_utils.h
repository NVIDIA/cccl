//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef SIMD_MATH_TEST_UTILS_H
#define SIMD_MATH_TEST_UTILS_H

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/utility>

#include "test_macros.h"

template <typename V>
struct math_wrapper
{
  V value;

  TEST_HOST_DEVICE_FUNC constexpr operator V() const
  {
    return value;
  }

  TEST_HOST_DEVICE_FUNC friend constexpr V operator+(const math_wrapper& x, const math_wrapper& y)
  {
    return x.value + y.value;
  }
};

template <typename V>
struct explicit_math_wrapper
{
  V value;

  TEST_HOST_DEVICE_FUNC explicit constexpr operator V() const
  {
    return value;
  }

  TEST_HOST_DEVICE_FUNC friend constexpr V operator+(const explicit_math_wrapper& x, const explicit_math_wrapper& y)
  {
    return x.value + y.value;
  }
};

template <typename V, typename T>
TEST_HOST_DEVICE_FUNC constexpr void check_math_values(const V& values, T expected)
{
  for (int i = 0; i < V::size(); ++i)
  {
    assert(values[i] == expected);
  }
}

template <typename T>
TEST_HOST_DEVICE_FUNC auto min_max_inputs()
{
  using Pair  = cuda::std::pair<T, T>;
  const T nan = cuda::std::numeric_limits<T>::quiet_NaN();
  return cuda::std::array<Pair, 9>{
    Pair{T{-0.0f}, T{0}},
    Pair{T{0}, T{-0.0f}},
    Pair{nan, T{2}},
    Pair{T{2}, nan},
    Pair{nan, nan},
    Pair{cuda::std::numeric_limits<T>::denorm_min(), T{0}},
    Pair{T{0}, cuda::std::numeric_limits<T>::denorm_min()},
    Pair{cuda::std::numeric_limits<T>::infinity(), T{-1}},
    Pair{T{-1}, cuda::std::numeric_limits<T>::infinity()}};
}

template <typename V, typename T>
TEST_HOST_DEVICE_FUNC void check_min_max_values(const V& values, T expected)
{
  for (int i = 0; i < V::size(); ++i)
  {
    assert(cuda::std::isnan(expected)
             ? cuda::std::isnan(values[i])
             : values[i] == expected && cuda::std::signbit(values[i]) == cuda::std::signbit(expected));
  }
}

#endif // SIMD_MATH_TEST_UTILS_H
