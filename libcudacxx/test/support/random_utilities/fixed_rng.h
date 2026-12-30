//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef LIBCUDACXX_TEST_SUPPORT_RANDOM_UTILITIES_FIXED_RNG_H
#define LIBCUDACXX_TEST_SUPPORT_RANDOM_UTILITIES_FIXED_RNG_H

#include <cuda/std/cstdint>

#include "test_macros.h"

// Returns the same value on every draw from a 53-bit range.
struct fixed_rng
{
  using result_type _CCCL_NODEBUG = cuda::std::uint64_t;

  result_type value{};

  TEST_HOST_DEVICE_FUNC static constexpr result_type min()
  {
    return 0;
  }

  TEST_HOST_DEVICE_FUNC static constexpr result_type max()
  {
    return (result_type{1} << 53) - 1;
  }

  TEST_HOST_DEVICE_FUNC constexpr result_type operator()() const
  {
    return value;
  }
};

#endif // LIBCUDACXX_TEST_SUPPORT_RANDOM_UTILITIES_FIXED_RNG_H
