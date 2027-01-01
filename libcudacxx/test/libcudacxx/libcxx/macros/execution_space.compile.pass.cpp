//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__cccl_config>

#include "test_macros.h"

// For some compilers the execution space macros spell out the attributes of the CUDA Toolkit instead of expanding
// __host__ and __device__. This test fails when the CUDA Toolkit changes how it defines them.

TEST_FUNC constexpr bool same_tokens(const char* lhs, const char* rhs)
{
  for (; *lhs == *rhs; ++lhs, ++rhs)
  {
    if (*lhs == '\0')
    {
      return true;
    }
  }
  return false;
}

static_assert(same_tokens("__attribute__((host))", "__attribute__((host))"), "");
static_assert(!same_tokens("__attribute__((host))", "__attribute__((device))"), "");
static_assert(!same_tokens("__attribute__((host))", "__attribute__((host)) __attribute__((device))"), "");

#if _CCCL_CUDA_COMPILATION()
static_assert(same_tokens(_CCCL_TO_STRING(_CCCL_HOST), _CCCL_TO_STRING(__host__)), "");
static_assert(same_tokens(_CCCL_TO_STRING(_CCCL_DEVICE), _CCCL_TO_STRING(__device__)), "");
static_assert(same_tokens(_CCCL_TO_STRING(_CCCL_HOST_DEVICE), _CCCL_TO_STRING(__host__ __device__)), "");
#endif // _CCCL_CUDA_COMPILATION()

int main(int, char**)
{
  return 0;
}
