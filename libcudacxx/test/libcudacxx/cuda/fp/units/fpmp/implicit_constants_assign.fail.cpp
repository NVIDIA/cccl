// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: CCCL_FPMP_IMPLICIT_CONSTANTS rejects the assignment of a run-time double.
//
//  Assignment follows initialization: `x = c` converts c with the constructor the macro
//  adds and copy-assigns. Where consteval exists that constructor is consteval, so
//  assigning a double the compiler does not know the value of is ill-formed, as
//  initializing from one is (implicit_constants.fail.cpp).
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_FPMP_IMPLICIT_CONSTANTS=1

// UNSUPPORTED: c++17, libcpp-no-consteval, nvcc-12, nvcc-13.0, nvcc-13.1, nvcc-13.2, nvcc-13.3, nvcc-13.4, msvc
// Without consteval a run-time double is reported only by GCC and Clang in optimized
// host code, which a test that must fail to compile cannot rely on. nvcc before 13.5
// and MSVC do not get the consteval constructor.

#include <cuda/fpmp>

#include "test_macros.h"

#if !_CCCL_FPMP_HAS_CONSTEVAL_CTOR()
// The test suite does not know the version of NVRTC, so the UNSUPPORTED line cannot name
// NVRTC before 13.3, which does not get the consteval constructor either. There is nothing
// to check without it.
#  error "no consteval constructor: a run-time double cannot be rejected by the language"
#endif // !_CCCL_FPMP_HAS_CONSTEVAL_CTOR()

TEST_HOST_DEVICE_FUNC cuda::fp32mp2 assign(cuda::fp32mp2 x, double d)
{
  x = d; // ill-formed: d is not a constant expression
  return x;
}

int main(int, char**)
{
  assign(cuda::fp32mp2(1.5f), 0.1);
  return 0;
}
