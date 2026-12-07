//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/__floating_point/cast.h> repeats the values of some CUDA Toolkit enumerators, because it does not include
// the headers that define them. This test verifies that the values match.

#include <cuda/std/__floating_point/cast.h>

#include "cuda_fp_types.h"
#include "test_macros.h"

#if _CCCL_HAS_NVFP8()
static_assert(_CCCL_NV_NOSAT == __NV_NOSAT);
static_assert(_CCCL_NV_E4M3 == __NV_E4M3);
static_assert(_CCCL_NV_E5M2 == __NV_E5M2);
#endif // _CCCL_HAS_NVFP8()

#if _CCCL_HAS_NVFP8_E8M0()
static_assert(_CCCL_CUDA_ROUND_ZERO == cudaRoundZero);
#endif // _CCCL_HAS_NVFP8_E8M0()

#if _CCCL_HAS_NVFP6()
static_assert(_CCCL_NV_E2M3 == __NV_E2M3);
static_assert(_CCCL_NV_E3M2 == __NV_E3M2);
static_assert(_CCCL_CUDA_ROUND_NEAREST == cudaRoundNearest);
#endif // _CCCL_HAS_NVFP6()

#if _CCCL_HAS_NVFP4()
static_assert(_CCCL_NV_E2M1 == __NV_E2M1);
#endif // _CCCL_HAS_NVFP4()

int main(int, char**)
{
  return 0;
}
