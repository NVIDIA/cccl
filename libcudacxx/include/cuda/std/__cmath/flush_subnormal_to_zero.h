//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_FLUSH_SUBNORMAL_TO_ZERO_H
#define _CUDA_STD___CMATH_FLUSH_SUBNORMAL_TO_ZERO_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__floating_point/mask.h>
#include <cuda/std/__floating_point/storage.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if _CCCL_CUDA_COMPILATION()
[[nodiscard]] _CCCL_TRIVIAL_DEVICE_API float __flush_subnormal_to_zero(float __x) noexcept
{
  // Preserve the sign when flushing a subnormal to zero.
  const auto __bits = ::cuda::std::__fp_get_storage(__x);
  return (__bits & __fp_exp_mask_of_v<float>) == 0
         ? ::cuda::std::__fp_from_storage<float>(__bits & __fp_sign_mask_of_v<float>)
         : __x;
}
#endif // _CCCL_CUDA_COMPILATION()

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_FLUSH_SUBNORMAL_TO_ZERO_H
