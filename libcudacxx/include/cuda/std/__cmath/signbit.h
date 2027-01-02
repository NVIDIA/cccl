//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_SIGNBIT_H
#define _CUDA_STD___CMATH_SIGNBIT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cmath/isnan.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/fp.h>
#include <cuda/std/__type_traits/is_extended_arithmetic.h>
#include <cuda/std/__type_traits/is_floating_point.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/limits>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_extended_arithmetic_v<_Tp>)
[[nodiscard]] _CCCL_API constexpr bool signbit([[maybe_unused]] _Tp __x) noexcept
{
  if constexpr (!numeric_limits<_Tp>::is_signed)
  {
    return false;
  }
  else if constexpr (is_integral_v<_Tp>)
  {
    return __x < 0;
  }
  else
  {
#if _CCCL_COMPILER(GCC) && !_CCCL_HAS_CONSTEXPR_BIT_CAST()
    if constexpr (is_floating_point_v<_Tp>)
    {
      return __builtin_signbit(__x);
    }
#endif // _CCCL_COMPILER(GCC) && !_CCCL_HAS_CONSTEXPR_BIT_CAST()
#if _CCCL_CUDA_COMPILER(NVRTC, <, 12, 3)
    // Before NVRTC 12.3, bit_cast cannot read the sign of a NaN during constant evaluation.
    _CCCL_IF_CONSTEVAL
    {
      if constexpr (is_floating_point_v<_Tp>)
      {
        _CCCL_VERIFY(!::cuda::std::isnan(__x), "constexpr signbit(NaN) requires NVRTC 12.3 or later");
        // The reciprocal distinguishes +0 from -0 because it gives +infinity or -infinity.
        return (__x == _Tp{0} ? _Tp{1} / __x : __x) < _Tp{0};
      }
    }
#endif // _CCCL_CUDA_COMPILER(NVRTC, <, 12, 3)
    return ::cuda::std::__fp_get_storage(__x) & __fp_sign_mask_of_v<_Tp>;
  }
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_SIGNBIT_H
