//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_ABS_H
#define _CUDA_STD___CMATH_ABS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/device_fp128_functions.h>
#include <cuda/std/__floating_point/fp.h>
#include <cuda/std/__type_traits/is_extended_arithmetic.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

#if _CCCL_CHECK_BUILTIN(builtin_fabs) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_FABSF(...) __builtin_fabsf(__VA_ARGS__)
#  define _CCCL_BUILTIN_FABS(...)  __builtin_fabs(__VA_ARGS__)
#  define _CCCL_BUILTIN_FABSL(...) __builtin_fabsl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_fabs)

#if _CCCL_HAS_FLOAT128()
#  if _CCCL_CHECK_BUILTIN(builtin_fabsf128) || _CCCL_COMPILER(GCC)
#    define _CCCL_BUILTIN_FABSF128(...) __builtin_fabsf128(__VA_ARGS__)
#  endif // _CCCL_CHECK_BUILTIN(builtin_fabsf128) || _CCCL_COMPILER(GCC)
#endif // _CCCL_HAS_FLOAT128()

// nvcc doesn't implement __builtin_fabsf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_FABSF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// fabs

// fabs for fp64 with integer instructions only: clears the sign bit as IEEE 754 abs, NaNs keep their payload and are
// not quieted
[[nodiscard]] _CCCL_DEVICE_API inline double __fp64_fabs_int(double __x) noexcept
{
  // On SM100+, the compiler recognizes clearing the sign bit of a 64-bit integer as fabs, which reintroduces fp64
  // instructions. Clearing it in the high 32-bit half avoids that
  NV_IF_ELSE_TARGET(
    NV_PROVIDES_SM_100,
    (return ::__hiloint2double(::__double2hiint(__x) & (::cuda::std::numeric_limits<int32_t>::max)(),
                               ::__double2loint(__x));),
    (return ::cuda::std::__fp_from_storage<double>(
              ::cuda::std::__fp_get_storage(__x) & ::cuda::std::__fp_exp_mant_mask_of_v<double>);))
}

//! @brief Clears the sign bit in the storage of \p __x without builtins, which tile code cannot invoke
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr _Tp __fabs_impl_generic(_Tp __x) noexcept
{
  const auto __val = ::cuda::std::__fp_get_storage(__x) & __fp_exp_mant_mask_of_v<_Tp>;
  return ::cuda::std::__fp_from_storage<_Tp>(static_cast<__fp_storage_of_t<_Tp>>(__val));
}

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_extended_arithmetic_v<_Tp>)
[[nodiscard]] _CCCL_API constexpr auto fabs(_Tp __x) noexcept
{
  if constexpr (!numeric_limits<_Tp>::is_signed)
  {
    if constexpr (is_integral_v<_Tp>)
    {
      return static_cast<double>(__x);
    }
    else
    {
      return __x;
    }
  }
  else if constexpr (is_integral_v<_Tp>)
  {
    return __x < 0 ? -static_cast<double>(__x) : static_cast<double>(__x);
  }
  else
  {
    _CCCL_IF_NOT_CONSTEVAL_DEFAULT
    {
      _CCCL_CUDA_TARGET_IF(TILE) // Cannot invoke non-tile function '__builtin_fabsf' from tile code
      {
        return ::cuda::std::__fabs_impl_generic(__x);
      }
    }
    if constexpr (is_same_v<_Tp, double>)
    {
      // fabs for fp64 with integer instructions on slow FP64 targets
      _CCCL_IF_NOT_CONSTEVAL_DEFAULT
      {
        _CCCL_CUDA_TARGET_IF(SIMT) // error: calling a __device__ function from a __tile__ function
        {
          _CCCL_DISPATCH_SLOW_FP64_TARGET(return ::cuda::std::__fp64_fabs_int(__x);)
        }
      }
    }
#ifdef _CCCL_BUILTIN_FABSF
    if constexpr (is_same_v<_Tp, float>)
    {
      return _CCCL_BUILTIN_FABSF(__x);
    }
    else if constexpr (is_same_v<_Tp, double>)
    {
      return _CCCL_BUILTIN_FABS(__x);
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_Tp, long double>)
    {
      return _CCCL_BUILTIN_FABSL(__x);
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#endif // _CCCL_BUILTIN_FABSF
    // The functions of <cuda_fp16.h> and <cuda_bf16.h> are called unqualified, which defers their lookup until the user
    // has included those headers. See <cuda/std/__floating_point/nvfp16.h>.
#if _LIBCUDACXX_HAS_NVFP16()
    if constexpr (is_same_v<_Tp, __half>)
    {
      _CCCL_IF_NOT_CONSTEVAL_DEFAULT
      {
        _CCCL_CUDA_TARGET_IF(SIMT) // error: calling a __device__ function from a __tile__ function
        {
          return __habs(__x); // NOLINT(cccl-avoid-adl)
        }
      }
    }
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
    if constexpr (is_same_v<_Tp, __nv_bfloat16>)
    {
      _CCCL_IF_NOT_CONSTEVAL_DEFAULT
      {
        _CCCL_CUDA_TARGET_IF(SIMT) // error: calling a __device__ function from a __tile__ function
        {
          return __habs(__x); // NOLINT(cccl-avoid-adl)
        }
      }
    }
#endif // _LIBCUDACXX_HAS_NVBF16()
#if _CCCL_HAS_FLOAT128()
    if constexpr (is_same_v<_Tp, __float128>)
    {
#  ifdef _CCCL_BUILTIN_FABSF128
      // nvcc doesn't support _CCCL_BUILTIN_FABSF128 in constexpr context
#    if _CCCL_CUDA_COMPILER(NVCC)
      _CCCL_IF_NOT_CONSTEVAL_DEFAULT
#    endif // _CCCL_CUDA_COMPILER(NVCC)
      {
        return static_cast<__float128>(_CCCL_BUILTIN_FABSF128(__x));
      }
#  else // ^^^ _CCCL_BUILTIN_FABSF128 ^^^ / vvv !_CCCL_BUILTIN_FABSF128 vvv
      _CCCL_IF_NOT_CONSTEVAL_DEFAULT
      {
        _CCCL_CUDA_TARGET_IF(SIMT) // error: calling a __device__ function from a __tile__ function
        {
          NV_IF_TARGET(NV_IS_DEVICE, (return ::__nv_fp128_fabs(__x);))
        }
      }
#  endif // ^^^ !_CCCL_BUILTIN_FABSF128 ^^^
    }
#endif // _CCCL_HAS_FLOAT128()
    return ::cuda::std::__fabs_impl_generic(__x);
  }
}

[[nodiscard]] _CCCL_API constexpr float fabsf(float __x) noexcept
{
  return ::cuda::std::fabs(__x);
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API constexpr long double fabsl(long double __x) noexcept
{
  return ::cuda::std::fabs(__x);
}
#endif // _CCCL_HAS_LONG_DOUBLE()

// abs

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_fp_v<_Tp>)
[[nodiscard]] _CCCL_API constexpr auto abs(_Tp __x) noexcept
{
  return ::cuda::std::fabs(__x);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_ABS_H
