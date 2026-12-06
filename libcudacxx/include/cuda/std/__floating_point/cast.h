//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FLOATING_POINT_CAST_H
#define _CUDA_STD___FLOATING_POINT_CAST_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__floating_point/storage.h>
#include <cuda/std/__type_traits/always_false.h>
#include <cuda/std/__type_traits/is_enum.h>
#include <cuda/std/__type_traits/is_same.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// libcu++ does not include the CUDA Toolkit headers of the extended floating point types, so __fp_cast calls their
// conversion functions unqualified, see <cuda/std/__floating_point/nvfp16.h>. An enumerator cannot be looked up that
// way, so the values of the ones passed to those functions are repeated here. They are macros and not variables,
// because device code would get its own copy of each inline variable. The test
// libcxx/numerics/floating.point/cast.enumerators.pass.cpp verifies that they match.
#define _CCCL_NV_NOSAT           0 // __NV_NOSAT
#define _CCCL_NV_E4M3            0 // __NV_E4M3
#define _CCCL_NV_E5M2            1 // __NV_E5M2
#define _CCCL_NV_E2M3            0 // __NV_E2M3
#define _CCCL_NV_E3M2            1 // __NV_E3M2
#define _CCCL_NV_E2M1            0 // __NV_E2M1
#define _CCCL_CUDA_ROUND_NEAREST 0 // cudaRoundNearest
#define _CCCL_CUDA_ROUND_ZERO    1 // cudaRoundZero

//! Passes one of the enumerator values above to an unqualified call. It converts to the enumeration of the parameter,
//! and the namespaces of @c _Assoc take part in the argument dependent lookup of the call.
template <class... _Assoc>
struct __fp_adl_enum_arg
{
  int __value_;

  _CCCL_TEMPLATE(class _Enum)
  _CCCL_REQUIRES(is_enum_v<_Enum>)
  [[nodiscard]] _CCCL_TRIVIAL_API constexpr operator _Enum() const noexcept
  {
    return static_cast<_Enum>(__value_);
  }
};

template <class _To, class _From>
[[nodiscard]] _CCCL_API inline constexpr _To __fp_cast(_From __v) noexcept
{
  if constexpr (is_same_v<_From, float>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return __v;
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return static_cast<double>(__v);
    }
#if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return static_cast<long double>(__v);
    }
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return __float2half(__fp_adl_arg<float, _To>{__v});
    }
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return __float2bfloat16(__fp_adl_arg<float, _To>{__v});
    }
#endif // _CCCL_HAS_NVBF16()
#if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e4m3>(__nv_cvt_float_to_fp8(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E4M3}));
    }
#endif // _CCCL_HAS_NVFP8_E4M3()
#if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e5m2>(__nv_cvt_float_to_fp8(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E5M2}));
    }
#endif // _CCCL_HAS_NVFP8_E5M2()
#if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_ue5m3>(__nv_cvt_float_to_ue5m3(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#endif // _CCCL_HAS_NVFP8_UE5M3()
#if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e8m0>(__nv_cvt_float_to_e8m0(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_ZERO}));
    }
#endif // _CCCL_HAS_NVFP8_E8M0()
#if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp6_e2m3>(__nv_cvt_float_to_fp6(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M3}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#endif // _CCCL_HAS_NVFP6_E2M3()
#if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp6_e3m2>(__nv_cvt_float_to_fp6(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E3M2}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#endif // _CCCL_HAS_NVFP6_E3M2()
#if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp4_e2m1>(__nv_cvt_float_to_fp4(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M1}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#endif // _CCCL_HAS_NVFP4_E2M1()
#if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return static_cast<__float128>(__v);
    }
#endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
  else if constexpr (is_same_v<_From, double>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return static_cast<float>(__v);
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return __v;
    }
#if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return static_cast<long double>(__v);
    }
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return __double2half(__fp_adl_arg<double, _To>{__v});
    }
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return __double2bfloat16(__fp_adl_arg<double, _To>{__v});
    }
#endif // _CCCL_HAS_NVBF16()
#if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e4m3>(__nv_cvt_double_to_fp8(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E4M3}));
    }
#endif // _CCCL_HAS_NVFP8_E4M3()
#if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e5m2>(__nv_cvt_double_to_fp8(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E5M2}));
    }
#endif // _CCCL_HAS_NVFP8_E5M2()
#if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_ue5m3>(__nv_cvt_double_to_ue5m3(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#endif // _CCCL_HAS_NVFP8_UE5M3()
#if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e8m0>(__nv_cvt_double_to_e8m0(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_ZERO}));
    }
#endif // _CCCL_HAS_NVFP8_E8M0()
#if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp6_e2m3>(__nv_cvt_double_to_fp6(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M3}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#endif // _CCCL_HAS_NVFP6_E2M3()
#if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp6_e3m2>(__nv_cvt_double_to_fp6(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E3M2}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#endif // _CCCL_HAS_NVFP6_E3M2()
#if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp4_e2m1>(__nv_cvt_double_to_fp4(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M1}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#endif // _CCCL_HAS_NVFP4_E2M1()
#if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return static_cast<__float128>(__v);
    }
#endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (is_same_v<_From, long double>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return static_cast<float>(__v);
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return static_cast<double>(__v);
    }
    else if constexpr (is_same_v<_To, long double>)
    {
      return __v;
    }
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return ::cuda::std::__fp_cast<__half>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return ::cuda::std::__fp_cast<__nv_bfloat16>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVBF16()
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e4m3>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e5m2>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E5M2()
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_ue5m3>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e8m0>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e2m3>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e3m2>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_cast<__nv_fp4_e2m1>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return static_cast<__float128>(__v);
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _CCCL_HAS_NVFP16()
  else if constexpr (is_same_v<_From, __half>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return __half2float(__v);
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return ::cuda::std::__fp_cast<double>(::cuda::std::__fp_cast<float>(__v));
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return ::cuda::std::__fp_cast<long double>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, __half>)
    {
      return __v;
    }
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return ::cuda::std::__fp_cast<__nv_bfloat16>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e4m3>(__nv_cvt_halfraw_to_fp8(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E4M3}));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e5m2>(__nv_cvt_halfraw_to_fp8(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E5M2}));
    }
#  endif // _CCCL_HAS_NVFP8_E5M2()
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_ue5m3>(__nv_cvt_halfraw_to_ue5m3(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e8m0>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp6_e2m3>(__nv_cvt_halfraw_to_fp6(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M3}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp6_e3m2>(__nv_cvt_halfraw_to_fp6(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E3M2}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp4_e2m1>(__nv_cvt_halfraw_to_fp4(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M1}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return ::cuda::std::__fp_cast<__float128>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
  else if constexpr (is_same_v<_From, __nv_bfloat16>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return __bfloat162float(__v);
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return ::cuda::std::__fp_cast<double>(::cuda::std::__fp_cast<float>(__v));
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return ::cuda::std::__fp_cast<long double>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return ::cuda::std::__fp_cast<__half>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return __v;
    }
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e4m3>(__nv_cvt_bfloat16raw_to_fp8(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E4M3}));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e5m2>(__nv_cvt_bfloat16raw_to_fp8(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E5M2}));
    }
#  endif // _CCCL_HAS_NVFP8_E5M2()
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_ue5m3>(__nv_cvt_bfloat16raw_to_ue5m3(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp8_e8m0>(__nv_cvt_bfloat16raw_to_e8m0(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_NOSAT}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_ZERO}));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp6_e2m3>(__nv_cvt_bfloat16raw_to_fp6(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M3}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp6_e3m2>(__nv_cvt_bfloat16raw_to_fp6(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E3M2}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_from_storage<__nv_fp4_e2m1>(__nv_cvt_bfloat16raw_to_fp4(
        __v, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M1}, __fp_adl_enum_arg<_To, _From>{_CCCL_CUDA_ROUND_NEAREST}));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return ::cuda::std::__fp_cast<__float128>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_NVBF16()
#if _CCCL_HAS_NVFP8_E4M3()
  else if constexpr (is_same_v<_From, __nv_fp8_e4m3>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return ::cuda::std::__fp_cast<float>(::cuda::std::__fp_cast<__half>(__v));
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return ::cuda::std::__fp_cast<double>(::cuda::std::__fp_cast<float>(__v));
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return ::cuda::std::__fp_cast<long double>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return __nv_cvt_fp8_to_halfraw(__v.__x, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E4M3});
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return ::cuda::std::__fp_cast<__nv_bfloat16>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return __v;
    }
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e5m2>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_ue5m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e8m0>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e2m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e3m2>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_cast<__nv_fp4_e2m1>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return ::cuda::std::__fp_cast<__float128>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_NVFP8_E4M3()
#if _CCCL_HAS_NVFP8_E5M2()
  else if constexpr (is_same_v<_From, __nv_fp8_e5m2>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return ::cuda::std::__fp_cast<float>(::cuda::std::__fp_cast<__half>(__v));
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return ::cuda::std::__fp_cast<double>(::cuda::std::__fp_cast<float>(__v));
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return ::cuda::std::__fp_cast<long double>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return __nv_cvt_fp8_to_halfraw(__v.__x, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E5M2});
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return ::cuda::std::__fp_cast<__nv_bfloat16>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVBF16()
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e4m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return __v;
    }
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_ue5m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e8m0>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e2m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e3m2>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_cast<__nv_fp4_e2m1>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return ::cuda::std::__fp_cast<__float128>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_NVFP8_E5M2()
#if _CCCL_HAS_NVFP8_UE5M3()
  else if constexpr (is_same_v<_From, __nv_fp8_ue5m3>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return ::cuda::std::__fp_cast<float>(::cuda::std::__fp_cast<__nv_bfloat16>(__v));
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return ::cuda::std::__fp_cast<double>(::cuda::std::__fp_cast<__nv_bfloat16>(__v));
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return ::cuda::std::__fp_cast<long double>(::cuda::std::__fp_cast<__nv_bfloat16>(__v));
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return __nv_cvt_ue5m3_to_halfraw(__fp_adl_arg<__fp_storage_of_t<_From>, _From>{__v.__x});
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return __nv_cvt_ue5m3_to_bf16raw(__fp_adl_arg<__fp_storage_of_t<_From>, _From>{__v.__x});
    }
#  endif // _CCCL_HAS_NVBF16()
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e4m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e5m2>(::cuda::std::__fp_cast<__nv_bfloat16>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return __v;
    }
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e8m0>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e2m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e3m2>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_cast<__nv_fp4_e2m1>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return ::cuda::std::__fp_cast<__float128>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_NVFP8_UE5M3()
#if _CCCL_HAS_NVFP8_E8M0()
  else if constexpr (is_same_v<_From, __nv_fp8_e8m0>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return ::cuda::std::__fp_cast<float>(::cuda::std::__fp_cast<__nv_bfloat16>(__v));
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return ::cuda::std::__fp_cast<double>(::cuda::std::__fp_cast<__nv_bfloat16>(__v));
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return ::cuda::std::__fp_cast<long double>(::cuda::std::__fp_cast<__nv_bfloat16>(__v));
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return ::cuda::std::__fp_cast<__half>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return __nv_cvt_e8m0_to_bf16raw(__fp_adl_arg<__fp_storage_of_t<_From>, _From>{__v.__x});
    }
#  endif // _CCCL_HAS_NVBF16()
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e4m3>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e5m2>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E5M2()
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_ue5m3>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return __v;
    }
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e2m3>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e3m2>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_cast<__nv_fp4_e2m1>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return ::cuda::std::__fp_cast<__float128>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_NVFP8_E8M0()
#if _CCCL_HAS_NVFP6_E2M3()
  else if constexpr (is_same_v<_From, __nv_fp6_e2m3>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return ::cuda::std::__fp_cast<float>(::cuda::std::__fp_cast<__half>(__v));
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return ::cuda::std::__fp_cast<double>(::cuda::std::__fp_cast<float>(__v));
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return ::cuda::std::__fp_cast<long double>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return __nv_cvt_fp6_to_halfraw(__v.__x, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M3});
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return ::cuda::std::__fp_cast<__nv_bfloat16>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVBF16()
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e4m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e5m2>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E5M2()
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_ue5m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e8m0>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return __v;
    }
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e3m2>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_cast<__nv_fp4_e2m1>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return ::cuda::std::__fp_cast<__float128>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_NVFP6_E2M3()
#if _CCCL_HAS_NVFP6_E3M2()
  else if constexpr (is_same_v<_From, __nv_fp6_e3m2>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return ::cuda::std::__fp_cast<float>(::cuda::std::__fp_cast<__half>(__v));
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return ::cuda::std::__fp_cast<double>(::cuda::std::__fp_cast<float>(__v));
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return ::cuda::std::__fp_cast<long double>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return __nv_cvt_fp6_to_halfraw(__v.__x, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E3M2});
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return ::cuda::std::__fp_cast<__nv_bfloat16>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVBF16()
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e4m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e5m2>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E5M2()
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_ue5m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e8m0>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e2m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return __v;
    }
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_cast<__nv_fp4_e2m1>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return ::cuda::std::__fp_cast<__float128>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_NVFP6_E3M2()
#if _CCCL_HAS_NVFP4_E2M1()
  else if constexpr (is_same_v<_From, __nv_fp4_e2m1>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return ::cuda::std::__fp_cast<float>(::cuda::std::__fp_cast<__half>(__v));
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return ::cuda::std::__fp_cast<double>(::cuda::std::__fp_cast<float>(__v));
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return ::cuda::std::__fp_cast<long double>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return __nv_cvt_fp4_to_halfraw(__v.__x, __fp_adl_enum_arg<_To, _From>{_CCCL_NV_E2M1});
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return ::cuda::std::__fp_cast<__nv_bfloat16>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVBF16()
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e4m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e5m2>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E5M2()
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_ue5m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_cast<__nv_fp8_e8m0>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e2m3>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_cast<__nv_fp6_e3m2>(::cuda::std::__fp_cast<__half>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return __v;
    }
#  if _CCCL_HAS_FLOAT128()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return ::cuda::std::__fp_cast<__float128>(::cuda::std::__fp_cast<float>(__v));
    }
#  endif // _CCCL_HAS_FLOAT128()
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_NVFP4_E2M1()
#if _CCCL_HAS_FLOAT128()
  else if constexpr (is_same_v<_From, __float128>)
  {
    if constexpr (is_same_v<_To, float>)
    {
      return static_cast<float>(__v);
    }
    else if constexpr (is_same_v<_To, double>)
    {
      return static_cast<double>(__v);
    }
#  if _CCCL_HAS_LONG_DOUBLE()
    else if constexpr (is_same_v<_To, long double>)
    {
      return static_cast<long double>(__v);
    }
#  endif // _CCCL_HAS_LONG_DOUBLE()
#  if _CCCL_HAS_NVFP16()
    else if constexpr (is_same_v<_To, __half>)
    {
      return ::cuda::std::__fp_cast<_To>(static_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    else if constexpr (is_same_v<_To, __nv_bfloat16>)
    {
      return ::cuda::std::__fp_cast<_To>(static_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVBF16()
#  if _CCCL_HAS_NVFP8_E4M3()
    else if constexpr (is_same_v<_To, __nv_fp8_e4m3>)
    {
      return ::cuda::std::__fp_cast<_To>(static_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E4M3()
#  if _CCCL_HAS_NVFP8_E5M2()
    else if constexpr (is_same_v<_To, __nv_fp8_e5m2>)
    {
      return ::cuda::std::__fp_cast<_To>(static_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E5M2()
#  if _CCCL_HAS_NVFP8_UE5M3()
    else if constexpr (is_same_v<_To, __nv_fp8_ue5m3>)
    {
      return ::cuda::std::__fp_cast<_To>(static_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_UE5M3()
#  if _CCCL_HAS_NVFP8_E8M0()
    else if constexpr (is_same_v<_To, __nv_fp8_e8m0>)
    {
      return ::cuda::std::__fp_cast<_To>(static_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP8_E8M0()
#  if _CCCL_HAS_NVFP6_E2M3()
    else if constexpr (is_same_v<_To, __nv_fp6_e2m3>)
    {
      return ::cuda::std::__fp_cast<_To>(static_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E2M3()
#  if _CCCL_HAS_NVFP6_E3M2()
    else if constexpr (is_same_v<_To, __nv_fp6_e3m2>)
    {
      return ::cuda::std::__fp_cast<_To>(static_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP6_E3M2()
#  if _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __nv_fp4_e2m1>)
    {
      return ::cuda::std::__fp_cast<_To>(static_cast<float>(__v));
    }
#  endif // _CCCL_HAS_NVFP4_E2M1()
    else if constexpr (is_same_v<_To, __float128>)
    {
      return __v;
    }
    else
    {
      static_assert(__always_false_v<_To>, "Unsupported floating point format");
    }
  }
#endif // _CCCL_HAS_FLOAT128()
  else
  {
    static_assert(__always_false_v<_From>, "Unsupported floating point format");
  }
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FLOATING_POINT_CAST_H
