//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___SIMD_SPECIALIZATIONS_FIXED_SIZE_FP16_VEC_H
#define _CUDA_STD___SIMD_SPECIALIZATIONS_FIXED_SIZE_FP16_VEC_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && _CCCL_HAS_NVFP16()

#  include <cuda/__type_traits/vector_type.h>
#  include <cuda/std/__cmath/min_max.h>
#  include <cuda/std/__fwd/simd.h>
#  include <cuda/std/__simd/abi.h>
#  include <cuda/std/__simd/specializations/fixed_size_vec.h>
#  include <cuda/std/__type_traits/is_same.h>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

// Explicit __hmin2 and __hmax2 keep complete pairs packed when automatic vectorization misses them.

_CCCL_BEGIN_NAMESPACE_CUDA_STD_SIMD

template <__simd_size_type _Np>
inline constexpr __simd_operations_kind __simd_operations_kind_v<::__half, __fixed_size<_Np>> =
  (_Np >= 2) ? __simd_operations_kind::__fixed_size_fp16 : __simd_operations_kind::__default;

#  if _CCCL_HAS_NVBF16()

template <__simd_size_type _Np>
inline constexpr __simd_operations_kind __simd_operations_kind_v<::__nv_bfloat16, __fixed_size<_Np>> =
  (_Np >= 2) ? __simd_operations_kind::__fixed_size_fp16 : __simd_operations_kind::__default;

#  endif // _CCCL_HAS_NVBF16()

// NVRTC 12.3 - 12.9 has a bug on Arm64 when bfloat16 intrinsics are used with SM < 100 (see CCCL #11448)
#  if _CCCL_CUDA_COMPILER(NVRTC, >=, 12, 3) && _CCCL_CUDA_COMPILER(NVRTC, <, 13) \
    && !defined(__FORCE_INCLUDE_CUDA_BF16_HPP_FROM_BF16_H__)
#    define _CCCL_SIMD_BF16X2_SM_TARGET NV_PROVIDES_SM_100
#  else
#    define _CCCL_SIMD_BF16X2_SM_TARGET NV_PROVIDES_SM_80
#  endif

#  define _CCCL_SIMD_DISPATCH_FP16X2(_FP16_SM_TARGET, ...) \
    NV_DISPATCH_TARGET(_CCCL_SIMD_BF16X2_SM_TARGET,        \
                       (__VA_ARGS__), /**/                 \
                       _FP16_SM_TARGET,                    \
                       (if constexpr (is_same_v<_Tp, ::__half>){__VA_ARGS__}))

// Keep each pair in one register. Use a dependent pair type so that the CUDA floating-point
// headers can follow <cuda/std/simd>.
template <class _Tp, __simd_size_type _Np>
struct __simd_operations<_Tp, __fixed_size<_Np>, __simd_operations_kind::__fixed_size_fp16>
    : __fixed_size_operations<_Tp, _Np>
{
  using __base _CCCL_NODEBUG           = __fixed_size_operations<_Tp, _Np>;
  using __simd_storage_t _CCCL_NODEBUG = typename __base::_SimdStorage;
  using __pair_t _CCCL_NODEBUG         = ::cuda::vector_type_t<_Tp, 2>;

  [[nodiscard]] _CCCL_DEVICE_API static __pair_t __pack(const __simd_storage_t& __s, const __simd_size_type __i) noexcept
  {
    return __pair_t{__s.__data[__i], __s.__data[__i + 1]};
  }

  // NOLINTBEGIN(cccl-avoid-adl)
  [[nodiscard]] _CCCL_DEVICE_API static __simd_storage_t
  __fmin_fp16x2(const __simd_storage_t& __lhs, const __simd_storage_t& __rhs) noexcept
  {
    __simd_storage_t __result;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (__simd_size_type __i = 0; __i + 1 < _Np; __i += 2)
    {
      const auto __value       = __hmin2(__pack(__lhs, __i), __pack(__rhs, __i));
      __result.__data[__i]     = __value.x;
      __result.__data[__i + 1] = __value.y;
    }
    if constexpr (_Np % 2 != 0)
    {
      constexpr auto __last   = _Np - 1;
      __result.__data[__last] = ::cuda::std::fmin(__lhs.__data[__last], __rhs.__data[__last]);
    }
    return __result;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr __simd_storage_t
  __fmin(const __simd_storage_t& __lhs, const __simd_storage_t& __rhs) noexcept
  {
    _CCCL_IF_NOT_CONSTEVAL_DEFAULT
    {
      _CCCL_SIMD_DISPATCH_FP16X2(NV_PROVIDES_SM_80, return __fmin_fp16x2(__lhs, __rhs);)
    }
    return __base::__fmin(__lhs, __rhs);
  }

  [[nodiscard]] _CCCL_DEVICE_API static __simd_storage_t
  __fmax_fp16x2(const __simd_storage_t& __lhs, const __simd_storage_t& __rhs) noexcept
  {
    __simd_storage_t __result;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (__simd_size_type __i = 0; __i + 1 < _Np; __i += 2)
    {
      const auto __value       = __hmax2(__pack(__lhs, __i), __pack(__rhs, __i));
      __result.__data[__i]     = __value.x;
      __result.__data[__i + 1] = __value.y;
    }
    if constexpr (_Np % 2 != 0)
    {
      constexpr auto __last   = _Np - 1;
      __result.__data[__last] = ::cuda::std::fmax(__lhs.__data[__last], __rhs.__data[__last]);
    }
    return __result;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr __simd_storage_t
  __fmax(const __simd_storage_t& __lhs, const __simd_storage_t& __rhs) noexcept
  {
    _CCCL_IF_NOT_CONSTEVAL_DEFAULT
    {
      _CCCL_SIMD_DISPATCH_FP16X2(NV_PROVIDES_SM_80, return __fmax_fp16x2(__lhs, __rhs);)
    }
    return __base::__fmax(__lhs, __rhs);
  }
  // NOLINTEND(cccl-avoid-adl)
};

#  undef _CCCL_SIMD_DISPATCH_FP16X2
#  undef _CCCL_SIMD_BF16X2_SM_TARGET

_CCCL_END_NAMESPACE_CUDA_STD_SIMD

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && _CCCL_HAS_NVFP16()
#endif // _CUDA_STD___SIMD_SPECIALIZATIONS_FIXED_SIZE_FP16_VEC_H
