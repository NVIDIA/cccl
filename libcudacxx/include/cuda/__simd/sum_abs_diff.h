//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___SIMD_SUM_ABS_DIFF_H
#define _CUDA___SIMD_SUM_ABS_DIFF_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__simd/abs_diff.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__internal/features.h>
#include <cuda/std/__simd/basic_vec.h>
#include <cuda/std/__simd/exposition.h>
#include <cuda/std/__simd/reductions.h>
#include <cuda/std/__type_traits/common_type.h>
#include <cuda/std/__type_traits/is_integer.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/cstdint>
#if _CCCL_HAS_SIMD_VABSDIFF()
#  include <cuda/__simd/simd_intrinsics.h>
#  include <cuda/std/__simd/specializations/simd_intrinsics_array.h>
#endif // _CCCL_HAS_SIMD_VABSDIFF()

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_SIMD

#if _CCCL_HAS_SIMD_VABSDIFF()

template <typename _Tp>
struct __sum_abs_diff_8bit_x4_operation
{
  template <typename _Storage, typename _AccumT>
  [[nodiscard]] _CCCL_DEVICE_API constexpr _AccumT
  _CCCL_STATIC_CALL_OPERATOR(const _Storage& __lhs, const _Storage& __rhs, _AccumT __init) noexcept
  {
    const auto __lhs_u = ::cuda::std::simd::__to_unsigned_storage(__lhs);
    const auto __rhs_u = ::cuda::std::simd::__to_unsigned_storage(__rhs);
    ::cuda::std::uint32_t __sum{};
    if constexpr (sizeof(_AccumT) <= sizeof(__sum))
    {
      __sum = static_cast<::cuda::std::uint32_t>(__init);
    }
    _CCCL_PRAGMA_UNROLL_FULL()
    for (::cuda::std::size_t __i = 0; __i < __lhs_u.size(); ++__i)
    {
      __sum = ::cuda::simd::__vsad_8bit_x4<_Tp>(__lhs_u[__i], __rhs_u[__i], __sum);
    }
    if constexpr (sizeof(_AccumT) > sizeof(__sum))
    {
      // At most 64 byte differences contribute to the subtotal, so it fits in 32 bits.
      return __init + __sum;
    }
    else
    {
      return static_cast<_AccumT>(__sum);
    }
  }
};

#endif // _CCCL_HAS_SIMD_VABSDIFF()

//! @brief Adds the sum of the absolute differences to an initial value.
_CCCL_TEMPLATE(typename _Tp,
               typename _Abi,
               typename _AccumT = ::cuda::std::common_type_t<::cuda::std::make_unsigned_t<_Tp>, unsigned>)
_CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp> _CCCL_AND ::cuda::std::__cccl_is_integer_v<_AccumT>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _AccumT sum_abs_diff(
  const ::cuda::std::simd::basic_vec<_Tp, _Abi>& __lhs,
  const ::cuda::std::simd::basic_vec<_Tp, _Abi>& __rhs,
  const _AccumT __init = {}) noexcept
{
  using __unsigned_accum_t _CCCL_NODEBUG = ::cuda::std::make_unsigned_t<_AccumT>;
  auto __sum                             = static_cast<__unsigned_accum_t>(__init);
#if _CCCL_HAS_SIMD_VABSDIFF()
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    if constexpr (sizeof(_Tp) == 1)
    {
      NV_IF_TARGET(NV_IS_DEVICE,
                   (return static_cast<_AccumT>(__simd_binary_reduce_impl(
                     __lhs, __rhs, __sum, __sum_abs_diff_8bit_x4_operation<_Tp>{}));)) // ADL
    }
  }
#endif // _CCCL_HAS_SIMD_VABSDIFF()
  using __sum_vec_type _CCCL_NODEBUG = ::cuda::std::simd::basic_vec<__unsigned_accum_t, _Abi>;
  __sum += ::cuda::std::simd::reduce(__sum_vec_type{::cuda::simd::abs_diff(__lhs, __rhs)});
  return static_cast<_AccumT>(__sum);
}

_CCCL_END_NAMESPACE_CUDA_SIMD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___SIMD_SUM_ABS_DIFF_H
