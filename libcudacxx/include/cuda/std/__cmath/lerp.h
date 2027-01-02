// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_LERP_H
#define _CUDA_STD___CMATH_LERP_H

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
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/promote.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <typename _Fp>
[[nodiscard]] _CCCL_API constexpr _Fp __lerp(_Fp __a, _Fp __b, _Fp __t) noexcept
{
  // The conditions are combined with `|` and `&`, because the short circuit of `||` and `&&` costs branches.
  //
  // The weighted sum `__t * __b + (1 - __t) * __a` cannot overflow, but is only monotonic for endpoints of opposite
  // sign. A zero endpoint is excluded, because it gives NaN for an infinite weight. It is also used for `__t == 1`,
  // where rounding can make `__a + (__b - __a)` overflow
  const bool __weighted = (__t == 1) | (((__a < 0) != (__b < 0)) & ((__a > 0) != (__b > 0)));
  const _Fp __d         = __weighted ? __b : __b - __a;
  const _Fp __c         = __weighted ? (1 - __t) * __a : __a;
  const _Fp __x         = __c + (__t * __d);
  // `__x` must not pass `__b` before `__t` passes 1, nor stay behind it afterwards. A NaN is returned as is.
  // NOLINTNEXTLINE(misc-redundant-expression)
  const bool __clamp = (__x == __x) & ((__x < __b) == ((__t > 1) == (__b > __a)));
  return ((__t == 1) | __clamp) ? __b : __x;
}

[[nodiscard]] _CCCL_API constexpr float lerp(float __a, float __b, float __t) noexcept
{
  return ::cuda::std::__lerp(__a, __b, __t);
}

[[nodiscard]] _CCCL_API constexpr double lerp(double __a, double __b, double __t) noexcept
{
  return ::cuda::std::__lerp(__a, __b, __t);
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API constexpr long double lerp(long double __a, long double __b, long double __t) noexcept
{
  return ::cuda::std::__lerp(__a, __b, __t);
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _CCCL_HAS_FLOAT128()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __float128>)
[[nodiscard]] _CCCL_API constexpr _Tp lerp(_Tp __a, _Tp __b, _Tp __t) noexcept
{
  return ::cuda::std::__lerp(__a, __b, __t);
}
#endif // _CCCL_HAS_FLOAT128()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp lerp(_Tp __a, _Tp __b, _Tp __t) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::__lerp(
    ::cuda::std::__nvfp16_to_float(__a), ::cuda::std::__nvfp16_to_float(__b), ::cuda::std::__nvfp16_to_float(__t)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _A1, class _A2, class _A3>
[[nodiscard]]
_CCCL_API constexpr enable_if_t<is_arithmetic_v<_A1> && is_arithmetic_v<_A2> && is_arithmetic_v<_A3>,
                                __promote_t<_A1, _A2, _A3>> lerp(_A1 __a, _A2 __b, _A3 __t) noexcept
{
  using __result_type = __promote_t<_A1, _A2, _A3>;
  static_assert(!(is_same_v<_A1, __result_type> && is_same_v<_A2, __result_type> && is_same_v<_A3, __result_type>) );
  return ::cuda::std::__lerp((__result_type) __a, (__result_type) __b, (__result_type) __t);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_LERP_H
