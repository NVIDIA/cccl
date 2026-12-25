// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_HYPOT_H
#define _CUDA_STD___CMATH_HYPOT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cmath/abs.h>
#include <cuda/std/__cmath/exponential_functions.h>
#include <cuda/std/__cmath/isinf.h>
#include <cuda/std/__cmath/min_max.h>
#include <cuda/std/__cmath/roots.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__host_stdlib/math.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/promote.h>
#include <cuda/std/limits>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// hypot

#if _CCCL_CHECK_BUILTIN(builtin_hypot) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_HYPOTF(...) __builtin_hypotf(__VA_ARGS__)
#  define _CCCL_BUILTIN_HYPOT(...)  __builtin_hypot(__VA_ARGS__)
#  define _CCCL_BUILTIN_HYPOTL(...) __builtin_hypotl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_hypot)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_HYPOTF
#  undef _CCCL_BUILTIN_HYPOT
#  undef _CCCL_BUILTIN_HYPOTL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float hypot(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_HYPOTF
  return _CCCL_BUILTIN_HYPOTF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_HYPOTF ^^^ // vvv !_CCCL_BUILTIN_HYPOTF vvv
  return ::hypotf(__x, __y);
#endif // !_CCCL_BUILTIN_HYPOTF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float hypotf(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_HYPOTF
  return _CCCL_BUILTIN_HYPOTF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_HYPOTF ^^^ // vvv !_CCCL_BUILTIN_HYPOTF vvv
  return ::hypotf(__x, __y);
#endif // !_CCCL_BUILTIN_HYPOTF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double hypot(double __x, double __y) noexcept
{
#ifdef _CCCL_BUILTIN_HYPOT
  return _CCCL_BUILTIN_HYPOT(__x, __y);
#else // ^^^ _CCCL_BUILTIN_HYPOT ^^^ // vvv !_CCCL_BUILTIN_HYPOT vvv
  return ::hypot(__x, __y);
#endif // !_CCCL_BUILTIN_HYPOT
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double hypot(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_HYPOTL
  return _CCCL_BUILTIN_HYPOTL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_HYPOTL ^^^ // vvv !_CCCL_BUILTIN_HYPOTL vvv
  return ::hypotl(__x, __y);
#  endif // !_CCCL_BUILTIN_HYPOTL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double hypotl(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_HYPOTL
  return _CCCL_BUILTIN_HYPOTL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_HYPOTL ^^^ // vvv !_CCCL_BUILTIN_HYPOTL vvv
  return ::hypotl(__x, __y);
#  endif // !_CCCL_BUILTIN_HYPOTL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp hypot(_Tp __x, _Tp __y) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(
    ::cuda::std::hypotf(::cuda::std::__nvfp16_to_float(__x), ::cuda::std::__nvfp16_to_float(__y)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _A1, class _A2, enable_if_t<is_arithmetic_v<_A1> && is_arithmetic_v<_A2>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __promote_t<_A1, _A2> hypot(_A1 __x, _A2 __y) noexcept
{
  using __result_type = __promote_t<_A1, _A2>;
  static_assert(!(is_same_v<_A1, __result_type> && is_same_v<_A2, __result_type>) );
  return ::cuda::std::hypot((__result_type) __x, (__result_type) __y);
}

// hypot 3-arg

// Computes the three-dimensional hypotenuse: `std::hypot(x,y,z)`.
// The naive implementation might over-/underflow which is why this implementation is more involved:
//    If the square of an argument might run into issues, we scale the arguments appropriately.
// See https://github.com/llvm/llvm-project/issues/92782 for a detailed discussion and summary.
template <class _Tp>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline _Tp __hypot(_Tp __x, _Tp __y, _Tp __z)
{
  // Factors needed to determine if over-/underflow might happen. Between the thresholds, the sum of the three squares
  // cannot overflow and the largest square is a normal number. Above them, the arguments are scaled down. Below them,
  // they are scaled up so far that even the square of the smallest subnormal is a normal number.
  constexpr int __exp                 = ::cuda::std::numeric_limits<_Tp>::max_exponent / 2;
  constexpr _Tp __overflow_threshold  = ::cuda::std::ldexp(_Tp(1), __exp - 2);
  constexpr _Tp __underflow_threshold = ::cuda::std::ldexp(_Tp(1), -(__exp - 2));
  constexpr int __underflow_exp       = __exp + ::cuda::std::numeric_limits<_Tp>::digits;

  // Scale arguments depending on their size
  const _Tp __max_abs =
    ::cuda::std::fmax(::cuda::std::fabs(__x), ::cuda::std::fmax(::cuda::std::fabs(__y), ::cuda::std::fabs(__z)));
  // The scales are powers of two, so scaling and unscaling are exact multiplications and no division is needed. The
  // scale is selected instead of branched on: the constants are cheap and a branch splits the warp.
  const bool __big   = __max_abs > __overflow_threshold; // x*x + y*y + z*z might overflow
  const bool __small = __max_abs < __underflow_threshold; // x*x + y*y + z*z might underflow
  const _Tp __scale  = __big   ? ::cuda::std::ldexp(_Tp(1), -(__exp + 20))
                     : __small ? ::cuda::std::ldexp(_Tp(1), __underflow_exp)
                               : _Tp(1);
  const _Tp __inv_scale =
    __big     ? ::cuda::std::ldexp(_Tp(1), __exp + 20)
    : __small ? ::cuda::std::ldexp(_Tp(1), -__underflow_exp)
              : _Tp(1);
  __x *= __scale;
  __y *= __scale;
  __z *= __scale;

  // Compute hypot of scaled arguments and undo scaling. fmax ignores NaN, so an infinity is the maximum, and the
  // result is +inf even if another argument is NaN
  const _Tp __result = ::cuda::std::sqrt(__x * __x + __y * __y + __z * __z) * __inv_scale;
  return ::cuda::std::isinf(__max_abs) ? __max_abs : __result;
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float hypot(float __x, float __y, float __z) noexcept
{
  return ::cuda::std::__hypot(__x, __y, __z);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float hypotf(float __x, float __y, float __z) noexcept
{
  return ::cuda::std::__hypot(__x, __y, __z);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double hypot(double __x, double __y, double __z) noexcept
{
  return ::cuda::std::__hypot(__x, __y, __z);
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double hypot(long double __x, long double __y, long double __z) noexcept
{
  return ::cuda::std::__hypot(__x, __y, __z);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double hypotl(long double __x, long double __y, long double __z) noexcept
{
  return ::cuda::std::__hypot(__x, __y, __z);
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp hypot(_Tp __x, _Tp __y, _Tp __z) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::__hypot(
    ::cuda::std::__nvfp16_to_float(__x), ::cuda::std::__nvfp16_to_float(__y), ::cuda::std::__nvfp16_to_float(__z)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

_CCCL_TEMPLATE(class _A1, class _A2, class _A3)
_CCCL_REQUIRES(is_arithmetic_v<_A1> _CCCL_AND is_arithmetic_v<_A2> _CCCL_AND is_arithmetic_v<_A3>)
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __promote_t<_A1, _A2, _A3> hypot(_A1 __x, _A2 __y, _A3 __z) noexcept
{
  using __result_type = __promote_t<_A1, _A2, _A3>;
  static_assert(!(is_same_v<_A1, __result_type> && is_same_v<_A2, __result_type> && is_same_v<_A3, __result_type>) );
  return ::cuda::std::hypot((__result_type) __x, (__result_type) __y, (__result_type) __z);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_HYPOT_H
