//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___COMPLEX_COMPLEX_H
#define _CUDA_STD___COMPLEX_COMPLEX_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__complex/vector_support.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__floating_point/cast.h>
#include <cuda/std/__floating_point/decompose.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__fwd/complex.h>
#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__tuple_dir/tuple_element.h>
#include <cuda/std/__tuple_dir/tuple_size.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_constructible.h>
#include <cuda/std/__type_traits/is_floating_point.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

// Compatibility helpers for thrust to convert between `std::complex` and `cuda::std::complex`
// The host <complex> is intentionally not included. `std::complex` is only forward declared and all uses below are
// dependent, so they are only checked when the user has included <complex> themselves.
#if _CCCL_HOSTED()
#  define _LIBCUDACXX_ACCESS_STD_COMPLEX_REAL(__c) reinterpret_cast<const _Up(&)[2]>(__c)[0]
#  define _LIBCUDACXX_ACCESS_STD_COMPLEX_IMAG(__c) reinterpret_cast<const _Up(&)[2]>(__c)[1]
#endif // _CCCL_HOSTED()

#include <cuda/std/__cccl/prologue.h>

#ifdef LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_OPERATIONS
#  ifndef LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_MULTIPLICATION
#    define LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_MULTIPLICATION
#  endif // LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_MULTIPLICATION
#  ifndef LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_DIVISION
#    define LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_DIVISION
#  endif // LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_DIVISION
#endif // LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_OPERATIONS

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Tp>
struct __get_complex_impl;

//! @brief Aligned storage for the complex parts. Necessary to load both parts of sub 32 bit types together
template <class _Tp, bool = __is_nvfp16_v<_Tp>>
struct _LIBCUDACXX_COMPLEX_ALIGNAS __complex_parts
{
  _Tp __re_;
  _Tp __im_;
};

// TODO(cccl 4.0): remove this specialization
#if CCCL_MAJOR_VERSION < 4
//! @brief Not trivially copyable, as CCCL 3 passes `complex<__half>` and `complex<__nv_bfloat16>` by reference
template <class _Tp>
struct _LIBCUDACXX_COMPLEX_ALIGNAS __complex_parts<_Tp, true>
{
  _Tp __re_{};
  _Tp __im_{};

  _CCCL_API constexpr __complex_parts(const _Tp& __re, const _Tp& __im) noexcept
      : __re_(__re)
      , __im_(__im)
  {}

  _CCCL_API constexpr __complex_parts(const __complex_parts& __other) noexcept
  {
    _CCCL_IF_CONSTEVAL
    {
      __re_ = __other.__re_;
      __im_ = __other.__im_;
    }
    else
    {
      // Load both parts together, like the copy constructor of __half2.
      *reinterpret_cast<::cuda::std::uint32_t*>(this) =
        *reinterpret_cast<const ::cuda::std::uint32_t*>(::cuda::std::addressof(__other));
    }
  }

  _CCCL_HIDE_FROM_ABI __complex_parts& operator=(const __complex_parts&) noexcept = default;
};
#endif // CCCL_MAJOR_VERSION < 4

template <class _Tp>
class _CCCL_TYPE_VISIBILITY_DEFAULT _LIBCUDACXX_COMPLEX_ALIGNAS complex
{
  __complex_parts<_Tp> __parts_;

  template <class _Up>
  friend class complex;

  template <class _Up>
  friend struct __get_complex_impl;

  //! @brief Casts a value to another floating point type. Needed for extended floating point types without conversions
  template <class _Up>
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp __value_cast(const _Up& __v) noexcept
  {
    if constexpr ((__is_nvfp16_v<_Tp> && (is_same_v<_Up, float> || is_same_v<_Up, double>) )
                  || (__is_nvfp16_v<_Up> && (is_same_v<_Tp, float> || is_same_v<_Tp, double>) ))
    {
      return ::cuda::std::__fp_cast<_Tp>(__v);
    }
    else
    {
      return static_cast<_Tp>(__v);
    }
  }

public:
  using value_type = _Tp;

  _CCCL_API constexpr complex(const value_type& __re = value_type(), const value_type& __im = value_type()) noexcept
      : __parts_{__re, __im}
  {}

  // The copy and move operations are implicitly declared, so that they are trivial, constexpr and noexcept whenever
  // those of the parts are.

  template <class _Up, enable_if_t<__cccl_internal::__is_non_narrowing_convertible<_Tp, _Up>::value, int> = 0>
  _CCCL_API constexpr complex(const complex<_Up>& __c) noexcept
      : __parts_{__value_cast(__c.real()), __value_cast(__c.imag())}
  {}

  template <class _Up,
            enable_if_t<!__cccl_internal::__is_non_narrowing_convertible<_Tp, _Up>::value, int> = 0,
            enable_if_t<is_constructible_v<_Tp, _Up>, int>                                      = 0>
  _CCCL_API explicit constexpr complex(const complex<_Up>& __c) noexcept
      : __parts_{__value_cast(__c.real()), __value_cast(__c.imag())}
  {}

  _CCCL_API constexpr complex& operator=(const value_type& __re) noexcept
  {
    __parts_.__re_ = __re;
    __parts_.__im_ = value_type();
    return *this;
  }

  template <class _Up>
  _CCCL_API constexpr complex& operator=(const complex<_Up>& __c) noexcept
  {
    __parts_ = complex{__c}.__parts_;
    return *this;
  }

#if _CCCL_HOSTED()
  template <class _Up>
  _CCCL_API complex(const ::std::complex<_Up>& __other) noexcept
      : complex{
          complex<_Up>{_LIBCUDACXX_ACCESS_STD_COMPLEX_REAL(__other), _LIBCUDACXX_ACCESS_STD_COMPLEX_IMAG(__other)}}
  {}

  template <class _Up>
  _CCCL_API complex& operator=(const ::std::complex<_Up>& __other) noexcept
  {
    __parts_ = complex{__other}.__parts_;
    return *this;
  }

  _CCCL_HOST_API constexpr operator ::std::complex<_Tp>() const noexcept
  {
    return {__parts_.__re_, __parts_.__im_};
  }
#endif // _CCCL_HOSTED()

  [[nodiscard]] _CCCL_API constexpr value_type real() const noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      const __complex_parts<_Tp> __copy = __parts_;
      return __copy.__re_;
    }
    else
    {
      return __parts_.__re_;
    }
  }
  [[nodiscard]] _CCCL_API constexpr value_type imag() const noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      const __complex_parts<_Tp> __copy = __parts_;
      return __copy.__im_;
    }
    else
    {
      return __parts_.__im_;
    }
  }

  _CCCL_API constexpr void real(value_type __re) noexcept
  {
    __parts_.__re_ = __re;
  }
  _CCCL_API constexpr void imag(value_type __im) noexcept
  {
    __parts_.__im_ = __im;
  }

  // Those additional volatile overloads are meant to help with reductions in thrust
  [[nodiscard]] _CCCL_API value_type real() const volatile noexcept
  {
    return __parts_.__re_;
  }
  [[nodiscard]] _CCCL_API value_type imag() const volatile noexcept
  {
    return __parts_.__im_;
  }

  // The volatile assignment of __half and __nv_bfloat16 returns a reference to the volatile part. GCC warns if it is
  // discarded
  _CCCL_API void real(value_type __re) volatile noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      [[maybe_unused]] auto& __part = (__parts_.__re_ = __re);
    }
    else
    {
      __parts_.__re_ = __re;
    }
  }
  _CCCL_API void imag(value_type __im) volatile noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      [[maybe_unused]] auto& __part = (__parts_.__im_ = __im);
    }
    else
    {
      __parts_.__im_ = __im;
    }
  }

  _CCCL_API constexpr complex& operator+=(const value_type& __re) noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      __parts_.__re_ = __hadd(__parts_.__re_, __re); // NOLINT(cccl-avoid-adl)
    }
    else
    {
      __parts_.__re_ += __re;
    }
    return *this;
  }
  _CCCL_API constexpr complex& operator-=(const value_type& __re) noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      __parts_.__re_ = __hsub(__parts_.__re_, __re); // NOLINT(cccl-avoid-adl)
    }
    else
    {
      __parts_.__re_ -= __re;
    }
    return *this;
  }
  _CCCL_API constexpr complex& operator*=(const value_type& __re) noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      // NOLINTBEGIN(cccl-avoid-adl)
      __parts_.__re_ = __hmul(__parts_.__re_, __re);
      __parts_.__im_ = __hmul(__parts_.__im_, __re);
      // NOLINTEND(cccl-avoid-adl)
    }
    else
    {
      __parts_.__re_ *= __re;
      __parts_.__im_ *= __re;
    }
    return *this;
  }
  _CCCL_API constexpr complex& operator/=(const value_type& __re) noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      // NOLINTBEGIN(cccl-avoid-adl)
      __parts_.__re_ = __hdiv(__parts_.__re_, __re);
      __parts_.__im_ = __hdiv(__parts_.__im_, __re);
      // NOLINTEND(cccl-avoid-adl)
    }
    else
    {
      __parts_.__re_ /= __re;
      __parts_.__im_ /= __re;
    }
    return *this;
  }

  // Not templates, so that operator+= and operator-= accept every operand that converts to complex: `__z += {1, 2}`
  _CCCL_API constexpr complex& operator+=(const complex& __c) noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      const __complex_parts<_Tp> __lhs = __parts_;
      const __complex_parts<_Tp> __rhs = __c.__parts_;
      // NOLINTNEXTLINE(cccl-avoid-adl)
      __parts_ = {__hadd(__lhs.__re_, __rhs.__re_), __hadd(__lhs.__im_, __rhs.__im_)};
    }
    else
    {
      __parts_.__re_ += __c.__parts_.__re_;
      __parts_.__im_ += __c.__parts_.__im_;
    }
    return *this;
  }
  template <class _Up>
  _CCCL_API constexpr complex& operator+=(const complex<_Up>& __c) noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp> || __is_nvfp16_v<_Up>)
    { // A __half or __nv_bfloat16 is not a valid operand of the built-in operator
      *this += complex{__c};
    }
    else
    {
      __parts_.__re_ += __c.real();
      __parts_.__im_ += __c.imag();
    }
    return *this;
  }
  _CCCL_API constexpr complex& operator-=(const complex& __c) noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      const __complex_parts<_Tp> __lhs = __parts_;
      const __complex_parts<_Tp> __rhs = __c.__parts_;
      // NOLINTNEXTLINE(cccl-avoid-adl)
      __parts_ = {__hsub(__lhs.__re_, __rhs.__re_), __hsub(__lhs.__im_, __rhs.__im_)};
    }
    else
    {
      __parts_.__re_ -= __c.__parts_.__re_;
      __parts_.__im_ -= __c.__parts_.__im_;
    }
    return *this;
  }
  template <class _Up>
  _CCCL_API constexpr complex& operator-=(const complex<_Up>& __c) noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp> || __is_nvfp16_v<_Up>)
    { // A __half or __nv_bfloat16 is not a valid operand of the built-in operator
      *this -= complex{__c};
    }
    else
    {
      __parts_.__re_ -= __c.real();
      __parts_.__im_ -= __c.imag();
    }
    return *this;
  }

  //! Implements operator==, which is not a member of complex.
  [[nodiscard]] _CCCL_TRIVIAL_API constexpr bool __equal(const complex& __other) const noexcept
  {
    if constexpr (__is_nvfp16_v<_Tp>)
    {
      const __complex_parts<_Tp> __lhs = __parts_;
      const __complex_parts<_Tp> __rhs = __other.__parts_;
      // Both parts are compared before the results are combined, because the compiler loads the parts one by one
      // again if the second comparison depends on the first
      // NOLINTBEGIN(cccl-avoid-adl)
      const bool __re_equal = __heq(__lhs.__re_, __rhs.__re_);
      const bool __im_equal = __heq(__lhs.__im_, __rhs.__im_);
      // NOLINTEND(cccl-avoid-adl)
      return __re_equal && __im_equal;
    }
    else
    {
      return __parts_.__re_ == __other.__parts_.__re_ && __parts_.__im_ == __other.__parts_.__im_;
    }
  }
};

template <class _Tp, class _Up>
_CCCL_API _CCCL_CONSTEXPR_COMPLEX complex<_Tp>& operator*=(complex<_Tp>& __lhs, const complex<_Up>& __rhs) noexcept
{
  __lhs = __lhs * complex<_Tp>(__rhs.real(), __rhs.imag());
  return __lhs;
}
template <class _Tp, class _Up>
_CCCL_API _CCCL_CONSTEXPR_COMPLEX complex<_Tp>& operator/=(complex<_Tp>& __lhs, const complex<_Up>& __rhs) noexcept
{
  __lhs = __lhs / complex<_Tp>(__rhs.real(), __rhs.imag());
  return __lhs;
}

// 26.3.6 operators:
_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator+(const complex<_Tp>& __x, const complex<_Tp>& __y) noexcept
{
  complex<_Tp> __t(__x);
  __t += __y;
  return __t;
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator+(const complex<_Tp>& __x, const _Tp& __y) noexcept
{
  complex<_Tp> __t(__x);
  __t += __y;
  return __t;
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator+(const _Tp& __x, const complex<_Tp>& __y) noexcept
{
  complex<_Tp> __t(__y);
  __t += __x;
  return __t;
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator-(const complex<_Tp>& __x, const complex<_Tp>& __y) noexcept
{
  complex<_Tp> __t(__x);
  __t -= __y;
  return __t;
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator-(const complex<_Tp>& __x, const _Tp& __y) noexcept
{
  complex<_Tp> __t(__x);
  __t -= __y;
  return __t;
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator-(const _Tp& __x, const complex<_Tp>& __y) noexcept
{
  complex<_Tp> __t(-__y);
  __t += __x;
  return __t;
}
_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API _CCCL_CONSTEXPR_COMPLEX complex<_Tp>
operator*(const complex<_Tp>& __z, const complex<_Tp>& __w) noexcept
{
  _Tp __a = __z.real();
  _Tp __b = __z.imag();
  _Tp __c = __w.real();
  _Tp __d = __w.imag();

#ifdef _CCCL_BUILTIN_IS_CONSTANT_EVALUATED
  // Avoid floating point operations that are invalid during constant evaluation
  _CCCL_IF_CONSTEVAL
  {
    const bool __z_zero = __a == _Tp(0) && __b == _Tp(0);
    const bool __w_zero = __c == _Tp(0) && __d == _Tp(0);
    const bool __z_inf  = ::cuda::std::isinf(__a) || ::cuda::std::isinf(__b);
    const bool __w_inf  = ::cuda::std::isinf(__c) || ::cuda::std::isinf(__d);
    const bool __z_nan  = !__z_inf
                       && ((::cuda::std::isnan(__a) && ::cuda::std::isnan(__b))
                           || (::cuda::std::isnan(__a) && __b == _Tp(0)) || (__a == _Tp(0) && ::cuda::std::isnan(__b)));
    const bool __w_nan  = !__w_inf
                       && ((::cuda::std::isnan(__c) && ::cuda::std::isnan(__d))
                           || (::cuda::std::isnan(__c) && __d == _Tp(0)) || (__c == _Tp(0) && ::cuda::std::isnan(__d)));
    if (__z_nan || __w_nan)
    {
      return complex<_Tp>(numeric_limits<_Tp>::quiet_NaN(), _Tp(0));
    }
    if (__z_inf || __w_inf)
    {
      if (__z_zero || __w_zero)
      {
        return complex<_Tp>(numeric_limits<_Tp>::quiet_NaN(), _Tp(0));
      }
      return complex<_Tp>(numeric_limits<_Tp>::infinity(), numeric_limits<_Tp>::infinity());
    }
    const bool __z_nonzero_nan = !__z_inf && !__z_nan && (::cuda::std::isnan(__a) || ::cuda::std::isnan(__b));
    const bool __w_nonzero_nan = !__w_inf && !__w_nan && (::cuda::std::isnan(__c) || ::cuda::std::isnan(__d));
    if (__z_nonzero_nan || __w_nonzero_nan)
    {
      return complex<_Tp>(numeric_limits<_Tp>::quiet_NaN(), _Tp(0));
    }
  }
#endif // _CCCL_BUILTIN_IS_CONSTANT_EVALUATED

  __abcd_results<_Tp> __partials = ::cuda::std::__complex_calculate_partials(__a, __b, __c, __d);

  _Tp __x = __partials.__ac - __partials.__bd;
  _Tp __y = __partials.__ad + __partials.__bc;
#ifndef LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_MULTIPLICATION
  if (::cuda::std::isnan(__x) && ::cuda::std::isnan(__y))
  {
    bool __recalc = false;
    if (::cuda::std::isinf(__a) || ::cuda::std::isinf(__b))
    {
      __a = ::cuda::std::copysign(::cuda::std::isinf(__a) ? _Tp(1) : _Tp(0), __a);
      __b = ::cuda::std::copysign(::cuda::std::isinf(__b) ? _Tp(1) : _Tp(0), __b);
      if (::cuda::std::isnan(__c))
      {
        __c = ::cuda::std::copysign(_Tp(0), __c);
      }
      if (::cuda::std::isnan(__d))
      {
        __d = ::cuda::std::copysign(_Tp(0), __d);
      }
      __recalc = true;
    }
    if (::cuda::std::isinf(__c) || ::cuda::std::isinf(__d))
    {
      __c = ::cuda::std::copysign(::cuda::std::isinf(__c) ? _Tp(1) : _Tp(0), __c);
      __d = ::cuda::std::copysign(::cuda::std::isinf(__d) ? _Tp(1) : _Tp(0), __d);
      if (::cuda::std::isnan(__a))
      {
        __a = ::cuda::std::copysign(_Tp(0), __a);
      }
      if (::cuda::std::isnan(__b))
      {
        __b = ::cuda::std::copysign(_Tp(0), __b);
      }
      __recalc = true;
    }
    if (!__recalc
        && (::cuda::std::isinf(__partials.__ac) || ::cuda::std::isinf(__partials.__bd)
            || ::cuda::std::isinf(__partials.__ad) || ::cuda::std::isinf(__partials.__bc)))
    {
      if (::cuda::std::isnan(__a))
      {
        __a = ::cuda::std::copysign(_Tp(0), __a);
      }
      if (::cuda::std::isnan(__b))
      {
        __b = ::cuda::std::copysign(_Tp(0), __b);
      }
      if (::cuda::std::isnan(__c))
      {
        __c = ::cuda::std::copysign(_Tp(0), __c);
      }
      if (::cuda::std::isnan(__d))
      {
        __d = ::cuda::std::copysign(_Tp(0), __d);
      }
      __recalc = true;
    }
    if (__recalc)
    {
      __partials = ::cuda::std::__complex_calculate_partials(__a, __b, __c, __d);

      __x = numeric_limits<_Tp>::infinity() * (__partials.__ac - __partials.__bd);
      __y = numeric_limits<_Tp>::infinity() * (__partials.__ad + __partials.__bc);
    }
  }
#endif // LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_MULTIPLICATION
  return complex<_Tp>(__x, __y);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator*(const complex<_Tp>& __x, const _Tp& __y) noexcept
{
  complex<_Tp> __t(__x);
  __t *= __y;
  return __t;
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator*(const _Tp& __x, const complex<_Tp>& __y) noexcept
{
  complex<_Tp> __t(__y);
  __t *= __x;
  return __t;
}

//! @brief Returns the unbiased exponent field of the larger part, which is much cheaper on the device than @c logb.
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr int __complex_exponent(_Tp __re, _Tp __im) noexcept
{
#if !_CCCL_HAS_CONSTEXPR_BIT_CAST()
  _CCCL_IF_CONSTEVAL_DEFAULT
  {
    if (!::cuda::std::isfinite(__re) || !::cuda::std::isfinite(__im))
    {
      return numeric_limits<_Tp>::max_exponent;
    }
    const _Tp __logb = ::cuda::std::logb(::cuda::std::fmax(::cuda::std::fabs(__re), ::cuda::std::fabs(__im)));
    return ::cuda::std::isfinite(__logb) ? static_cast<int>(__logb) : numeric_limits<_Tp>::min_exponent - 2;
  }
  else
#endif // !_CCCL_HAS_CONSTEXPR_BIT_CAST()
  {
    return (::cuda::std::max) (::cuda::std::__fp_get_exp(__re), ::cuda::std::__fp_get_exp(__im));
  }
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API _CCCL_CONSTEXPR_COMPLEX complex<_Tp>
operator/(const complex<_Tp>& __z, const complex<_Tp>& __w) noexcept
{
  int __ilogbw = 0;
  _Tp __a      = __z.real();
  _Tp __b      = __z.imag();
  _Tp __c      = __w.real();
  _Tp __d      = __w.imag();
  // A finite divisor with one zero component divides each part of a finite dividend directly: one rounding per
  // part, and no scaling that could flush a small part next to a large one, as in (3e38f, 0x1p-149f) / (1, 0).
  if (__c == _Tp(0) || __d == _Tp(0))
  {
    if (::cuda::std::isfinite(__a) && ::cuda::std::isfinite(__b) && ::cuda::std::isfinite(__c + __d) && __c != __d)
    {
      return (__d == _Tp(0)) ? complex<_Tp>(__a / __c, __b / __c) : complex<_Tp>(__b / __d, -__a / __d);
    }
  }
  _Tp __logbw = ::cuda::std::logb(::cuda::std::fmax(::cuda::std::fabs(__c), ::cuda::std::fabs(__d)));
  if (::cuda::std::isfinite(__logbw))
  {
    __ilogbw = static_cast<int>(__logbw);
    __c      = ::cuda::std::__constexpr_scalbn(__c, -__ilogbw);
    __d      = ::cuda::std::__constexpr_scalbn(__d, -__ilogbw);
  }

#ifdef _CCCL_BUILTIN_IS_CONSTANT_EVALUATED
  // Avoid floating point operations that are invalid during constant evaluation
  _CCCL_IF_CONSTEVAL
  {
    bool __z_zero = __a == _Tp(0) && __b == _Tp(0);
    bool __w_zero = __c == _Tp(0) && __d == _Tp(0);
    bool __z_inf  = ::cuda::std::isinf(__a) || ::cuda::std::isinf(__b);
    bool __w_inf  = ::cuda::std::isinf(__c) || ::cuda::std::isinf(__d);
    bool __z_nan  = !__z_inf
                 && ((::cuda::std::isnan(__a) && ::cuda::std::isnan(__b)) || (::cuda::std::isnan(__a) && __b == _Tp(0))
                     || (__a == _Tp(0) && ::cuda::std::isnan(__b)));
    bool __w_nan  = !__w_inf
                 && ((::cuda::std::isnan(__c) && ::cuda::std::isnan(__d)) || (::cuda::std::isnan(__c) && __d == _Tp(0))
                     || (__c == _Tp(0) && ::cuda::std::isnan(__d)));
    if ((__z_nan || __w_nan) || (__z_inf && __w_inf))
    {
      return complex<_Tp>(numeric_limits<_Tp>::quiet_NaN(), _Tp(0));
    }
    bool __z_nonzero_nan = !__z_inf && !__z_nan && (::cuda::std::isnan(__a) || ::cuda::std::isnan(__b));
    bool __w_nonzero_nan = !__w_inf && !__w_nan && (::cuda::std::isnan(__c) || ::cuda::std::isnan(__d));
    if (__z_nonzero_nan || __w_nonzero_nan)
    {
      if (__w_zero)
      {
        return complex<_Tp>(numeric_limits<_Tp>::infinity(), numeric_limits<_Tp>::infinity());
      }
      return complex<_Tp>(numeric_limits<_Tp>::quiet_NaN(), _Tp(0));
    }
    if (__w_inf)
    {
      return complex<_Tp>(_Tp(0), _Tp(0));
    }
    if (__z_inf)
    {
      return complex<_Tp>(numeric_limits<_Tp>::infinity(), numeric_limits<_Tp>::infinity());
    }
    if (__w_zero)
    {
      if (__z_zero)
      {
        return complex<_Tp>(numeric_limits<_Tp>::quiet_NaN(), _Tp(0));
      }
      return complex<_Tp>(numeric_limits<_Tp>::infinity(), numeric_limits<_Tp>::infinity());
    }
  }
#endif // _CCCL_BUILTIN_IS_CONSTANT_EVALUATED

  // Scale the dividend too, so that the partial products can neither overflow nor become subnormal. Its larger
  // component is scaled far up, which keeps the bits of the smaller one. The special case handling below keeps using
  // the unscaled __a and __b.
  int __ilogbz        = 0;
  _Tp __as            = __a;
  _Tp __bs            = __b;
  constexpr int __max = numeric_limits<_Tp>::max_exponent - 1;
  const int __expz    = ::cuda::std::__complex_exponent(__a, __b);
  if (__expz <= __max)
  {
    // |__c| and |__d| are below 2, so the sums are finite if the dividend is below 2^(__max - 2): a larger one is
    // scaled down to there. A smaller one is only scaled up to 2^(__max - 8), which keeps the quotients below
    // 2^(__max - 6): above that the device calls a slow division for double. A scale above 2^__max is not needed to
    // make a subnormal number normal, so the scale is a single normal factor.
    __ilogbz          = (::cuda::std::max) (__expz - ::cuda::std::clamp(__expz, __max - 9, __max - 3), -__max);
    const _Tp __scale = ::cuda::std::__constexpr_exp2<_Tp>(-__ilogbz);
    __as              = __a * __scale;
    __bs              = __b * __scale;
  }

  __abcd_results<_Tp> __partials = ::cuda::std::__complex_calculate_partials(__as, __bs, __c, __d);
  __ab_results<_Tp> __denom_vec  = ::cuda::std::__complex_piecewise_mul(__c, __d, __c, __d);

  _Tp __denom = __denom_vec.__a + __denom_vec.__b;
  _Tp __x     = ::cuda::std::__constexpr_scalbn((__partials.__ac + __partials.__bd) / __denom, __ilogbz - __ilogbw);
  _Tp __y     = ::cuda::std::__constexpr_scalbn((__partials.__bc - __partials.__ad) / __denom, __ilogbz - __ilogbw);
#ifndef LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_DIVISION
  if (::cuda::std::isnan(__x) && ::cuda::std::isnan(__y))
  {
    if ((__denom == _Tp(0)) && (!::cuda::std::isnan(__a) || !::cuda::std::isnan(__b)))
    {
      __x = ::cuda::std::copysign(numeric_limits<_Tp>::infinity(), __c) * __a;
      __y = ::cuda::std::copysign(numeric_limits<_Tp>::infinity(), __c) * __b;
    }
    else if ((::cuda::std::isinf(__a) || ::cuda::std::isinf(__b)) && ::cuda::std::isfinite(__c)
             && ::cuda::std::isfinite(__d))
    {
      __a = ::cuda::std::copysign(::cuda::std::isinf(__a) ? _Tp(1) : _Tp(0), __a);
      __b = ::cuda::std::copysign(::cuda::std::isinf(__b) ? _Tp(1) : _Tp(0), __b);
      __x = numeric_limits<_Tp>::infinity() * (__a * __c + __b * __d);
      __y = numeric_limits<_Tp>::infinity() * (__b * __c - __a * __d);
    }
    else if (::cuda::std::isinf(__logbw) && __logbw > _Tp(0) && ::cuda::std::isfinite(__a)
             && ::cuda::std::isfinite(__b))
    {
      __c = ::cuda::std::copysign(::cuda::std::isinf(__c) ? _Tp(1) : _Tp(0), __c);
      __d = ::cuda::std::copysign(::cuda::std::isinf(__d) ? _Tp(1) : _Tp(0), __d);
      __x = _Tp(0) * (__a * __c + __b * __d);
      __y = _Tp(0) * (__b * __c - __a * __d);
    }
  }
#endif // LIBCUDACXX_ENABLE_SIMPLIFIED_COMPLEX_DIVISION
  return complex<_Tp>(__x, __y);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator/(const complex<_Tp>& __x, const _Tp& __y) noexcept
{
  return complex<_Tp>(__x.real() / __y, __x.imag() / __y);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator/(const _Tp& __x, const complex<_Tp>& __y) noexcept
{
  complex<_Tp> __t(__x);
  __t /= __y;
  return __t;
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator+(const complex<_Tp>& __x) noexcept
{
  return __x;
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr complex<_Tp> operator-(const complex<_Tp>& __x) noexcept
{
  return complex<_Tp>(-__x.real(), -__x.imag());
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr bool operator==(const complex<_Tp>& __x, const complex<_Tp>& __y) noexcept
{
  return __x.__equal(__y);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr bool operator==(const complex<_Tp>& __x, const _Tp& __y) noexcept
{
  return __x.real() == __y && __x.imag() == _Tp(0);
}

#if _CCCL_STD_VER <= 2017
_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr bool operator==(const _Tp& __x, const complex<_Tp>& __y) noexcept
{
  return __x == __y.real() && _Tp(0) == __y.imag();
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr bool operator!=(const complex<_Tp>& __x, const complex<_Tp>& __y) noexcept
{
  return !(__x == __y);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr bool operator!=(const complex<_Tp>& __x, const _Tp& __y) noexcept
{
  return !(__x == __y);
}

template <class _Tp>
[[nodiscard]] _CCCL_API constexpr bool operator!=(const _Tp& __x, const complex<_Tp>& __y) noexcept
{
  return !(__x == __y);
}
#endif // _CCCL_STD_VER <= 2017

#if _CCCL_HOSTED()
_CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Up>
[[nodiscard]] _CCCL_API constexpr bool operator==(const complex<_Tp>& __x, const ::std::complex<_Up>& __y) noexcept
{
  return __x.real() == _LIBCUDACXX_ACCESS_STD_COMPLEX_REAL(__y)
      && __x.imag() == _LIBCUDACXX_ACCESS_STD_COMPLEX_IMAG(__y);
}

#  if _CCCL_STD_VER <= 2017
_CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Up>
[[nodiscard]] _CCCL_API constexpr bool operator==(const ::std::complex<_Up>& __x, const complex<_Tp>& __y) noexcept
{
  return __y.real() == _LIBCUDACXX_ACCESS_STD_COMPLEX_REAL(__x)
      && __y.imag() == _LIBCUDACXX_ACCESS_STD_COMPLEX_IMAG(__x);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Up>
[[nodiscard]] _CCCL_API constexpr bool operator!=(const complex<_Tp>& __x, const ::std::complex<_Up>& __y) noexcept
{
  return !(__x == __y);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Up>
[[nodiscard]] _CCCL_API constexpr bool operator!=(const ::std::complex<_Up>& __x, const complex<_Tp>& __y) noexcept
{
  return !(__x == __y);
}
#  endif // _CCCL_STD_VER <= 2017
#endif // _CCCL_HOSTED()

// real

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr _Tp real(const complex<_Tp>& __c) noexcept
{
  return __c.real();
}

// 26.3.7 values:

template <class _Tp, bool = is_integral_v<_Tp>, bool = is_floating_point_v<_Tp> || __is_nvfp16_v<_Tp>>
struct __cccl_complex_overload_traits
{};

// Integral Types
template <class _Tp>
struct __cccl_complex_overload_traits<_Tp, true, false>
{
  using _ValueType _CCCL_NODEBUG   = double;
  using _ComplexType _CCCL_NODEBUG = complex<double>;
};

// Floating point types, including __half and __nv_bfloat16
template <class _Tp>
struct __cccl_complex_overload_traits<_Tp, false, true>
{
  using _ValueType _CCCL_NODEBUG   = _Tp;
  using _ComplexType _CCCL_NODEBUG = complex<_Tp>;
};

template <class _Tp>
using __cccl_complex_value_type _CCCL_NODEBUG = typename __cccl_complex_overload_traits<_Tp>::_ValueType;

template <class _Tp>
using __cccl_complex_complex_type _CCCL_NODEBUG = typename __cccl_complex_overload_traits<_Tp>::_ComplexType;

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr __cccl_complex_value_type<_Tp> real(_Tp __re) noexcept
{
  return __re;
}

// imag

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr _Tp imag(const complex<_Tp>& __c) noexcept
{
  return __c.imag();
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr __cccl_complex_value_type<_Tp> imag(_Tp) noexcept
{
  return 0;
}

#if _CCCL_HOSTED()
//! The type whose stream operators read and write the parts of a @c complex<_Tp>. The standard library has no stream
//! operators for __half and __nv_bfloat16.
template <class _Tp>
using __complex_stream_value_t _CCCL_NODEBUG = conditional_t<__is_nvfp16_v<_Tp>, float, _Tp>;

// The stream operators do not need the host <complex> to be included, only the complete stream types at instantiation.
template <class _Tp, class _CharT, class _Traits>
_CCCL_HOST_API ::std::basic_istream<_CharT, _Traits>&
operator>>(::std::basic_istream<_CharT, _Traits>& __is, complex<_Tp>& __x)
{
  using _Up = __complex_stream_value_t<_Tp>;
  _Up __re{};
  _Up __im{};
  _CharT __ch{};
  __is >> __ch;
  if (__ch == _CharT('('))
  {
    __is >> __re >> __ch;
    if (__ch == _CharT(','))
    {
      __is >> __im >> __ch;
      if (__ch == _CharT(')'))
      {
        __x = complex<_Up>(__re, __im);
      }
      else
      {
        __is.setstate(__is.failbit);
      }
    }
    else if (__ch == _CharT(')'))
    {
      __x = complex<_Up>(__re);
    }
    else
    {
      __is.setstate(__is.failbit);
    }
  }
  else
  {
    __is.putback(__ch);
    __is >> __re;
    __x = complex<_Up>(__re);
  }
  return __is;
}

// Counts the characters written to it, so that the width can be applied to the whole output without a string stream
template <class _CharT, class _Traits>
class __complex_counting_streambuf : public ::std::basic_streambuf<_CharT, _Traits>
{
  // `std::streamsize` is declared in <ios>, which is not included here, so take it from the dependent base instead
  using __streamsize_t _CCCL_NODEBUG =
    decltype(::cuda::std::declval<::std::basic_streambuf<_CharT, _Traits>&>().sputn(nullptr, 0));

public:
  __streamsize_t __count_ = 0;

protected:
  _CCCL_HOST_API typename _Traits::int_type overflow(typename _Traits::int_type __c) override
  {
    if (!_Traits::eq_int_type(__c, _Traits::eof()))
    {
      ++__count_;
    }
    return _Traits::not_eof(__c);
  }

  _CCCL_HOST_API __streamsize_t xsputn(const _CharT*, __streamsize_t __n) override
  {
    __count_ += __n;
    return __n;
  }
};

template <class _Tp, class _CharT, class _Traits>
_CCCL_HOST_API ::std::basic_ostream<_CharT, _Traits>&
operator<<(::std::basic_ostream<_CharT, _Traits>& __os, const complex<_Tp>& __x)
{
  const complex<__complex_stream_value_t<_Tp>> __value{__x};
  const auto __width = __os.width();
  __os.width(0);
  if (__width <= 0)
  {
    return __os << __os.widen('(') << __value.real() << __os.widen(',') << __value.imag() << __os.widen(')');
  }
  // [complex.ops] applies the width to the whole "(re,im)" output, so determine its length first
  __complex_counting_streambuf<_CharT, _Traits> __buf;
  ::std::basic_ostream<_CharT, _Traits> __tmp(&__buf);
  // do not use copyfmt, it would invoke the callbacks registered on __os and copy its exception mask and tie
  __tmp.flags(__os.flags());
  __tmp.imbue(__os.getloc());
  __tmp.precision(__os.precision());
  __tmp << __os.widen('(') << __value.real() << __os.widen(',') << __value.imag() << __os.widen(')');
  const bool __left = (__os.flags() & __os.adjustfield) == __os.left;
  for (auto __pad = __width - __buf.__count_; !__left && __pad > 0; --__pad)
  {
    __os.put(__os.fill());
  }
  __os << __os.widen('(') << __value.real() << __os.widen(',') << __value.imag() << __os.widen(')');
  for (auto __pad = __width - __buf.__count_; __left && __pad > 0; --__pad)
  {
    __os.put(__os.fill());
  }
  return __os;
}
#endif // _CCCL_HOSTED()

// specialize cuda::std::tuple_size and cuda::std::tuple_element for cuda::std::complex

template <class _Tp>
struct _CCCL_TYPE_VISIBILITY_DEFAULT tuple_size<complex<_Tp>> : integral_constant<size_t, 2>
{};

template <size_t _Ip, class _Tp>
struct _CCCL_TYPE_VISIBILITY_DEFAULT tuple_element<_Ip, complex<_Tp>>
{
  static_assert(_Ip < 2, "Index out of bounds in cuda::std::tuple_element<cuda::std::complex<_Tp>>");
  using type _CCCL_NODEBUG = _Tp;
};

_CCCL_END_NAMESPACE_CUDA_STD

// tuple protocol for cuda::std::complex

_CCCL_BEGIN_NAMESPACE_STD

template <class _Tp>
struct tuple_size<::cuda::std::complex<_Tp>> : ::cuda::std::integral_constant<::cuda::std::size_t, 2>
{};

template <::cuda::std::size_t _Ip, class _Tp>
struct tuple_element<_Ip, ::cuda::std::complex<_Tp>>
{
  static_assert(_Ip < 2, "Index out of bounds in std::tuple_element<cuda::std::complex<_Tp>>");
  using type _CCCL_NODEBUG = _Tp;
};

_CCCL_END_NAMESPACE_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___COMPLEX_COMPLEX_H
