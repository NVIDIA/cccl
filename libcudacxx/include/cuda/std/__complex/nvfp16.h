//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CUDA_COMPLEX_NVFP16_H
#define _CUDA_STD___CUDA_COMPLEX_NVFP16_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _LIBCUDACXX_HAS_NVFP16()

#  include <cuda/std/__complex/complex.h>
#  include <cuda/std/__complex/tuple.h>
#  include <cuda/std/__complex/vector_support.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/enable_if.h>
#  include <cuda/std/__type_traits/is_constructible.h>
#  include <cuda/std/__utility/move.h>

// complex<__half> stores a __half2, which requires the complete type. The push and pop keep the header from
// changing the diagnostic state.
_CCCL_DIAG_PUSH
#  include <cuda_fp16.h>
_CCCL_DIAG_POP

// todo: find a way to get rid of this include
#  if _CCCL_HOSTED()
#    include <complex> // for std::complex stream operators
#  endif // _CCCL_HOSTED()

#  include <cuda/std/__cccl/prologue.h>

// This is a workaround against the user defining macros __CUDA_NO_HALF_CONVERSIONS__ __CUDA_NO_HALF_OPERATORS__
namespace __cccl_internal
{
template <>
struct __is_non_narrowing_convertible<__half, float>
{
  static constexpr bool value = true;
};

template <>
struct __is_non_narrowing_convertible<__half, double>
{
  static constexpr bool value = true;
};

template <>
struct __is_non_narrowing_convertible<float, __half>
{
  static constexpr bool value = true;
};

template <>
struct __is_non_narrowing_convertible<double, __half>
{
  static constexpr bool value = true;
};
} // namespace __cccl_internal

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <>
inline constexpr size_t __complex_alignment_v<__half> = alignof(__half2);

template <>
struct __cccl_complex_overload_traits<__half, false, false>
{
  using _ValueType _CCCL_NODEBUG   = __half;
  using _ComplexType _CCCL_NODEBUG = complex<__half>;
};

#  if _CCCL_TILE_COMPILATION()
struct _CCCL_TYPE_VISIBILITY_DEFAULT _CCCL_ALIGNAS(alignof(__half2)) __complex_fake_half2
{
  _CCCL_HIDE_FROM_ABI __complex_fake_half2() noexcept = default;
  _CCCL_API __complex_fake_half2(__half x, __half y) noexcept
      : x(x)
      , y(y)
  {}
  __half x;
  __half y;
};
using __complex_half_repr_t _CCCL_NODEBUG = __complex_fake_half2;
#  else // ^^^ _CCCL_TILE_COMPILATION() ^^^ / vvv !_CCCL_TILE_COMPILATION()
template <>
struct __type_to_vector<__half>
{
  using __type _CCCL_NODEBUG = __half2;
};

using __complex_half_repr_t _CCCL_NODEBUG = __half2;
#  endif // !_CCCL_TILE_COMPILATION()

template <>
class _CCCL_TYPE_VISIBILITY_DEFAULT _CCCL_ALIGNAS(alignof(__half2)) complex<__half>
{
  __complex_half_repr_t __repr_;

  template <class _Up>
  friend class complex;

  template <class _Up>
  friend struct __get_complex_impl;

  template <class _Tp>
  [[nodiscard]] _CCCL_API static __half __convert_to_half(const _Tp& __value) noexcept
  {
    return __value;
  }

  [[nodiscard]] _CCCL_API static __half __convert_to_half(const float& __value) noexcept
  {
    return ::__float2half(__value);
  }

  [[nodiscard]] _CCCL_API static __half __convert_to_half(const double& __value) noexcept
  {
    return ::__double2half(__value);
  }

public:
  using value_type = __half;

  _CCCL_API inline complex(const value_type& __re = value_type(), const value_type& __im = value_type()) noexcept
      : __repr_(__re, __im)
  {}

#  if !_CCCL_COMPILER(GCC, <, 10) // Old GCC considers those as deleted
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_HIDE_FROM_ABI complex(const complex&) noexcept = default;
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_HIDE_FROM_ABI complex(complex&&) noexcept = default;

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_HIDE_FROM_ABI complex& operator=(const complex&) noexcept = default;
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_HIDE_FROM_ABI complex& operator=(complex&&) noexcept = default;
#  endif // !_CCCL_COMPILER(GCC, <, 10)

  template <class _Up, enable_if_t<__cccl_internal::__is_non_narrowing_convertible<value_type, _Up>::value, int> = 0>
  _CCCL_API inline complex(const complex<_Up>& __c)
      : __repr_(__convert_to_half(__c.real()), __convert_to_half(__c.imag()))
  {}

  template <class _Up,
            enable_if_t<!__cccl_internal::__is_non_narrowing_convertible<value_type, _Up>::value, int> = 0,
            enable_if_t<is_constructible_v<value_type, _Up>, int>                                      = 0>
  _CCCL_API inline explicit complex(const complex<_Up>& __c)
      : __repr_(__convert_to_half(__c.real()), __convert_to_half(__c.imag()))
  {}

  _CCCL_API inline complex& operator=(const value_type& __re)
  {
    __repr_.x = __re;
    __repr_.y = value_type();
    return *this;
  }

  template <class _Up>
  _CCCL_API inline complex& operator=(const complex<_Up>& __c)
  {
    __repr_.x = __convert_to_half(__c.real());
    __repr_.y = __convert_to_half(__c.imag());
    return *this;
  }

#  if _CCCL_HOSTED()
  template <class _Up>
  _CCCL_API inline complex(const ::std::complex<_Up>& __other)
      : __repr_(_LIBCUDACXX_ACCESS_STD_COMPLEX_REAL(__other), _LIBCUDACXX_ACCESS_STD_COMPLEX_IMAG(__other))
  {}

  template <class _Up>
  _CCCL_API inline complex& operator=(const ::std::complex<_Up>& __other)
  {
    __repr_.x = _LIBCUDACXX_ACCESS_STD_COMPLEX_REAL(__other);
    __repr_.y = _LIBCUDACXX_ACCESS_STD_COMPLEX_IMAG(__other);
    return *this;
  }

  _CCCL_HOST_API operator ::std::complex<value_type>() const
  {
    return {__repr_.x, __repr_.y};
  }
#  endif // _CCCL_HOSTED()

  [[nodiscard]] _CCCL_API value_type real() const
  {
    return __repr_.x;
  }
  [[nodiscard]] _CCCL_API value_type imag() const
  {
    return __repr_.y;
  }

  _CCCL_API inline void real(value_type __re)
  {
    __repr_.x = __re;
  }
  _CCCL_API inline void imag(value_type __im)
  {
    __repr_.y = __im;
  }

  // Those additional volatile overloads are meant to help with reductions in thrust
  [[nodiscard]] _CCCL_API value_type real() const volatile
  {
    return __repr_.x;
  }
  [[nodiscard]] _CCCL_API value_type imag() const volatile
  {
    return __repr_.y;
  }

  _CCCL_API inline complex& operator+=(const value_type& __re)
  {
    __repr_.x = ::__hadd(__repr_.x, __re);
    return *this;
  }
  _CCCL_API inline complex& operator-=(const value_type& __re)
  {
    __repr_.x = ::__hsub(__repr_.x, __re);
    return *this;
  }
  _CCCL_API inline complex& operator*=(const value_type& __re)
  {
    __repr_.x = ::__hmul(__repr_.x, __re);
    __repr_.y = ::__hmul(__repr_.y, __re);
    return *this;
  }
  _CCCL_API inline complex& operator/=(const value_type& __re)
  {
    __repr_.x = ::__hdiv(__repr_.x, __re);
    __repr_.y = ::__hdiv(__repr_.y, __re);
    return *this;
  }

  // We can utilize vectorized operations for those operators
  _CCCL_API inline friend complex& operator+=(complex& __lhs, const complex& __rhs) noexcept
  {
#  if _CCCL_TILE_COMPILATION()
    __lhs.__repr_.x = ::__hadd(__lhs.__repr_.x, __rhs.__repr_.x);
    __lhs.__repr_.y = ::__hadd(__lhs.__repr_.y, __rhs.__repr_.y);
#  else // ^^^ _CCCL_TILE_COMPILATION() ^^^ / vvv !_CCCL_TILE_COMPILATION()
    __lhs.__repr_ = ::__hadd2(__lhs.__repr_, __rhs.__repr_);
#  endif // !_CCCL_TILE_COMPILATION()
    return __lhs;
  }

  _CCCL_API inline friend complex& operator-=(complex& __lhs, const complex& __rhs) noexcept
  {
#  if _CCCL_TILE_COMPILATION()
    __lhs.__repr_.x = ::__hsub(__lhs.__repr_.x, __rhs.__repr_.x);
    __lhs.__repr_.y = ::__hsub(__lhs.__repr_.y, __rhs.__repr_.y);
#  else // ^^^ _CCCL_TILE_COMPILATION() ^^^ / vvv !_CCCL_TILE_COMPILATION()
    __lhs.__repr_ = ::__hsub2(__lhs.__repr_, __rhs.__repr_);
#  endif // !_CCCL_TILE_COMPILATION()
    return __lhs;
  }

  [[nodiscard]] _CCCL_API friend bool operator==(const complex& __lhs, const complex& __rhs) noexcept
  {
#  if _CCCL_TILE_COMPILATION()
    return ::__heq(__lhs.__repr_.x, __rhs.__repr_.x) && ::__heq(__lhs.__repr_.y, __rhs.__repr_.y);
#  else // ^^^ _CCCL_TILE_COMPILATION() ^^^ / vvv !_CCCL_TILE_COMPILATION()
    return ::__hbeq2(__lhs.__repr_, __rhs.__repr_);
#  endif // !_CCCL_TILE_COMPILATION()
  }
};

template <> // complex<float>
template <> // complex<__half>
_CCCL_API inline complex<float>::complex(const complex<__half>& __c)
    : __re_(::__half2float(__c.real()))
    , __im_(::__half2float(__c.imag()))
{}

template <> // complex<double>
template <> // complex<__half>
_CCCL_API inline complex<double>::complex(const complex<__half>& __c)
    : __re_(::__half2float(__c.real()))
    , __im_(::__half2float(__c.imag()))
{}

template <> // complex<float>
template <> // complex<__half>
_CCCL_API inline complex<float>& complex<float>::operator=(const complex<__half>& __c)
{
  __re_ = ::__half2float(__c.real());
  __im_ = ::__half2float(__c.imag());
  return *this;
}

template <> // complex<double>
template <> // complex<__half>
_CCCL_API inline complex<double>& complex<double>::operator=(const complex<__half>& __c)
{
  __re_ = ::__half2float(__c.real());
  __im_ = ::__half2float(__c.imag());
  return *this;
}

template <>
struct __get_complex_impl<__half>
{
  template <size_t _Index>
  [[nodiscard]] static _CCCL_API constexpr __half& get(complex<__half>& __z) noexcept
  {
    return (_Index == 0) ? __z.__repr_.x : __z.__repr_.y;
  }

  template <size_t _Index>
  [[nodiscard]] static _CCCL_API constexpr __half&& get(complex<__half>&& __z) noexcept
  {
    return ::cuda::std::move((_Index == 0) ? __z.__repr_.x : __z.__repr_.y);
  }

  template <size_t _Index>
  [[nodiscard]] static _CCCL_API constexpr const __half& get(const complex<__half>& __z) noexcept
  {
    return (_Index == 0) ? __z.__repr_.x : __z.__repr_.y;
  }

  template <size_t _Index>
  [[nodiscard]] static _CCCL_API constexpr const __half&& get(const complex<__half>&& __z) noexcept
  {
    return ::cuda::std::move((_Index == 0) ? __z.__repr_.x : __z.__repr_.y);
  }
};

#  if _CCCL_HOSTED()
template <class _CharT, class _Traits>
_CCCL_HOST_API ::std::basic_istream<_CharT, _Traits>&
operator>>(::std::basic_istream<_CharT, _Traits>& __is, complex<__half>& __x)
{
  ::std::complex<float> __temp;
  __is >> __temp;
  __x = __temp;
  return __is;
}

template <class _CharT, class _Traits>
_CCCL_HOST_API ::std::basic_ostream<_CharT, _Traits>&
operator<<(::std::basic_ostream<_CharT, _Traits>& __os, const complex<__half>& __x)
{
  return __os << complex<float>{__x};
}
#  endif // _CCCL_HOSTED()

_CCCL_END_NAMESPACE_CUDA_STD

#  include <cuda/std/__cccl/epilogue.h>

#endif // _LIBCUDACXX_HAS_NVFP16()

#endif // _CUDA_STD___CUDA_COMPLEX_NVFP16_H
