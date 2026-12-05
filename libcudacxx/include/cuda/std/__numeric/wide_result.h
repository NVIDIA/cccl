//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___NUMERIC_WIDE_RESULT_H
#define _CUDA_STD___NUMERIC_WIDE_RESULT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__type_traits/is_unsigned_integer.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Tp>
class _CCCL_TYPE_VISIBILITY_DEFAULT wide_result
{
  static_assert(__cccl_is_unsigned_integer_v<_Tp>, "wide_result requires an unsigned integer type");

  _Tp __high_;
  _Tp __low_;

public:
  _CCCL_API constexpr wide_result(const _Tp __high, const _Tp __low) noexcept
      : __high_{__high}
      , __low_{__low}
  {}

  [[nodiscard]] _CCCL_API constexpr _Tp high() const noexcept
  {
    return __high_;
  }

  [[nodiscard]] _CCCL_API constexpr _Tp low() const noexcept
  {
    return __low_;
  }

  [[nodiscard]] _CCCL_API friend constexpr bool operator==(const wide_result& __x, const wide_result& __y) noexcept
  {
    return __x.__high_ == __y.__high_ && __x.__low_ == __y.__low_;
  }

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
  [[nodiscard]] _CCCL_API friend constexpr auto operator<=>(const wide_result& __x, const wide_result& __y) noexcept
  {
    return __x.__high_ != __y.__high_ ? __x.__high_ <=> __y.__high_ : __x.__low_ <=> __y.__low_;
  }
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()

#if _CCCL_STD_VER < 2020
  [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const wide_result& __x, const wide_result& __y) noexcept
  {
    return !(__x == __y);
  }
#endif // _CCCL_STD_VER < 2020

  [[nodiscard]] _CCCL_API friend constexpr bool operator<(const wide_result& __x, const wide_result& __y) noexcept
  {
    return __x.__high_ < __y.__high_ || (__x.__high_ == __y.__high_ && __x.__low_ < __y.__low_);
  }

  [[nodiscard]] _CCCL_API friend constexpr bool operator>(const wide_result& __x, const wide_result& __y) noexcept
  {
    return __y < __x;
  }

  [[nodiscard]] _CCCL_API friend constexpr bool operator<=(const wide_result& __x, const wide_result& __y) noexcept
  {
    return !(__y < __x);
  }

  [[nodiscard]] _CCCL_API friend constexpr bool operator>=(const wide_result& __x, const wide_result& __y) noexcept
  {
    return !(__x < __y);
  }
};

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___NUMERIC_WIDE_RESULT_H
