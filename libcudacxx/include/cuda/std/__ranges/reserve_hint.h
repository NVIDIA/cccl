//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_RESERVE_HINT_H
#define _CUDA_STD___RANGES_RESERVE_HINT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/class_or_enum.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/auto_cast.h>
#include <cuda/std/__utility/forward.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CPO(__reserve_hint)

#if _CCCL_COMPILER(GCC, <, 12) || _CCCL_COMPILER(MSVC)
// A deleted declaration suppresses ADL on these compilers.
_CCCL_HOST_DEVICE void reserve_hint();
#else // ^^^ _CCCL_COMPILER(GCC, <, 12) || _CCCL_COMPILER(MSVC) ^^^ / vvv deleted declaration vvv
_CCCL_HOST_DEVICE void reserve_hint() = delete;
#endif // _CCCL_COMPILER(GCC, <, 12) || _CCCL_COMPILER(MSVC)

template <class _Tp>
_CCCL_CONCEPT __has_size =
  _CCCL_REQUIRES_EXPR((_Tp), _Tp&& __t)(((void) ::cuda::std::ranges::size(::cuda::std::forward<_Tp>(__t))));

template <class _Tp>
_CCCL_CONCEPT __member_hint = _CCCL_REQUIRES_EXPR((_Tp), _Tp&& __t)(
  requires(!__has_size<_Tp>),
  requires(__workaround_52970<_Tp>),
  _Satisfies(__integer_like) _LIBCUDACXX_AUTO_CAST(__t.reserve_hint()));

template <class _Tp>
_CCCL_CONCEPT __unqualified_hint = _CCCL_REQUIRES_EXPR((_Tp), _Tp&& __t)(
  requires(!__has_size<_Tp>),
  requires(!__member_hint<_Tp>),
  requires(__class_or_enum<remove_cvref_t<_Tp>>),
  _Satisfies(__integer_like) _LIBCUDACXX_AUTO_CAST(reserve_hint(__t))); // NOLINT(cccl-avoid-adl)

struct __fn
{
  _CCCL_TEMPLATE(class _Tp)
  _CCCL_REQUIRES(__has_size<_Tp>)
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Tp&& __t) noexcept(noexcept(::cuda::std::ranges::size(::cuda::std::forward<_Tp>(__t))))
  {
    return ::cuda::std::ranges::size(::cuda::std::forward<_Tp>(__t));
  }

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Tp)
  _CCCL_REQUIRES(__member_hint<_Tp>)
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Tp&& __t) noexcept(noexcept(_LIBCUDACXX_AUTO_CAST(__t.reserve_hint())))
  {
    return _LIBCUDACXX_AUTO_CAST(__t.reserve_hint());
  }

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Tp)
  _CCCL_REQUIRES(__unqualified_hint<_Tp>)
  [[nodiscard]] _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_Tp&& __t) noexcept(
    noexcept(_LIBCUDACXX_AUTO_CAST(reserve_hint(__t)))) // NOLINT(cccl-avoid-adl)
  {
    return _LIBCUDACXX_AUTO_CAST(reserve_hint(__t)); // NOLINT(cccl-avoid-adl)
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Return the exact size when available, otherwise an estimate for reserving storage.
_CCCL_GLOBAL_CONSTANT auto reserve_hint = __reserve_hint::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_RESERVE_HINT_H
