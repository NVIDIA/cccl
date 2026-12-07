//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___RANGES_REFS_H
#define _CUDA___RANGES_REFS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__ranges/transform_view.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/common_type.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/remove_pointer.h>
#include <cuda/std/__type_traits/remove_reference.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_VIEWS
_CCCL_BEGIN_NAMESPACE_CPO(__refs)

//! The type that pointers to each of @c _Ts all convert to, without the pointer: @c Base for a mix of @c Base and
//! @c Derived, @c const @c T for a mix of @c T and @c const @c T.
template <class... _Ts>
using __common_t = ::cuda::std::remove_pointer_t<::cuda::std::common_type_t<::cuda::std::remove_reference_t<_Ts>*...>>;

template <class... _Ts>
_CCCL_CONCEPT __can_refs = _CCCL_REQUIRES_EXPR((variadic _Ts), )(
  requires((::cuda::std::is_lvalue_reference_v<_Ts> && ...)), typename(__common_t<_Ts...>));

//! A view of @c _Np pointers to @c _Tp, held inline.
template <class _Tp, ::cuda::std::size_t _Np>
class __pointers : public ::cuda::std::ranges::view_interface<__pointers<_Tp, _Np>>
{
  _Tp* __ptrs_[_Np];

public:
  template <class... _Us>
  _CCCL_API constexpr explicit __pointers(_Us&... __objs) noexcept
      : __ptrs_{::cuda::std::addressof(__objs)...}
  {}

  [[nodiscard]] _CCCL_API constexpr _Tp* const* begin() const noexcept
  {
    return __ptrs_;
  }

  [[nodiscard]] _CCCL_API constexpr _Tp* const* end() const noexcept
  {
    return __ptrs_ + _Np;
  }
};

//! Yields the @c _Tp& that a @c _Tp* points to.
template <class _Tp>
struct __deref
{
  [[nodiscard]] _CCCL_API constexpr _Tp& operator()(_Tp* __ptr) const noexcept
  {
    return *__ptr;
  }
};

template <class _Tp, ::cuda::std::size_t _Np>
using __refs_view_t = ::cuda::std::ranges::transform_view<__pointers<_Tp, _Np>, __deref<_Tp>>;

struct __fn
{
  _CCCL_TEMPLATE(class... _Ts)
  _CCCL_REQUIRES(__can_refs<_Ts...>)
  [[nodiscard]] _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_Ts&&... __objs) noexcept
    -> __refs_view_t<__common_t<_Ts...>, sizeof...(_Ts)>
  {
    using _Tp = __common_t<_Ts...>;
    return __refs_view_t<_Tp, sizeof...(_Ts)>{__pointers<_Tp, sizeof...(_Ts)>{__objs...}, __deref<_Tp>{}};
  }
};

_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief A view of references to each argument, in order, as their common type.
//!
//! @c for(auto& x : cuda::views::refs(a, b, c)) visits @c a, @c b and @c c without copying them. The common type
//! comes from the arguments' pointer types, so a mix of @c Base and @c Derived views as @c Base, and a mix of @c T
//! and @c const @c T views as @c const @c T. Only lvalues are accepted, and the view holds a pointer to each, so they
//! must outlive it.
_CCCL_GLOBAL_CONSTANT auto refs = __refs::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_VIEWS

_CCCL_BEGIN_NAMESPACE_CUDA
//! @brief Shorthand for @c cuda::ranges::views, as @c std::views is for @c std::ranges::views.
namespace views = ranges::views; // NOLINT: misc-unused-alias-decls
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___RANGES_REFS_H
