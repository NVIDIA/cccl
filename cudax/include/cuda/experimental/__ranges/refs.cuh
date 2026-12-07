//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDAX_RANGES_REFS_CUH
#define __CUDAX_RANGES_REFS_CUH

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
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/remove_pointer.h>
#include <cuda/std/__type_traits/remove_reference.h>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental
{
//! The type that pointers to each of @c _Ts all convert to, without the pointer. The common type is formed left to
//! right, so @c Base for @c Base, @c Derived1, @c Derived2 but none for @c Derived1, @c Derived2, @c Base.
template <class... _Ts>
using __refs_common_t _CCCL_NODEBUG =
  ::cuda::std::remove_pointer_t<::cuda::std::common_type_t<::cuda::std::remove_reference_t<_Ts>*...>>;

template <class... _Ts>
_CCCL_CONCEPT __can_refs = _CCCL_REQUIRES_EXPR((variadic _Ts), )(
  requires((::cuda::std::is_lvalue_reference_v<_Ts> && ...)), typename(__refs_common_t<_Ts...>));

//! A view of @c _Np pointers to @c _Tp, held inline.
template <class _Tp, ::cuda::std::size_t _Np>
class __refs_pointers : public ::cuda::std::ranges::view_interface<__refs_pointers<_Tp, _Np>>
{
  _Tp* __ptrs_[_Np];

public:
  // The constraint keeps this from hijacking the copy constructor when copying a non-const lvalue.
  _CCCL_TEMPLATE(class... _Us)
  _CCCL_REQUIRES((sizeof...(_Us) == _Np) _CCCL_AND((::cuda::std::is_convertible_v<_Us*, _Tp*> && ...)))
  _CCCL_API constexpr explicit __refs_pointers(_Us&... __objs) noexcept
      : ::cuda::std::ranges::view_interface<__refs_pointers<_Tp, _Np>>()
      , __ptrs_{::cuda::std::addressof(__objs)...}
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

//! Yields the object a pointer points to.
struct __refs_deref
{
  template <class _Tp>
  [[nodiscard]] _CCCL_API constexpr _Tp& operator()(_Tp* __ptr) const noexcept
  {
    return *__ptr;
  }
};

template <class _Tp, ::cuda::std::size_t _Np>
using __refs_view_t _CCCL_NODEBUG = ::cuda::std::ranges::transform_view<__refs_pointers<_Tp, _Np>, __refs_deref>;

//! @brief Function object type of @c cuda::experimental::refs.
struct refs_t
{
  _CCCL_TEMPLATE(class... _Ts)
  _CCCL_REQUIRES(__can_refs<_Ts...>)
  [[nodiscard]] _CCCL_API constexpr auto operator()(_Ts&&... __objs) const noexcept
    -> __refs_view_t<__refs_common_t<_Ts...>, sizeof...(_Ts)>
  {
    using _Tp _CCCL_NODEBUG = __refs_common_t<_Ts...>;
    return __refs_view_t<_Tp, sizeof...(_Ts)>{__refs_pointers<_Tp, sizeof...(_Ts)>{__objs...}, __refs_deref{}};
  }
};

//! @brief A view of references to each argument, in order.
//!
//! Conceptually @c cuda::std::array<T&, sizeof...(args)>{args...}, which C++ doesn't allow: like
//! @c cuda::std::tie(args...), but with one element type, so it is a sized, random-access range. @c T& is a reference
//! that every argument binds to without conversion, such as @c Base& for a base and classes derived from it, or
//! @c const @c int& for an @c int and a @c const @c int. The base must come before any two unrelated derived classes.
//! Only lvalues are accepted, and they must outlive the view.
_CCCL_GLOBAL_CONSTANT refs_t refs{};
} // namespace cuda::experimental

#include <cuda/std/__cccl/epilogue.h>

#endif // __CUDAX_RANGES_REFS_CUH
