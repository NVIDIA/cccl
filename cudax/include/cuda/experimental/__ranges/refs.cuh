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
#include <cuda/std/__type_traits/add_const.h>
#include <cuda/std/__type_traits/add_volatile.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_const.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/is_volatile.h>
#include <cuda/std/__type_traits/remove_reference.h>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental
{
//! Picks, left to right, a candidate for the type that every type in @c _Ts converts to by pointer: the candidate
//! changes to the next type whenever that type doesn't convert to it.
template <class... _Ts>
struct __refs_pick;

template <class _Cand>
struct __refs_pick<_Cand>
{
  using type _CCCL_NODEBUG = _Cand;
};

template <class _Cand, class _Next, class... _Rest>
struct __refs_pick<_Cand, _Next, _Rest...>
    : __refs_pick<::cuda::std::conditional_t<::cuda::std::is_convertible_v<_Next*, _Cand*>, _Cand, _Next>, _Rest...>
{};

//! The @c const and @c volatile qualifiers of any of @c _Ts, which the element type must carry.
template <class... _Ts>
struct __refs_cv
{
  static constexpr bool __has_const    = (::cuda::std::is_const_v<_Ts> || ...);
  static constexpr bool __has_volatile = (::cuda::std::is_volatile_v<_Ts> || ...);

  template <class _Up>
  using __const_t _CCCL_NODEBUG = ::cuda::std::conditional_t<__has_const, ::cuda::std::add_const_t<_Up>, _Up>;

  template <class _Up>
  using __apply _CCCL_NODEBUG =
    ::cuda::std::conditional_t<__has_volatile, ::cuda::std::add_volatile_t<__const_t<_Up>>, __const_t<_Up>>;
};

//! The candidate element type for objects of types @c _Ts.
template <class... _Ts>
using __refs_candidate_t _CCCL_NODEBUG =
  typename __refs_pick<typename __refs_cv<_Ts...>::template __apply<_Ts>...>::type;

//! The type, among @c _Ts with every qualifier any of them has, that a pointer to each of @c _Ts converts to, such as
//! @c Base for @c Derived1, @c Derived2, @c Base in any order, or @c const @c Base for @c Base, @c const @c Derived. If
//! any such type exists, @c __refs_pick finds it, because pointer conversions compose; otherwise there is none.
template <class... _Ts>
using __refs_common_object_t _CCCL_NODEBUG =
  ::cuda::std::enable_if_t<(::cuda::std::is_convertible_v<_Ts*, __refs_candidate_t<_Ts...>*> && ...),
                           __refs_candidate_t<_Ts...>>;

//! The element type of @c refs for arguments of types @c _Ts.
template <class... _Ts>
using __refs_common_t _CCCL_NODEBUG = __refs_common_object_t<::cuda::std::remove_reference_t<_Ts>...>;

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
} // namespace cuda::experimental

namespace cuda::experimental::ranges::views
{
namespace __refs
{
struct __fn
{
  _CCCL_TEMPLATE(class... _Ts)
  _CCCL_REQUIRES(::cuda::experimental::__can_refs<_Ts...>)
  [[nodiscard]] _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_Ts&&... __objs) noexcept
    -> ::cuda::experimental::__refs_view_t<::cuda::experimental::__refs_common_t<_Ts...>, sizeof...(_Ts)>
  {
    using _Tp _CCCL_NODEBUG = ::cuda::experimental::__refs_common_t<_Ts...>;
    return ::cuda::experimental::__refs_view_t<_Tp, sizeof...(_Ts)>{
      ::cuda::experimental::__refs_pointers<_Tp, sizeof...(_Ts)>{__objs...}, ::cuda::experimental::__refs_deref{}};
  }
};
} // namespace __refs

inline namespace __cpo
{
//! @brief A view of references to each argument, in order.
//!
//! Conceptually @c cuda::std::array<T&, sizeof...(args)>{args...}, which C++ doesn't allow: like
//! @c cuda::std::tie(args...), but with one element type, so it is a sized, random-access range. @c T& is a reference
//! that every argument binds to without conversion, such as @c Base& for a base and classes derived from it, or
//! @c const @c int& for an @c int and a @c const @c int. @c T is the type of one of the arguments, in any position,
//! with the @c const and @c volatile of any other. To view derived classes as their base without passing a base, cast
//! one argument, as in @c refs(static_cast<Base&>(d1), d2). Only lvalues are accepted, and they must outlive the view.
_CCCL_GLOBAL_CONSTANT auto refs = __refs::__fn{};
} // namespace __cpo
} // namespace cuda::experimental::ranges::views

namespace cuda::experimental
{
namespace views = ranges::views; // NOLINT: misc-unused-alias-decls
} // namespace cuda::experimental

#include <cuda/std/__cccl/epilogue.h>

#endif // __CUDAX_RANGES_REFS_CUH
