//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___TUPLE_APPLY_H
#define _CUDA_STD___TUPLE_APPLY_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__fwd/tuple.h>
#include <cuda/std/__tuple_dir/get.h>
#include <cuda/std/__tuple_dir/tuple_indices.h>
#include <cuda/std/__tuple_dir/tuple_leaf.h>
#include <cuda/std/__tuple_dir/tuple_like.h>
#include <cuda/std/__tuple_dir/tuple_size.h>
#include <cuda/std/__type_traits/copy_cvref.h>
#include <cuda/std/__type_traits/is_member_pointer.h>
#include <cuda/std/__type_traits/is_volatile.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/remove_reference.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/integer_sequence.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#define _LIBCUDACXX_NOEXCEPT_RETURN(...) \
  noexcept(noexcept(__VA_ARGS__))        \
  {                                      \
    return __VA_ARGS__;                  \
  }

template <class _RawTuple, bool _IsMemberPointer, class _Indices = __make_tuple_indices_t<tuple_size_v<_RawTuple>>>
struct __apply_impl;

template <class _RawTuple, bool _IsMemberPointer, size_t... _Id>
struct __apply_impl<_RawTuple, _IsMemberPointer, __tuple_indices<_Id...>>
{
  template <class _Fn, class _Tuple>
  static constexpr bool __can_apply =
    is_invocable_v<_Fn, decltype(::cuda::std::get<_Id>(::cuda::std::declval<_Tuple>()))...>;

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Fn, class _Tuple>
  _CCCL_API static constexpr decltype(auto) __call(_Fn&& __f, _Tuple&& __t) _LIBCUDACXX_NOEXCEPT_RETURN(
    ::cuda::std::__invoke(static_cast<_Fn&&>(__f), ::cuda::std::get<_Id>(static_cast<_Tuple&&>(__t))...))
};

// For tuple we already know the element types. Expand the leaves directly to avoid instantiating
// get and tuple_element for every index. Only member pointers need the full INVOKE machinery.
template <class... _Types, size_t... _Id>
struct __apply_impl<tuple<_Types...>, false, __tuple_indices<_Id...>>
{
  // get has no overload for a volatile tuple. An empty tuple needs no element access.
  template <class _Fn, class _Tuple>
  _CCCL_API static constexpr bool __can_apply_fn()
  {
    if constexpr (sizeof...(_Types) != 0 && is_volatile_v<remove_reference_t<_Tuple>>)
    {
      return false;
    }
    else
    {
      return is_invocable_v<_Fn, __copy_cvref_t<_Tuple&&, _Types>...>;
    }
  }

  template <class _Fn, class _Tuple>
  static constexpr bool __can_apply = __can_apply_fn<_Fn, _Tuple>();

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Fn, class _Tuple>
  _CCCL_API static constexpr decltype(auto) __call(_Fn&& __f, _Tuple&& __t)
    _LIBCUDACXX_NOEXCEPT_RETURN(static_cast<_Fn&&>(__f)(
      static_cast<__copy_cvref_t<_Tuple&&, _Types>>(__t.__base().::cuda::std::__tuple_leaf<_Id, _Types>::__get())...))
};

template <class _Fn, class _Tuple>
using __apply_dispatch_t _CCCL_NODEBUG = __apply_impl<remove_cvref_t<_Tuple>, is_member_pointer_v<remove_cvref_t<_Fn>>>;

// tuple_of_iterator_references provides tuple_size and get, but it is not __tuple_like.
template <class _Fn,
          class _Tuple,
          bool = __tuple_like<_Tuple> || __is_tuple_of_iterator_references_v<remove_cvref_t<_Tuple>>>
inline constexpr bool __can_apply = false;

// is_invocable_v handles member pointers, so tuple can use the element pack for every callable here.
template <class _Fn, class _Tuple>
inline constexpr bool __can_apply<_Fn, _Tuple, true> =
  __apply_impl<remove_cvref_t<_Tuple>, false>::template __can_apply<_Fn, _Tuple>;

_CCCL_EXEC_CHECK_DISABLE
template <class _Fn, class _Tuple>
_CCCL_API constexpr decltype(auto) apply(_Fn&& __f, _Tuple&& __t) _LIBCUDACXX_NOEXCEPT_RETURN(
  __apply_dispatch_t<_Fn, _Tuple>::__call(static_cast<_Fn&&>(__f), static_cast<_Tuple&&>(__t)))

  _CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Tuple, size_t... _Idx>
_CCCL_API constexpr _Tp __make_from_tuple_impl(_Tuple&& __t, __tuple_indices<_Idx...>) _LIBCUDACXX_NOEXCEPT_RETURN(
  // NOLINTBEGIN(bugprone-use-after-move)
  _Tp(::cuda::std::get<_Idx>(::cuda::std::forward<_Tuple>(__t))...)
  // NOLINTEND(bugprone-use-after-move)
  )

  _CCCL_EXEC_CHECK_DISABLE
template <class _Tp, class _Tuple>
_CCCL_API constexpr _Tp make_from_tuple(_Tuple&& __t)
  _LIBCUDACXX_NOEXCEPT_RETURN(::cuda::std::__make_from_tuple_impl<_Tp>(
    ::cuda::std::forward<_Tuple>(__t), __make_tuple_indices_t<tuple_size_v<remove_reference_t<_Tuple>>>{}))

#undef _LIBCUDACXX_NOEXCEPT_RETURN

    _CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___TUPLE_APPLY_H
