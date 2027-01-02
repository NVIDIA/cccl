// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023-25 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FUNCTIONAL_BIND_BACK_H
#define _CUDA_STD___FUNCTIONAL_BIND_BACK_H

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
#include <cuda/std/__functional/nttp_callable.h>
#include <cuda/std/__functional/perfect_forward.h>
#include <cuda/std/__tuple_dir/get.h>
#include <cuda/std/__tuple_dir/tie.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__tuple_dir/tuple_size.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/fold.h>
#include <cuda/std/__type_traits/is_constructible.h>
#include <cuda/std/__type_traits/is_move_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__utility/delegate_constructors.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/integer_sequence.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <size_t _NBound, class = make_index_sequence<_NBound>>
struct __bind_back_op;

template <size_t _NBound, size_t... _Ip>
struct __bind_back_op<_NBound, index_sequence<_Ip...>>
{
  // clang-format off
  template <class _Fn, class _BoundArgs, class... _Args>
  _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Fn&& __f, _BoundArgs&& __bound_args, _Args&&... __args)
  noexcept(noexcept(::cuda::std::invoke(::cuda::std::forward<_Fn>(__f), ::cuda::std::forward<_Args>(__args)..., ::cuda::std::get<_Ip>(::cuda::std::forward<_BoundArgs>(__bound_args))...)))
  -> decltype(      ::cuda::std::invoke(::cuda::std::forward<_Fn>(__f), ::cuda::std::forward<_Args>(__args)..., ::cuda::std::get<_Ip>(::cuda::std::forward<_BoundArgs>(__bound_args))...))
  { return          ::cuda::std::invoke(::cuda::std::forward<_Fn>(__f), ::cuda::std::forward<_Args>(__args)..., ::cuda::std::get<_Ip>(::cuda::std::forward<_BoundArgs>(__bound_args))...); }
  // clang-format on
};

template <class _Fn, class _BoundArgs>
struct __bind_back_t : __perfect_forward<__bind_back_op<tuple_size_v<_BoundArgs>>, _Fn, _BoundArgs>
{
  _CCCL_DELEGATE_CONSTRUCTORS(
    __bind_back_t, __perfect_forward, __bind_back_op<tuple_size_v<_BoundArgs>>, _Fn, _BoundArgs);
};

//! @brief Bind arguments after the call arguments of a callable.
template <class _Fn,
          class... _Args,
          class = enable_if_t<__fold_and_v<is_constructible_v<decay_t<_Fn>, _Fn>,
                                           is_move_constructible_v<decay_t<_Fn>>,
                                           is_constructible_v<decay_t<_Args>, _Args>...,
                                           is_move_constructible_v<decay_t<_Args>>...>>>
[[nodiscard]] _CCCL_API constexpr auto bind_back(_Fn&& __f, _Args&&... __args) noexcept(
  is_nothrow_constructible_v<decay_t<_Fn>, _Fn> && (is_nothrow_constructible_v<decay_t<_Args>, _Args> && ...))
{
  using _Binder _CCCL_NODEBUG = __bind_back_t<decay_t<_Fn>, tuple<decay_t<_Args>...>>;
  if constexpr (sizeof...(_Args) == 1)
  {
    // tuple<T> can construct T from the whole forwarding tuple if T has a converting constructor.
    return _Binder(::cuda::std::forward<_Fn>(__f), ::cuda::std::forward<_Args>(__args)...);
  }
  else
  {
    return _Binder(::cuda::std::forward<_Fn>(__f),
                   ::cuda::std::forward_as_tuple(::cuda::std::forward<_Args>(__args)...));
  }
}

//! @brief Bind arguments after the call arguments of a compile-time callable.
template <auto _Fn, class... _Args>
[[nodiscard]] _CCCL_API constexpr auto bind_back(_Args&&... __args) noexcept(
  noexcept(::cuda::std::bind_back(__nttp_callable<_Fn>{}, ::cuda::std::forward<_Args>(__args)...)))
  -> decltype(::cuda::std::bind_back(__nttp_callable<_Fn>{}, ::cuda::std::forward<_Args>(__args)...))
{
  return ::cuda::std::bind_back(__nttp_callable<_Fn>{}, ::cuda::std::forward<_Args>(__args)...);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FUNCTIONAL_BIND_BACK_H
