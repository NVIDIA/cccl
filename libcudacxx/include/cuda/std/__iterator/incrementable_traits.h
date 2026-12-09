// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ITERATOR_INCREMENTABLE_TRAITS_H
#define _CUDA_STD___ITERATOR_INCREMENTABLE_TRAITS_H

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/arithmetic.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_const.h> // IWYU pragma: keep
#include <cuda/std/__type_traits/is_function.h>
#include <cuda/std/__type_traits/is_object.h>
#include <cuda/std/__type_traits/is_pointer.h> // IWYU pragma: keep
#include <cuda/std/__type_traits/is_primary_template.h>
#include <cuda/std/__type_traits/make_signed.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/void_t.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/cstddef>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Ty>
_CCCL_CONCEPT __has_member_difference_type = _CCCL_REQUIRES_EXPR((_Ty))(typename(typename _Ty::difference_type));

// Pointers to void or functions have no valid subtraction, but nvcc 13.6 accepts that arithmetic
// inside SFINAE. Functions and references to functions decay to a function pointer, so they must be
// excluded too. This also covers the C++17 `void*` case. Spelled out with partial specializations
// because NVRTC in C++17 breaks range concepts if this uses `remove_pointer_t<remove_reference_t<_Tp>>`.
template <class _Tp>
inline constexpr bool __is_valid_minus_operand = !is_function_v<_Tp>;
template <class _Tp>
inline constexpr bool __is_valid_minus_operand<_Tp&> = __is_valid_minus_operand<_Tp>;
template <class _Tp>
inline constexpr bool __is_valid_minus_operand<_Tp&&> = __is_valid_minus_operand<_Tp>;
template <class _Tp>
inline constexpr bool __is_valid_minus_operand<_Tp*> = is_object_v<_Tp>;
template <class _Tp>
inline constexpr bool __is_valid_minus_operand<_Tp* const> = is_object_v<_Tp>;
template <class _Tp>
inline constexpr bool __is_valid_minus_operand<_Tp* volatile> = is_object_v<_Tp>;
template <class _Tp>
inline constexpr bool __is_valid_minus_operand<_Tp* const volatile> = is_object_v<_Tp>;

template <class _Tp, class = void, class = void>
inline constexpr bool __has_integral_minus_impl = false;

template <class _Tp>
inline constexpr bool
  __has_integral_minus_impl<_Tp,
                            enable_if_t<__is_valid_minus_operand<_Tp>>,
                            void_t<decltype(::cuda::std::declval<const _Tp&>() - ::cuda::std::declval<const _Tp&>())>> =
    integral<decltype(::cuda::std::declval<const _Tp&>() - ::cuda::std::declval<const _Tp&>())>;

template <class _Tp>
_CCCL_CONCEPT __has_integral_minus = _CCCL_REQUIRES_EXPR((_Tp))(requires(__has_integral_minus_impl<_Tp>));

#if _CCCL_HAS_CONCEPTS()

// [incrementable.traits]
template <class>
struct incrementable_traits
{};

template <class _Tp>
  requires is_object_v<_Tp>
struct incrementable_traits<_Tp*>
{
  using difference_type = ptrdiff_t;
};

template <class _Ip>
struct incrementable_traits<const _Ip> : incrementable_traits<_Ip>
{};

template <__has_member_difference_type _Tp>
struct incrementable_traits<_Tp>
{
  using difference_type = typename _Tp::difference_type;
};

template <__has_integral_minus _Tp>
  requires(!__has_member_difference_type<_Tp>)
struct incrementable_traits<_Tp>
{
  using difference_type = make_signed_t<decltype(::cuda::std::declval<_Tp>() - ::cuda::std::declval<_Tp>())>;
};

// Let `RI` be `remove_cvref_t<I>`. The type `iter_difference_t<I>` denotes
// `incrementable_traits<RI>::difference_type` if `iterator_traits<RI>` names a specialization
// generated from the primary template, and `iterator_traits<RI>::difference_type` otherwise.
template <class _Ip>
using iter_difference_t =
  typename __select_traits<remove_cvref_t<_Ip>, incrementable_traits<remove_cvref_t<_Ip>>>::difference_type;

#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv

// [incrementable.traits]
template <class, class = void>
struct incrementable_traits
{};

template <class _Tp>
struct incrementable_traits<_Tp*, enable_if_t<is_object_v<_Tp>>>
{
  using difference_type = ptrdiff_t;
};

template <class _Ip>
struct incrementable_traits<const _Ip> : incrementable_traits<_Ip>
{};

template <class _Tp>
struct incrementable_traits<_Tp, enable_if_t<!is_pointer_v<_Tp> && !is_const_v<_Tp> && __has_member_difference_type<_Tp>>>
{
  using difference_type = typename _Tp::difference_type;
};

template <class _Tp>
struct incrementable_traits<
  _Tp,
  enable_if_t<!is_pointer_v<_Tp> && !is_const_v<_Tp> && !__has_member_difference_type<_Tp> && __has_integral_minus<_Tp>>>
{
  using difference_type = make_signed_t<decltype(::cuda::std::declval<_Tp>() - ::cuda::std::declval<_Tp>())>;
};

// Let `RI` be `remove_cvref_t<I>`. The type `iter_difference_t<I>` denotes
// `incrementable_traits<RI>::difference_type` if `iterator_traits<RI>` names a specialization
// generated from the primary template, and `iterator_traits<RI>::difference_type` otherwise.
template <class _Ip>
using iter_difference_t =
  typename __select_traits<remove_cvref_t<_Ip>, incrementable_traits<remove_cvref_t<_Ip>>>::difference_type;

#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ITERATOR_INCREMENTABLE_TRAITS_H
