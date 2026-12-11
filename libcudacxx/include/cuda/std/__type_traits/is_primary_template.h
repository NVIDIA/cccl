//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___TYPE_TRAITS_IS_PRIMARY_TEMPLATE_H
#define _CUDA_STD___TYPE_TRAITS_IS_PRIMARY_TEMPLATE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__fwd/iterator.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_base_of.h>
#include <cuda/std/__type_traits/is_pointer.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_valid_expansion.h>
#include <cuda/std/__type_traits/void_t.h> // IWYU pragma: keep

#if _CCCL_HOSTED()
#  if _CCCL_HOST_STD_LIB(LIBSTDCXX) && __has_include(<bits/stl_iterator_base_types.h>)
#    include <bits/stl_iterator_base_types.h> // for ::std::iterator_traits
#  elif _CCCL_HOST_STD_LIB(LIBCXX) && __has_include(<__iterator/iterator_traits.h>)
#    include <__iterator/iterator_traits.h> // for ::std::iterator_traits
#  elif _CCCL_HOST_STD_LIB(STL) && __has_include(<__msvc_iter_core.hpp>)
#    include <__msvc_iter_core.hpp> // for ::std::iterator_traits
#  else // ^^^ _CCCL_HOST_STD_LIB(STL) ^^^ / vvv other host standard library vvv
#    include <iterator> // for ::std::iterator_traits
#  endif // ^^^ other host standard library ^^^
#endif // _CCCL_HOSTED()

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if _CCCL_COMPILER(MSVC)

template <class _Iter, class = void>
struct __is_primary_cccl_template : false_type
{};

template <class _Iter>
struct __is_primary_cccl_template<_Iter, void_t<typename iterator_traits<_Iter>::__cccl_primary_template>>
    : public is_same<iterator_traits<_Iter>, typename iterator_traits<_Iter>::__cccl_primary_template>
{};

#else // ^^^ _CCCL_COMPILER(MSVC) ^^^ / vvv !_CCCL_COMPILER(MSVC) vvv

template <class _Traits>
using __test_for_primary_template _CCCL_NODEBUG =
  enable_if_t<is_same_v<_Traits, typename _Traits::__cccl_primary_template>>;
template <class _Iter>
using __is_primary_cccl_template _CCCL_NODEBUG = _IsValidExpansion<__test_for_primary_template, iterator_traits<_Iter>>;

#endif // !_CCCL_COMPILER(MSVC)

#if _CCCL_FREESTANDING()

// No ::std::traits with freestanding implementations
template <class _Iter>
struct __is_primary_std_template : true_type
{};

// nvcc 13.0 and older cannot deduce class template arguments if a constraint names a member of a conditional_t
// NOLINTBEGIN(cccl-modernize-type-traits)
template <class _Iter, class _OtherTraits>
using __select_traits _CCCL_NODEBUG =
  typename conditional<__is_primary_cccl_template<_Iter>::value, _OtherTraits, iterator_traits<_Iter>>::type;
// NOLINTEND(cccl-modernize-type-traits)

#else // ^^^ _CCCL_FREESTANDING() ^^^ / vvv _CCCL_HOSTED() vvv

// We also need to respect what the user is defining to std::iterator_traits
#  if _CCCL_HOST_STD_LIB(LIBSTDCXX)
// libstdc++ uses `is_base_of`
template <class _Iter, bool>
inline constexpr bool __is_primary_std_template_impl =
  is_base_of_v<::std::__iterator_traits<_Iter>, ::std::iterator_traits<_Iter>>;
template <class _Iter>
inline constexpr bool __is_primary_std_template_impl<_Iter, true> = true;

// This is needed because with a defaulted template argument subsumption fails for C++20 for concepts
// that involve incrementable_traits
template <class _Iter>
struct __is_primary_std_template : bool_constant<__is_primary_std_template_impl<_Iter, is_pointer_v<_Iter>>>
{};
#  elif _CCCL_HOST_STD_LIB(LIBCXX)

// libc++ uses the same mechanism than we do with __primary_template
template <class _Traits>
using __test_for_primary_std_template = enable_if_t<is_same_v<_Traits, typename _Traits::__primary_template>>;

// Pointers must not instantiate `::std::iterator_traits`, which is a hard error for `void*` before C++20
template <class _Iter, bool = is_pointer_v<_Iter>>
struct __is_primary_std_template_impl
    : _IsValidExpansion<__test_for_primary_std_template, ::std::iterator_traits<_Iter>>
{};
template <class _Iter>
struct __is_primary_std_template_impl<_Iter, true> : true_type
{};

// This must be a class template and not an alias template, because we need to specialize it for `common_iterator`
template <class _Iter>
struct __is_primary_std_template : __is_primary_std_template_impl<_Iter>
{};

#  elif _CCCL_HOST_STD_LIB(STL)
// On MSVC we must check for the base class because `_From_primary` is only defined in C++20
template <class _Iter, bool>
inline constexpr bool __is_primary_std_template_impl =
  is_base_of_v<::std::_Iterator_traits_base<_Iter>, ::std::iterator_traits<_Iter>>;
template <class _Iter>
inline constexpr bool __is_primary_std_template_impl<_Iter, true> = true;

// This is needed because with a defaulted template argument subsumption fails for C++20 for concepts
// that involve incrementable_traits
template <class _Iter>
struct __is_primary_std_template : bool_constant<__is_primary_std_template_impl<_Iter, is_pointer_v<_Iter>>>
{};
#  endif // ^^^ _CCCL_HOST_STD_LIB(STL) ^^^

// NOLINTBEGIN(cccl-modernize-type-traits)
template <class _Iter, class _OtherTraits>
using __select_traits _CCCL_NODEBUG = typename conditional<
  __is_primary_std_template<_Iter>::value,
  typename conditional<__is_primary_cccl_template<_Iter>::value, _OtherTraits, iterator_traits<_Iter>>::type,
  ::std::iterator_traits<_Iter>>::type;
// NOLINTEND(cccl-modernize-type-traits)

#endif // _CCCL_HOSTED()

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___TYPE_TRAITS_IS_PRIMARY_TEMPLATE_H
