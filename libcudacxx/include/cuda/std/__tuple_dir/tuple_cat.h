//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___TUPLE_TUPLE_CAT_H
#define _CUDA_STD___TUPLE_TUPLE_CAT_H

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
#include <cuda/std/__fwd/tuple.h>
#include <cuda/std/__tuple_dir/get.h>
#include <cuda/std/__tuple_dir/make_tuple_types.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__tuple_dir/tuple_indices.h>
#include <cuda/std/__tuple_dir/tuple_leaf.h>
#include <cuda/std/__tuple_dir/tuple_like.h>
#include <cuda/std/__tuple_dir/tuple_size.h>
#include <cuda/std/__tuple_dir/tuple_types.h>
#include <cuda/std/__type_traits/copy_cvref.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/type_list.h>
#include <cuda/std/__utility/integer_sequence.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class... _TupleTypes>
struct __concat_tuple_types;

template <class... _Types>
struct __concat_tuple_types<__tuple_types<_Types...>>
{
  using type _CCCL_NODEBUG = tuple<_Types...>;
};

template <>
struct __concat_tuple_types<>
{
  using type _CCCL_NODEBUG = tuple<>;
};

template <class... _TupleTypes>
using __concat_tuple_types_t _CCCL_NODEBUG = typename __concat_tuple_types<_TupleTypes...>::type;

template <class... _Types0, class... _Types1>
struct __concat_tuple_types<__tuple_types<_Types0...>, __tuple_types<_Types1...>>
{
  using type _CCCL_NODEBUG = tuple<_Types0..., _Types1...>;
};

template <class... _Types0, class... _Types1, class... _Types2, class... _Tail>
struct __concat_tuple_types<__tuple_types<_Types0...>, __tuple_types<_Types1...>, __tuple_types<_Types2...>, _Tail...>
{
  using type _CCCL_NODEBUG = __concat_tuple_types_t<__tuple_types<_Types0..., _Types1..., _Types2...>, _Tail...>;
};

template <class... _Tuples>
using __tuple_cat_return_t _CCCL_NODEBUG = __concat_tuple_types_t<__make_tuple_types_t<_Tuples>...>;

// Expand one or two inputs directly, without building an index mapping.
// For cuda::std::tuple the element types are already known, so we can also
// access the leaves without instantiating get and tuple_element for each index.
template <class...>
struct __tuple_cat_small;

template <class... _Types, size_t... _Indices>
struct __tuple_cat_small<__tuple_types<_Types...>, __tuple_indices<_Indices...>>
{
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tuple>
  [[nodiscard]] _CCCL_API static constexpr tuple<_Types...> __call(_Tuple&& __tuple)
  {
    if constexpr (__is_cuda_std_tuple<remove_cvref_t<_Tuple>>)
    {
      return tuple<_Types...>(static_cast<__copy_cvref_t<_Tuple&&, _Types>>(
        __tuple.__base().::cuda::std::__tuple_leaf<_Indices, _Types>::__get())...);
    }
    else
    {
      return tuple<_Types...>(::cuda::std::get<_Indices>(static_cast<_Tuple&&>(__tuple))...);
    }
  }
};

template <class... _Types1, class... _Types2, size_t... _Indices1, size_t... _Indices2>
struct __tuple_cat_small<__tuple_types<_Types1...>,
                         __tuple_types<_Types2...>,
                         __tuple_indices<_Indices1...>,
                         __tuple_indices<_Indices2...>>
{
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tuple1, class _Tuple2>
  [[nodiscard]] _CCCL_API static constexpr tuple<_Types1..., _Types2...> __call(_Tuple1&& __tuple1, _Tuple2&& __tuple2)
  {
    if constexpr (__is_cuda_std_tuple<remove_cvref_t<_Tuple1>> && __is_cuda_std_tuple<remove_cvref_t<_Tuple2>>)
    {
      return tuple<_Types1..., _Types2...>(
        static_cast<__copy_cvref_t<_Tuple1&&, _Types1>>(
          __tuple1.__base().::cuda::std::__tuple_leaf<_Indices1, _Types1>::__get())...,
        static_cast<__copy_cvref_t<_Tuple2&&, _Types2>>(
          __tuple2.__base().::cuda::std::__tuple_leaf<_Indices2, _Types2>::__get())...);
    }
    else
    {
      return tuple<_Types1..., _Types2...>(::cuda::std::get<_Indices1>(static_cast<_Tuple1&&>(__tuple1))...,
                                           ::cuda::std::get<_Indices2>(static_cast<_Tuple2&&>(__tuple2))...);
    }
  }
};

// Index the references to distinguish inputs even when their types are identical.
template <size_t _Index, class _Tuple>
struct __tuple_cat_input
{
  _Tuple&& __tuple_;
};

// Map each result position to its input and its index within that input. For example,
// sizes {2, 0, 3} give inputs {0, 0, 2, 2, 2} and elements {0, 1, 0, 1, 2}.
template <size_t... _Sizes>
struct __tuple_cat_indices
{
  static constexpr size_t __size = (_Sizes + ...);
  size_t __input_[__size]{};
  size_t __element_[__size]{};

  _CCCL_API _CCCL_CONSTEVAL __tuple_cat_indices() noexcept
  {
    constexpr size_t __sizes[] = {_Sizes...};
    size_t __pos               = 0;
    for (size_t __i = 0; __i < sizeof...(_Sizes); ++__i)
    {
      for (size_t __j = 0; __j < __sizes[__i]; ++__j, ++__pos)
      {
        __input_[__pos]   = __i;
        __element_[__pos] = __j;
      }
    }
  }
};

template <class _Result, class _InputIndices, class _Indices, class... _Tuples>
struct __tuple_cat_impl;

template <class... _Elements, size_t... _Inputs, size_t... _Indices, class... _Tuples>
struct __tuple_cat_impl<tuple<_Elements...>, __tuple_indices<_Inputs...>, __tuple_indices<_Indices...>, _Tuples...>
    : __tuple_cat_input<_Inputs, _Tuples>...
{
  template <size_t _Idx>
  using __source_t _CCCL_NODEBUG = __type_index_c<_Idx, _Tuples...>;

  template <size_t _Idx>
  using __input_t _CCCL_NODEBUG = __tuple_cat_input<_Idx, __source_t<_Idx>>;

  // Construct the result in one expansion. In particular, keep any temporaries
  // returned by ranges::subrange::get alive through the tuple constructor.
  _CCCL_EXEC_CHECK_DISABLE
  [[nodiscard]] _CCCL_API constexpr tuple<_Elements...> __cat() const
  {
    // Keep the map local so NVRTC does not emit a device variable for each instantiation.
    constexpr __tuple_cat_indices<tuple_size_v<remove_cvref_t<_Tuples>>...> __map{};
    if constexpr ((__is_cuda_std_tuple<remove_cvref_t<_Tuples>> && ...))
    {
      return tuple<_Elements...>(static_cast<__copy_cvref_t<__source_t<__map.__input_[_Indices]>&&, _Elements>>(
        __input_t<__map.__input_[_Indices]>::__tuple_.__base()
          .::cuda::std::__tuple_leaf<__map.__element_[_Indices], _Elements>::__get())...);
    }
    else
    {
      return tuple<_Elements...>(::cuda::std::get<__map.__element_[_Indices]>(
        static_cast<__source_t<__map.__input_[_Indices]>&&>(__input_t<__map.__input_[_Indices]>::__tuple_))...);
    }
  }
};

template <class... _Tuples>
_CCCL_CONCEPT __all_tuple_like = (__tuple_like<_Tuples> && ... && true);

_CCCL_TEMPLATE(class... _Tuples)
_CCCL_REQUIRES(__all_tuple_like<_Tuples...>)
[[nodiscard]] _CCCL_TRIVIAL_API constexpr __tuple_cat_return_t<_Tuples...> tuple_cat(_Tuples&&... __tuples)
{
  using _Result = __tuple_cat_return_t<_Tuples...>;
  if constexpr (tuple_size_v<_Result> == 0)
  {
    return tuple<>{};
  }
  else if constexpr (sizeof...(_Tuples) <= 2)
  {
    using _Impl = __tuple_cat_small<__make_tuple_types_t<_Tuples>...,
                                    __make_tuple_indices_t<tuple_size_v<remove_cvref_t<_Tuples>>>...>;
    return _Impl::__call(static_cast<_Tuples&&>(__tuples)...);
  }
  else
  {
    using _Inputs  = __make_tuple_indices_t<sizeof...(_Tuples)>;
    using _Indices = __make_tuple_indices_t<tuple_size_v<_Result>>;
    using _Impl    = __tuple_cat_impl<_Result, _Inputs, _Indices, _Tuples...>;
    return _Impl{{static_cast<_Tuples&&>(__tuples)}...}.__cat();
  }
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___TUPLE_TUPLE_CAT_H
