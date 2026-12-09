//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___ITERATOR_CONTIGUOUS_ITERATOR_ADAPTOR_H
#define _CUDA___ITERATOR_CONTIGUOUS_ITERATOR_ADAPTOR_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__fwd/iterator.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/readable_traits.h>
#include <cuda/std/__memory/pointer_traits.h>
#include <cuda/std/__tuple_dir/get.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__tuple_dir/tuple_cat.h>
#include <cuda/std/__tuple_dir/tuple_element.h>
#include <cuda/std/__tuple_dir/tuple_size.h>
#include <cuda/std/__type_traits/is_assignable.h>
#include <cuda/std/__type_traits/is_constructible.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_pointer.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/__utility/integer_sequence.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

// An iterator is viewed as a tree. Iterator adaptors, like transform, zip or permutation iterators, are inner nodes and
// the iterators they adapt are their children. Contiguous storage, like a raw pointer, is a leaf holding a raw pointer.
// All other iterators, like counting, strided or reverse iterators, are opaque leaves, which are never looked into.
//
// __unwrap_iterator_adaptor(__iter) returns a tuple of the raw pointers of all contiguous leaves of the tree, in
// depth-first order. __rebind_iterator_adaptor(__iter, __ptrs) rebuilds the leaves in place over the storage at
// __ptrs, keeping the type of the iterator and all other state, like functors. Opaque leaves are left unchanged.
//
// Iterators take part as follows:
// * Contiguous storage is rebuilt from a raw pointer through a member function `__rebind(_Tp*)`, which can retain other
//   state like bounds, or by assigning or constructing it from the raw pointer.
// * Iterator adaptors with a single child expose it through `base()` and provide a member function
//   `__rebind(const tuple<_Tps*...>&)`, which rebinds the child in place.
// * Other iterator adaptors provide a member function `__unwrap()` returning the tuple of raw pointers, and the member
//   function `__rebind(const tuple<_Tps*...>&)`. This is necessary when `base()` is not the child to unwrap, like for
//   permutation iterators, or there are multiple children, like for zip iterators.
//
// TODO(bgruber): This should eventually become a customization point, which users can specialize for their iterators.

//! @brief True when `_Iter` is an iterator adaptor whose `base()` returns the iterator it adapts, so not e.g. the
//! counter of a counting iterator.
template <class _Iter>
_CCCL_CONCEPT __iter_has_member_base = _CCCL_REQUIRES_EXPR((_Iter), const _Iter& __iter)(
  requires(::cuda::std::__can_to_address<::cuda::std::remove_cvref_t<decltype(__iter.base())>>
           || ::cuda::std::input_or_output_iterator<::cuda::std::remove_cvref_t<decltype(__iter.base())>>));

//! @brief True when `_Iter` can rebuild itself in place from `_Arg`, a raw pointer or a tuple of raw pointers.
template <class _Iter, class _Arg>
_CCCL_CONCEPT __iter_has_member_rebind =
  _CCCL_REQUIRES_EXPR((_Iter, _Arg), _Iter& __iter, const _Arg& __arg)((__iter.__rebind(__arg)));

//! @brief True when `_Iter` is an iterator adaptor that unwraps itself into a tuple of raw pointers.
template <class _Iter>
_CCCL_CONCEPT __iter_has_member_unwrap = _CCCL_REQUIRES_EXPR((_Iter), const _Iter& __iter)((__iter.__unwrap()));

//! @brief True when `_Iter` is a raw pointer or opts into contiguous addressing through `pointer_traits::to_address`.
//! A contiguous iterator tag is not enough: `cuda::std::to_address` also accepts iterators such as `reverse_iterator`
//! through `operator->`.
template <class _Iter>
inline constexpr bool __iter_has_contiguous_storage =
  ::cuda::std::is_pointer_v<_Iter> || ::cuda::std::__has_cuda_std_to_address<_Iter>;

template <class _Iter>
[[nodiscard]] _CCCL_API constexpr bool __iter_is_rebindable_storage_impl() noexcept
{
  if constexpr (__iter_has_contiguous_storage<_Iter>)
  {
    using _Ptr = decltype(::cuda::std::to_address(::cuda::std::declval<const _Iter&>()));
    return __iter_has_member_rebind<_Iter, _Ptr> || ::cuda::std::is_assignable_v<_Iter&, _Ptr>
        || ::cuda::std::is_constructible_v<_Iter, _Ptr>;
  }
  else
  {
    return false;
  }
}

//! @brief True when `_Iter` is contiguous storage that can be rebuilt in place over the storage at a raw pointer.
template <class _Iter>
inline constexpr bool __iter_is_rebindable_storage = __iter_is_rebindable_storage_impl<_Iter>();

//! @brief Returns a tuple of the raw pointers of all contiguous storage in the iterator tree of `__iter`.
//! @param[in] __iter The iterator to unwrap.
//! @return A tuple of the raw pointers to the storage behind `__iter`, in depth-first order. Iterators that cannot be
//! unwrapped and rebound do not contribute a pointer.
template <class _Iter>
[[nodiscard]] _CCCL_API constexpr auto __unwrap_iterator_adaptor(const _Iter& __iter);

//! @brief The tuple of raw pointers that `__unwrap_iterator_adaptor` returns for `_Iter`.
template <class _Iter>
using __unwrapped_iterator_t _CCCL_NODEBUG =
  decltype(::cuda::__unwrap_iterator_adaptor(::cuda::std::declval<const ::cuda::std::remove_cvref_t<_Iter>&>()));

template <class _Iter>
[[nodiscard]] _CCCL_API constexpr bool __iter_is_rebindable_adaptor_impl() noexcept
{
  if constexpr (__iter_has_member_base<_Iter>)
  {
    using _Base = ::cuda::std::remove_cvref_t<decltype(::cuda::std::declval<const _Iter&>().base())>;
    return __iter_has_member_rebind<_Iter, __unwrapped_iterator_t<_Base>>;
  }
  else
  {
    return false;
  }
}

//! @brief True when `_Iter` is an iterator adaptor with a single child, which it exposes through `base()` and can
//! rebind in place.
template <class _Iter>
inline constexpr bool __iter_is_rebindable_adaptor = __iter_is_rebindable_adaptor_impl<_Iter>();

template <class _Iter>
[[nodiscard]] _CCCL_API constexpr auto __unwrap_iterator_adaptor(const _Iter& __iter)
{
  if constexpr (__iter_is_rebindable_storage<_Iter>)
  {
    return ::cuda::std::tuple{::cuda::std::to_address(__iter)};
  }
  else if constexpr (__iter_has_member_unwrap<_Iter>)
  {
    return __iter.__unwrap();
  }
  else if constexpr (__iter_is_rebindable_adaptor<_Iter>)
  {
    return ::cuda::__unwrap_iterator_adaptor(__iter.base());
  }
  else
  {
    return ::cuda::std::tuple<>{};
  }
}

template <class _Tuple>
struct __unwrapped_values;

template <class... _Ptrs>
struct __unwrapped_values<::cuda::std::tuple<_Ptrs...>>
{
  using type _CCCL_NODEBUG = ::cuda::std::tuple<::cuda::std::iter_value_t<_Ptrs>...>;
};

//! @brief A tuple of the value types of the storage behind `_Iter`, e.g. to hold a copy of it.
template <class _Iter>
using __unwrapped_iter_value_t _CCCL_NODEBUG = typename __unwrapped_values<__unwrapped_iterator_t<_Iter>>::type;

//! @brief True when `_Iter` can be rebuilt in place over the storage at the tuple of raw pointers `_Tuple`. It must
//! match the tuple of raw pointers `_Iter` unwraps into.
template <class _Iter, class _Tuple>
_CCCL_CONCEPT __iter_can_rebind = ::cuda::std::is_convertible_v<_Tuple, __unwrapped_iterator_t<_Iter>>;

//! @brief Rebuild `__iter` in place over the storage at `__ptrs`, keeping its type.
//! @param[in,out] __iter The iterator to rebuild.
//! @param[in] __ptrs The addresses of the storage that replace the storage `__iter` unwraps into.
_CCCL_TEMPLATE(class _Iter, class... _Tps)
_CCCL_REQUIRES(__iter_can_rebind<_Iter, ::cuda::std::tuple<_Tps*...>>)
_CCCL_API constexpr void __rebind_iterator_adaptor(_Iter& __iter, const ::cuda::std::tuple<_Tps*...>& __ptrs)
{
  if constexpr (__iter_is_rebindable_storage<_Iter>)
  {
    using _Ptr       = decltype(::cuda::std::to_address(__iter));
    const _Ptr __ptr = ::cuda::std::get<0>(__ptrs);
    if constexpr (__iter_has_member_rebind<_Iter, _Ptr>)
    {
      __iter.__rebind(__ptr);
    }
    else if constexpr (::cuda::std::is_assignable_v<_Iter&, _Ptr>)
    {
      __iter = __ptr;
    }
    else
    {
      __iter = _Iter{__ptr};
    }
  }
  else if constexpr (__iter_has_member_unwrap<_Iter> || __iter_is_rebindable_adaptor<_Iter>)
  {
    __iter.__rebind(__ptrs);
  }
  // Opaque iterators are kept as they are
}

//! @brief Rebuild `__iter`, which unwraps into a single raw pointer, in place over the storage at `__ptr`.
_CCCL_TEMPLATE(class _Iter, class _Tp)
_CCCL_REQUIRES(__iter_can_rebind<_Iter, ::cuda::std::tuple<_Tp*>>)
_CCCL_API constexpr void __rebind_iterator_adaptor(_Iter& __iter, _Tp* __ptr)
{
  ::cuda::__rebind_iterator_adaptor(__iter, ::cuda::std::tuple<_Tp*>{__ptr});
}

//! @brief True when `_Iter` is an iterator adaptor that unwraps into at least one raw pointer, which it can be rebuilt
//! over, e.g. over a copy of the storage behind it.
template <class _Iter>
_CCCL_CONCEPT __iter_can_unwrap =
  !__iter_has_contiguous_storage<::cuda::std::remove_cvref_t<_Iter>>
  && ::cuda::std::tuple_size_v<__unwrapped_iterator_t<_Iter>> != 0;

// Helpers for iterator adaptors with multiple children, held in a tuple

template <class... _Iters, ::cuda::std::size_t... _Is>
[[nodiscard]] _CCCL_API constexpr auto
__unwrap_iterators_impl(const ::cuda::std::tuple<_Iters...>& __iters, ::cuda::std::index_sequence<_Is...>)
{
  return ::cuda::std::tuple_cat(::cuda::__unwrap_iterator_adaptor(::cuda::std::get<_Is>(__iters))...);
}

//! @brief Unwraps all iterators in `__iters` and concatenates their raw pointers.
template <class... _Iters>
[[nodiscard]] _CCCL_API constexpr auto __unwrap_iterators(const ::cuda::std::tuple<_Iters...>& __iters)
{
  return ::cuda::__unwrap_iterators_impl(__iters, ::cuda::std::index_sequence_for<_Iters...>{});
}

//! @brief The tuple of raw pointers that `__unwrap_iterators` returns for a tuple of `_Iters`.
template <class... _Iters>
using __unwrapped_iterators_t _CCCL_NODEBUG =
  decltype(::cuda::__unwrap_iterators(::cuda::std::declval<const ::cuda::std::tuple<_Iters...>&>()));

//! @brief Index of the first raw pointer of the iterator at `__index` among all raw pointers of `_Iters`.
template <class... _Iters>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t __unwrapped_offset(::cuda::std::size_t __index) noexcept
{
  constexpr ::cuda::std::size_t __counts[] = {::cuda::std::tuple_size_v<__unwrapped_iterator_t<_Iters>>..., 0};
  ::cuda::std::size_t __offset             = 0;
  for (::cuda::std::size_t __i = 0; __i < __index; ++__i)
  {
    __offset += __counts[__i];
  }
  return __offset;
}

template <::cuda::std::size_t _Offset, class _Tuple, ::cuda::std::size_t... _Js>
[[nodiscard]] _CCCL_API constexpr auto __tuple_slice(const _Tuple& __tuple, ::cuda::std::index_sequence<_Js...>)
{
  return ::cuda::std::tuple<::cuda::std::tuple_element_t<_Offset + _Js, _Tuple>...>{
    ::cuda::std::get<_Offset + _Js>(__tuple)...};
}

template <class... _Iters, class _Tuple, ::cuda::std::size_t... _Is>
_CCCL_API constexpr void __rebind_iterators_impl(
  ::cuda::std::tuple<_Iters...>& __iters, const _Tuple& __ptrs, ::cuda::std::index_sequence<_Is...>)
{
  (::cuda::__rebind_iterator_adaptor(
     ::cuda::std::get<_Is>(__iters),
     ::cuda::__tuple_slice<::cuda::__unwrapped_offset<_Iters...>(_Is)>(
       __ptrs, ::cuda::std::make_index_sequence<::cuda::std::tuple_size_v<__unwrapped_iterator_t<_Iters>>>{})),
   ...);
}

//! @brief Rebuilds all iterators in `__iters` in place over the storage at `__ptrs`, which holds the raw pointers of
//! all iterators in the order returned by `__unwrap_iterators`.
_CCCL_TEMPLATE(class... _Iters, class... _Tps)
_CCCL_REQUIRES(::cuda::std::is_convertible_v<::cuda::std::tuple<_Tps*...>, __unwrapped_iterators_t<_Iters...>>)
_CCCL_API constexpr void
__rebind_iterators(::cuda::std::tuple<_Iters...>& __iters, const ::cuda::std::tuple<_Tps*...>& __ptrs)
{
  ::cuda::__rebind_iterators_impl(__iters, __ptrs, ::cuda::std::index_sequence_for<_Iters...>{});
}

template <class _Iter>
inline constexpr bool __is_contiguous_iterator_or_adaptor_impl = __iter_has_contiguous_storage<_Iter>;

template <class _Fn, class _Iter>
inline constexpr bool __is_contiguous_iterator_or_adaptor_impl<::cuda::transform_iterator<_Fn, _Iter>> =
  __is_contiguous_iterator_or_adaptor_impl<::cuda::std::remove_cvref_t<_Iter>>;

//! @brief True when `_Iter` is contiguous storage, or an adaptor whose stored iterator is.
//! @tparam _Iter The iterator type to query. cv-qualifiers and references are ignored.
template <class _Iter>
inline constexpr bool __is_contiguous_iterator_or_adaptor_v =
  __is_contiguous_iterator_or_adaptor_impl<::cuda::std::remove_cvref_t<_Iter>>;

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___ITERATOR_CONTIGUOUS_ITERATOR_ADAPTOR_H
