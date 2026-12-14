//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___TUPLE_GET_H
#define _CUDA_STD___TUPLE_GET_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/get.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__tuple_dir/tuple_element.h>
#include <cuda/std/__tuple_dir/tuple_leaf.h>
#include <cuda/std/__type_traits/is_same.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <size_t _Ip, class... _Types>
[[nodiscard]] _CCCL_TRIVIAL_API constexpr tuple_element_t<_Ip, tuple<_Types...>>& get(tuple<_Types...>& __t) noexcept
{
  using _Tp _CCCL_NODEBUG = tuple_element_t<_Ip, tuple<_Types...>>;
  return static_cast<__tuple_leaf<_Ip, _Tp>&>(__t.__base()).__get();
}

template <size_t _Ip, class... _Types>
[[nodiscard]] _CCCL_TRIVIAL_API constexpr const tuple_element_t<_Ip, tuple<_Types...>>&
get(const tuple<_Types...>& __t) noexcept
{
  using _Tp _CCCL_NODEBUG = tuple_element_t<_Ip, tuple<_Types...>>;
  return static_cast<const __tuple_leaf<_Ip, _Tp>&>(__t.__base()).__get();
}

template <size_t _Ip, class... _Types>
[[nodiscard]] _CCCL_TRIVIAL_API constexpr tuple_element_t<_Ip, tuple<_Types...>>&&
get(tuple<_Types...>&& __t) noexcept // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
{
  using _Tp _CCCL_NODEBUG = tuple_element_t<_Ip, tuple<_Types...>>;
  return static_cast<_Tp&&>(static_cast<__tuple_leaf<_Ip, _Tp>&>(__t.__base()).__get());
}

template <size_t _Ip, class... _Types>
[[nodiscard]] _CCCL_TRIVIAL_API constexpr const tuple_element_t<_Ip, tuple<_Types...>>&&
get(const tuple<_Types...>&& __t) noexcept
{
  using _Tp _CCCL_NODEBUG = tuple_element_t<_Ip, tuple<_Types...>>;
  return static_cast<const _Tp&&>(static_cast<const __tuple_leaf<_Ip, _Tp>&>(__t.__base()).__get());
}

namespace __find_detail
{
inline constexpr size_t __not_found = ~size_t(0);
inline constexpr size_t __ambiguous = __not_found - 1;

template <size_t _Np>
[[nodiscard]] _CCCL_TRIVIAL_API _CCCL_CONSTEVAL size_t __find_idx(const bool (&__matches)[_Np]) noexcept
{
  size_t __result = __not_found;
  for (size_t __i = 0; __i < _Np; ++__i)
  {
    if (__matches[__i])
    {
      if (__result != __not_found)
      {
        return __ambiguous;
      }
      __result = __i;
    }
  }
  return __result;
}
} // namespace __find_detail

template <class _Tp, class... _Types>
struct __find_exactly_one_t
{
  static constexpr size_t value = ::cuda::std::__find_detail::__find_idx({is_same_v<_Tp, _Types>...});

  static_assert(value != __find_detail::__not_found, "type not found in type list");
  static_assert(value != __find_detail::__ambiguous, "type occurs more than once in type list");
};

template <class _Tp>
struct __find_exactly_one_t<_Tp>
{
  static_assert(!is_same_v<_Tp, _Tp>, "type not in empty type list");
};

// The element type is already known, so avoid instantiating the index-based get and tuple_element.
template <class _Tp, class... _Types>
using __tuple_leaf_by_type _CCCL_NODEBUG = __tuple_leaf<__find_exactly_one_t<_Tp, _Types...>::value, _Tp>;

template <class _Tp, class... _Types>
[[nodiscard]] _CCCL_TRIVIAL_API constexpr _Tp& get(tuple<_Types...>& __t) noexcept
{
  return static_cast<__tuple_leaf_by_type<_Tp, _Types...>&>(__t.__base()).__get();
}

template <class _Tp, class... _Types>
[[nodiscard]] _CCCL_TRIVIAL_API constexpr const _Tp& get(const tuple<_Types...>& __t) noexcept
{
  return static_cast<const __tuple_leaf_by_type<_Tp, _Types...>&>(__t.__base()).__get();
}

template <class _Tp, class... _Types>
[[nodiscard]] _CCCL_TRIVIAL_API constexpr _Tp&&
get(tuple<_Types...>&& __t) noexcept // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
{
  return static_cast<_Tp&&>(static_cast<__tuple_leaf_by_type<_Tp, _Types...>&>(__t.__base()).__get());
}

template <class _Tp, class... _Types>
[[nodiscard]] _CCCL_TRIVIAL_API constexpr const _Tp&& get(const tuple<_Types...>&& __t) noexcept
{
  return static_cast<const _Tp&&>(static_cast<const __tuple_leaf_by_type<_Tp, _Types...>&>(__t.__base()).__get());
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___TUPLE_GET_H
