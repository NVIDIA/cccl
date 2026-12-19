//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___UTILITY_INTEGER_SEQUENCE_H
#define _CUDA_STD___UTILITY_INTEGER_SEQUENCE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__tuple_dir/tuple_element.h>
#include <cuda/std/__tuple_dir/tuple_size.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_integral.h>

#include <cuda/std/__cccl/prologue.h>

// nvrtc doesn't advertise __make_integer_seq support, but it's available since 13.2.
#if _CCCL_CHECK_BUILTIN(make_integer_seq) || _CCCL_COMPILER(MSVC, >=, 19, 23) || _CCCL_CUDA_COMPILER(NVRTC, >=, 13, 2)
#  define _CCCL_BUILTIN_MAKE_INTEGER_SEQ(...) __make_integer_seq<__VA_ARGS__>
#endif // has __make_integer_seq

#if _CCCL_HAS_BUILTIN(__integer_pack) || _CCCL_COMPILER(GCC, >=, 8)
#  define _CCCL_BUILTIN_INTEGER_PACK(...) __integer_pack(__VA_ARGS__)
#endif // _CCCL_HAS_BUILTIN(__integer_pack) || _CCCL_COMPILER(GCC, >=, 8)

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <size_t...>
struct __tuple_indices
{};

#if !defined(_CCCL_BUILTIN_MAKE_INTEGER_SEQ) && !defined(_CCCL_BUILTIN_INTEGER_PACK)

namespace __detail
{
// Build eight blocks of N / 8 indices, then append the remaining N % 8 indices.
// Passing the block size is faster on NVRTC than using sizeof...(_Is) inside each pack expansion.
template <size_t _BlockSize, class _Indices, class _Remainder>
struct __repeat_indices;

template <size_t _BlockSize, size_t... _Is, size_t... _Extra>
struct __repeat_indices<_BlockSize, __tuple_indices<_Is...>, __tuple_indices<_Extra...>>
{
  using type _CCCL_NODEBUG =
    __tuple_indices<_Is...,
                    _BlockSize + _Is...,
                    2 * _BlockSize + _Is...,
                    3 * _BlockSize + _Is...,
                    4 * _BlockSize + _Is...,
                    5 * _BlockSize + _Is...,
                    6 * _BlockSize + _Is...,
                    7 * _BlockSize + _Is...,
                    8 * _BlockSize + _Extra...>;
};

template <size_t _Np>
struct __make_indices
    : __repeat_indices<_Np / 8, typename __make_indices<_Np / 8>::type, typename __make_indices<_Np % 8>::type>
{};

template <>
struct __make_indices<0>
{
  using type = __tuple_indices<>;
};
template <>
struct __make_indices<1>
{
  using type = __tuple_indices<0>;
};
template <>
struct __make_indices<2>
{
  using type = __tuple_indices<0, 1>;
};
template <>
struct __make_indices<3>
{
  using type = __tuple_indices<0, 1, 2>;
};
template <>
struct __make_indices<4>
{
  using type = __tuple_indices<0, 1, 2, 3>;
};
template <>
struct __make_indices<5>
{
  using type = __tuple_indices<0, 1, 2, 3, 4>;
};
template <>
struct __make_indices<6>
{
  using type = __tuple_indices<0, 1, 2, 3, 4, 5>;
};
template <>
struct __make_indices<7>
{
  using type = __tuple_indices<0, 1, 2, 3, 4, 5, 6>;
};
} // namespace __detail

#endif // !_CCCL_BUILTIN_MAKE_INTEGER_SEQ && !_CCCL_BUILTIN_INTEGER_PACK

template <class _Tp, _Tp... _Ip>
struct _CCCL_TYPE_VISIBILITY_DEFAULT integer_sequence
{
  using value_type = _Tp;
  static_assert(is_integral_v<_Tp>, "std::integer_sequence can only be instantiated with an integral type");
  static _CCCL_API constexpr size_t size() noexcept
  {
    return sizeof...(_Ip);
  }
};

template <size_t... _Ip>
using index_sequence = integer_sequence<size_t, _Ip...>;

#ifdef _CCCL_BUILTIN_MAKE_INTEGER_SEQ

template <class _Tp, _Tp _Ep>
using __make_integer_sequence _CCCL_NODEBUG = _CCCL_BUILTIN_MAKE_INTEGER_SEQ(integer_sequence, _Tp, _Ep);

#elif defined(_CCCL_BUILTIN_INTEGER_PACK)

template <class _Tp, _Tp _Ep>
using __make_integer_sequence _CCCL_NODEBUG = integer_sequence<_Tp, _CCCL_BUILTIN_INTEGER_PACK(_Ep)...>;

#else // ^^^ _CCCL_BUILTIN_INTEGER_PACK ^^^ / vvv !_CCCL_BUILTIN_INTEGER_PACK vvv

template <class _Tp, _Tp _Np, class _Indices = typename __detail::__make_indices<0 <= _Np ? _Np : 0>::type>
struct __make_integer_sequence_checked;

template <class _Tp, _Tp _Np, size_t... _Is>
struct __make_integer_sequence_checked<_Tp, _Np, __tuple_indices<_Is...>>
{
  static_assert(is_integral_v<_Tp>, "std::make_integer_sequence can only be instantiated with an integral type");
  static_assert(0 <= _Np, "std::make_integer_sequence must have a non-negative sequence length");
  using type _CCCL_NODEBUG = integer_sequence<_Tp, _Is...>;
};

template <class _Tp, _Tp _Ep>
using __make_integer_sequence _CCCL_NODEBUG = typename __make_integer_sequence_checked<_Tp, _Ep>::type;

#endif // !_CCCL_BUILTIN_INTEGER_PACK

template <class _Tp, _Tp _Np>
using make_integer_sequence = __make_integer_sequence<_Tp, _Np>;

template <size_t _Np>
using make_index_sequence = make_integer_sequence<size_t, _Np>;

template <class... _Tp>
using index_sequence_for = make_index_sequence<sizeof...(_Tp)>;

// specialize cuda::std::tuple_size and cuda::std::tuple_element for cuda::std::integer_sequence

template <class _Tp, _Tp... _Indices>
struct tuple_size<integer_sequence<_Tp, _Indices...>> : integral_constant<size_t, sizeof...(_Indices)>
{};

template <size_t _Ip, class _Tp, _Tp... _Indices>
struct tuple_element<_Ip, integer_sequence<_Tp, _Indices...>>
{
  static_assert(_Ip < sizeof...(_Indices),
                "Index out of bounds in cuda::std::tuple_element<> (cuda::std::integer_sequence)");
  using type _CCCL_NODEBUG = _Tp;
};

template <size_t _Ip, class _Tp, _Tp... _Indices>
struct tuple_element<_Ip, const integer_sequence<_Tp, _Indices...>>
{
  static_assert(_Ip < sizeof...(_Indices),
                "Index out of bounds in cuda::std::tuple_element<> (const cuda::std::integer_sequence)");
  using type _CCCL_NODEBUG = _Tp;
};

template <size_t _Ip, class _Tp, _Tp... _Indices>
[[nodiscard]] _CCCL_API constexpr _Tp get(integer_sequence<_Tp, _Indices...>) noexcept
{
  static_assert(_Ip < sizeof...(_Indices), "Index out of bounds in cuda::std::get<> (cuda::std::integer_sequence)");
  constexpr _Tp __indices[]{_Indices...};
  return __indices[_Ip];
}

_CCCL_END_NAMESPACE_CUDA_STD

// tuple protocol for cuda::std::integer_sequence

_CCCL_BEGIN_NAMESPACE_STD

template <class _Tp, _Tp... _Indices>
struct tuple_size<::cuda::std::integer_sequence<_Tp, _Indices...>>
    : ::cuda::std::integral_constant<::cuda::std::size_t, sizeof...(_Indices)>
{};

template <::cuda::std::size_t _Ip, class _Tp, _Tp... _Indices>
struct tuple_element<_Ip, ::cuda::std::integer_sequence<_Tp, _Indices...>>
{
  static_assert(_Ip < sizeof...(_Indices), "Index out of bounds in std::tuple_element<> (cuda::std::integer_sequence)");
  using type _CCCL_NODEBUG = _Tp;
};

template <::cuda::std::size_t _Ip, class _Tp, _Tp... _Indices>
struct tuple_element<_Ip, const ::cuda::std::integer_sequence<_Tp, _Indices...>>
{
  static_assert(_Ip < sizeof...(_Indices),
                "Index out of bounds in std::tuple_element<> (const cuda::std::integer_sequence)");
  using type _CCCL_NODEBUG = _Tp;
};

_CCCL_END_NAMESPACE_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___UTILITY_INTEGER_SEQUENCE_H
