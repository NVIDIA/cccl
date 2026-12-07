//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_RANGE_TO_SEQUENCE_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_RANGE_TO_SEQUENCE_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__numeric/narrow.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__utility/cmp.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/array>

#include <cuda/std/__cccl/prologue.h>

#ifndef _CCCL_DOXYGEN_INVOKED

namespace cuda::experimental::coop
{
// Materialize a compile-time range of \c _Size elements into an array. Only requires forward iterators.
template <::cuda::std::size_t _Size, class _Range>
[[nodiscard]] _CCCL_API _CCCL_CONSTEVAL ::cuda::std::array<::cuda::std::size_t, _Size>
__range_to_array(const _Range& __range)
{
  ::cuda::std::array<::cuda::std::size_t, _Size> __ret{};
  auto __it = ::cuda::std::ranges::begin(__range);
  for (::cuda::std::size_t __i = 0; __i < _Size; ++__i, (void) ++__it)
  {
    __ret[__i] = ::cuda::narrow<::cuda::std::size_t>(*__it);
  }
  return __ret;
}

// Holds the elements of a compile-time range as an array, so that the array can be passed around as a type.
// The primary template handles every type with a static member \c value that is a range, e.g. \c constant_wrapper.
template <class _StaticRange>
struct __static_range_array
{
  static constexpr auto value = ::cuda::experimental::coop::__range_to_array<static_cast<::cuda::std::size_t>(
    ::cuda::std::ranges::distance(_StaticRange::value))>(_StaticRange::value);
};

template <class _Int, _Int... _Values>
struct __static_range_array<::cuda::std::integer_sequence<_Int, _Values...>>
{
  static constexpr ::cuda::std::array<::cuda::std::size_t, sizeof...(_Values)> value{
    ::cuda::narrow<::cuda::std::size_t>(_Values)...};
};

template <class _Holder, ::cuda::std::size_t... _Is>
_CCCL_DEVICE_API auto __array_to_index_sequence(::cuda::std::index_sequence<_Is...>)
  -> ::cuda::std::index_sequence<_Holder::value[_Is]...>;

// Turns the array \c _Holder::value into an index sequence of its elements.
template <class _Holder>
using __array_to_index_sequence_t _CCCL_NODEBUG =
  decltype(::cuda::experimental::coop::__array_to_index_sequence<_Holder>(
    ::cuda::std::make_index_sequence<_Holder::value.size()>{}));

// Any type with a static member \c value that is a compile-time range, e.g. a \c constant_wrapper.
_CCCL_TEMPLATE(class _Wrapper)
_CCCL_REQUIRES(::cuda::std::ranges::forward_range<decltype((_Wrapper::value))> _CCCL_AND ::cuda::std::
                 is_convertible_v<::cuda::std::ranges::range_value_t<decltype((_Wrapper::value))>, ::cuda::std::size_t>)
_CCCL_DEVICE_API auto __to_index_sequence(const _Wrapper&)
  -> __array_to_index_sequence_t<__static_range_array<_Wrapper>>;

// The values are checked here, so that a sequence with unrepresentable values is rejected in a SFINAE friendly way.
// Unary + promotes character and bool operands to integer types accepted by in_range.
_CCCL_TEMPLATE(class _Int, _Int... _Values)
_CCCL_REQUIRES((::cuda::std::in_range<::cuda::std::size_t>(+_Values) && ...))
_CCCL_DEVICE_API auto __to_index_sequence(const ::cuda::std::integer_sequence<_Int, _Values...>&)
  -> __array_to_index_sequence_t<__static_range_array<::cuda::std::integer_sequence<_Int, _Values...>>>;

template <class _StaticRange>
using __to_index_sequence_t _CCCL_NODEBUG =
  decltype(::cuda::experimental::coop::__to_index_sequence(::cuda::std::declval<const _StaticRange&>()));
} // namespace cuda::experimental::coop

#endif // !_CCCL_DOXYGEN_INVOKED

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_RANGE_TO_SEQUENCE_CUH
