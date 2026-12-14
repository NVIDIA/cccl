//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_RANGE_TO_SEQUENCE_H
#define _CUDA___COOP___GROUP_RANGE_TO_SEQUENCE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__iterator/distance.h>
#  include <cuda/std/__memory/addressof.h>
#  include <cuda/std/__ranges/access.h>
#  include <cuda/std/__ranges/concepts.h>
#  include <cuda/std/__type_traits/is_integer.h>
#  include <cuda/std/__type_traits/is_valid_expansion.h>
#  include <cuda/std/__type_traits/remove_cv.h>
#  include <cuda/std/__type_traits/remove_cvref.h>
#  include <cuda/std/__utility/cmp.h>
#  include <cuda/std/__utility/constant_wrapper.h>
#  include <cuda/std/__utility/integer_sequence.h>
#  include <cuda/std/array>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

_CCCL_TEMPLATE(class _Tp, class _Int, _Int... _Values)
_CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp> _CCCL_AND ::cuda::std::__cccl_is_cv_integer_v<_Int>)
[[nodiscard]] _CCCL_API constexpr ::cuda::std::array<::cuda::std::remove_cv_t<_Int>, sizeof...(_Values)>
__static_range_values(const ::cuda::std::integer_sequence<_Int, _Values...>*)
{
  return {_Values...};
}

// Build the array from left to right so a forward iterator traverses the range only once after it has been counted.
template <class _Range, ::cuda::std::size_t... _Is>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::array<::cuda::std::ranges::range_value_t<_Range>, sizeof...(_Is)>
__range_to_array(_Range& __range, ::cuda::std::index_sequence<_Is...>)
{
  auto __it = ::cuda::std::ranges::begin(__range);
  return {((void) _Is, *__it++)...};
}

template <class _Wrapper>
[[nodiscard]] _CCCL_API constexpr auto __static_range_size(const _Wrapper* __wrapper)
  -> decltype(::cuda::std::ranges::distance(__wrapper->value))
{
  if constexpr (::cuda::std::__is_cuda_std_constant_wrapper_v<_Wrapper>)
  {
    // On NVCC/MSVC, value is a host reference. __get() returns the template argument directly.
    return ::cuda::std::ranges::distance(_Wrapper::__get());
  }
  else
  {
    // Probe through a null wrapper. A static member still has an address.
    return ::cuda::std::addressof(__wrapper->value) != nullptr ? ::cuda::std::ranges::distance(__wrapper->value) : -1;
  }
}

_CCCL_TEMPLATE(class _Tp,
               class _Wrapper,
               class _Range = decltype((_Wrapper::value)),
               auto _Size   = ::cuda::__coop::__static_range_size(static_cast<const _Wrapper*>(nullptr)))
_CCCL_REQUIRES((_Size >= 0)
                 _CCCL_AND ::cuda::std::__cccl_is_integer_v<_Tp> _CCCL_AND ::cuda::std::ranges::forward_range<_Range>
                   _CCCL_AND ::cuda::std::__cccl_is_integer_v<::cuda::std::ranges::range_value_t<_Range>>)
[[nodiscard]] _CCCL_API constexpr auto __static_range_values(const _Wrapper* __wrapper)
{
  // Deduce the array type here to keep the dependent size out of the return type emitted by NVCC 12.0.
  using _Indices = ::cuda::std::make_index_sequence<static_cast<::cuda::std::size_t>(_Size)>;
  if constexpr (::cuda::std::__is_cuda_std_constant_wrapper_v<_Wrapper>)
  {
    return ::cuda::__coop::__range_to_array(_Wrapper::__get(), _Indices{});
  }
  else
  {
    return ::cuda::__coop::__range_to_array(__wrapper->value, _Indices{});
  }
}

// A runtime range may also have a member named value. Probe its elements in a constant expression before selecting
// the static deduction guide. Keep the probe constexpr so failed evaluation is a substitution failure on GCC 11.
template <class _Tp,
          class _StaticRange,
          bool =
            (static_cast<void>(::cuda::__coop::__static_range_values<_Tp>(static_cast<_StaticRange*>(nullptr))), true)>
struct __static_range_array
{
  static constexpr auto value = ::cuda::__coop::__static_range_values<_Tp>(static_cast<_StaticRange*>(nullptr));
};

template <class _Tp, class _StaticRange>
using __static_range_source_t _CCCL_NODEBUG = __static_range_array<_Tp, ::cuda::std::remove_cvref_t<_StaticRange>>;

template <class _Tp, class _StaticRange>
_CCCL_CONCEPT __can_to_integer_sequence =
  ::cuda::std::_IsValidExpansion<__static_range_source_t, _Tp, _StaticRange>::value;

// Evaluate the fold in a function body: NVCC/MSVC fails substitution for this fold in a template constraint.
template <class _Tp, class _Array, ::cuda::std::size_t... _Is>
[[nodiscard]] _CCCL_API constexpr bool __array_values_in_range(::cuda::std::index_sequence<_Is...>)
{
  return (::cuda::std::in_range<_Tp>(_Array::value[_Is]) && ...);
}

// Keep out-of-range values a substitution failure for constructor constraints. Deduction guides diagnose them below.
_CCCL_TEMPLATE(class _Tp, class _Array, ::cuda::std::size_t... _Is)
_CCCL_REQUIRES((::cuda::__coop::__array_values_in_range<_Tp, _Array>(::cuda::std::index_sequence<_Is...>{})))
_CCCL_DEVICE_API auto __array_to_integer_sequence(::cuda::std::index_sequence<_Is...>)
  -> ::cuda::std::integer_sequence<_Tp, static_cast<_Tp>(_Array::value[_Is])...>;

template <class _Tp, class _Array>
using __array_to_integer_sequence_t _CCCL_NODEBUG = decltype(::cuda::__coop::__array_to_integer_sequence<_Tp, _Array>(
  ::cuda::std::make_index_sequence<_Array::value.size()>{}));

template <class _Tp, class _StaticRange>
using __to_integer_sequence_t _CCCL_NODEBUG =
  __array_to_integer_sequence_t<_Tp, __static_range_source_t<_Tp, _StaticRange>>;

template <class _Tp, class _Array>
struct __checked_to_integer_sequence
{
  static_assert(::cuda::std::_IsValidExpansion<__array_to_integer_sequence_t, _Tp, _Array>::value,
                "static range elements must be representable in the target type without narrowing");
  using type _CCCL_NODEBUG = __array_to_integer_sequence_t<_Tp, _Array>;
};

template <class _Tp, class _StaticRange>
using __checked_to_integer_sequence_t _CCCL_NODEBUG =
  typename __checked_to_integer_sequence<_Tp, __static_range_source_t<_Tp, _StaticRange>>::type;

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_RANGE_TO_SEQUENCE_H
