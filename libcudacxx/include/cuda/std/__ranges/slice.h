//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_SLICE_H
#define _CUDA_STD___RANGES_SLICE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/constructible.h>
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/drop_view.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/take_view.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__utility/forward.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS
_CCCL_BEGIN_NAMESPACE_CPO(__slice)

struct __fn
{
  // [range.slice] Convert both indices to the range's difference type before subtracting.
  // The first index is used twice, but its conversion must only happen once.
  template <class _Range>
  [[nodiscard]] _CCCL_API static constexpr auto
  __go(_Range&& __range, range_difference_t<_Range> __first, range_difference_t<_Range> __last) noexcept(noexcept(
    ::cuda::std::ranges::views::take(::cuda::std::ranges::views::drop(::cuda::std::forward<_Range>(__range), __first),
                                     __last - __first)))
    -> decltype(::cuda::std::ranges::views::take(
      ::cuda::std::ranges::views::drop(::cuda::std::forward<_Range>(__range), __first), __last - __first))
  {
    return ::cuda::std::ranges::views::take(
      ::cuda::std::ranges::views::drop(::cuda::std::forward<_Range>(__range), __first), __last - __first);
  }

  _CCCL_TEMPLATE(class _Range, class _First, class _Last, class _Diff = range_difference_t<_Range>)
  _CCCL_REQUIRES(convertible_to<_First, _Diff> _CCCL_AND convertible_to<_Last, _Diff>)
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _First&& __first, _Last&& __last) noexcept(noexcept(
    __go(::cuda::std::forward<_Range>(__range),
         static_cast<_Diff>(::cuda::std::forward<_First>(__first)),
         static_cast<_Diff>(::cuda::std::forward<_Last>(__last)))))
    -> decltype(__go(::cuda::std::forward<_Range>(__range),
                     static_cast<_Diff>(::cuda::std::forward<_First>(__first)),
                     static_cast<_Diff>(::cuda::std::forward<_Last>(__last))))
  {
    return __go(::cuda::std::forward<_Range>(__range),
                static_cast<_Diff>(::cuda::std::forward<_First>(__first)),
                static_cast<_Diff>(::cuda::std::forward<_Last>(__last)));
  }

  _CCCL_TEMPLATE(class _First, class _Last)
  _CCCL_REQUIRES(constructible_from<decay_t<_First>, _First> _CCCL_AND constructible_from<decay_t<_Last>, _Last>)
  [[nodiscard]] _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_First&& __first, _Last&& __last) noexcept(
    is_nothrow_constructible_v<decay_t<_First>, _First> && is_nothrow_constructible_v<decay_t<_Last>, _Last>)
  {
    return ::cuda::std::ranges::__pipeable_bind_back(
      __fn{}, ::cuda::std::forward<_First>(__first), ::cuda::std::forward<_Last>(__last));
  }
};

_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
_CCCL_GLOBAL_CONSTANT auto slice = __slice::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_SLICE_H
