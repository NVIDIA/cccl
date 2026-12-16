// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/*! \file for_each.h
 *  \brief HPX implementation of for_each/for_each_n.
 */

#pragma once

#include <thrust/detail/config.h>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header
#include <thrust/detail/raw_reference_cast.h>
#include <thrust/system/hpx/detail/contiguous_iterator.h>
#include <thrust/system/hpx/detail/execution_policy.h>
#include <thrust/system/hpx/detail/function.h>

#include <cuda/std/iterator>

#include <hpx/parallel/algorithms/for_each.hpp>
#include <hpx/runtime_local/runtime_local_fwd.hpp>

THRUST_NAMESPACE_BEGIN
namespace system::hpx::detail
{
template <typename DerivedPolicy, typename InputIterator, typename UnaryFunction>
InputIterator for_each(
  execution_policy<DerivedPolicy>& exec [[maybe_unused]], InputIterator first, InputIterator last, UnaryFunction f)
{
  // wrap f
  hpx_wrapped_function<UnaryFunction> wrapped_f{f};

  const auto n = ::cuda::std::distance(first, last);

  if constexpr (detail::is_hpx_compatible_iterator_v<InputIterator>)
  {
    if (::hpx::is_running())
    {
      (void) ::hpx::for_each(
        hpx::detail::to_hpx_execution_policy(exec),
        THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(first),
        THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(last),
        wrapped_f);
      return ::cuda::std::next(first, n);
    }
  }
  for (; first != last; ++first)
  {
    f(THRUST_NS_QUALIFIER::raw_reference_cast(*first));
  }
  return first;
}

template <typename DerivedPolicy, typename InputIterator, typename Size, typename UnaryFunction>
InputIterator
for_each_n(execution_policy<DerivedPolicy>& exec [[maybe_unused]], InputIterator first, Size n, UnaryFunction f)
{
  // wrap f
  hpx_wrapped_function<UnaryFunction> wrapped_f{f};

  if constexpr (detail::is_hpx_compatible_iterator_v<InputIterator>)
  {
    if (::hpx::is_running())
    {
      auto res = ::hpx::for_each_n(
        hpx::detail::to_hpx_execution_policy(exec),
        THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(first),
        n,
        wrapped_f);
      return detail::rewrap_contiguous_iterator(res, first);
    }
  }
  for (Size i = 0; i < n; ++i, (void) ++first)
  {
    f(THRUST_NS_QUALIFIER::raw_reference_cast(*first));
  }
  return first;
}
} // end namespace system::hpx::detail

THRUST_NAMESPACE_END
