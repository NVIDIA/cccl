// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/*! \file count.h
 *  \brief HPX implementation of count/count_if.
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

#include <iterator>
#include <type_traits>

#include <hpx/parallel/algorithms/count.hpp>

THRUST_NAMESPACE_BEGIN
namespace system::hpx::detail
{
template <typename DerivedPolicy, typename InputIterator, typename EqualityComparable>
typename ::cuda::std::iterator_traits<InputIterator>::difference_type
count(execution_policy<DerivedPolicy>& exec [[maybe_unused]],
      InputIterator first,
      InputIterator last,
      const EqualityComparable& value)
{
  if constexpr (detail::is_hpx_compatible_iterator_v<InputIterator>)
  {
    return ::hpx::count(hpx::detail::to_hpx_execution_policy(exec),
                        THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(first),
                        THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(last),
                        value);
  }
  else
  {
    typename ::cuda::std::iterator_traits<InputIterator>::difference_type result = 0;
    for (; first != last; ++first)
    {
      if (THRUST_NS_QUALIFIER::raw_reference_cast(*first) == value)
      {
        ++result;
      }
    }
    return result;
  }
}

template <typename DerivedPolicy, typename InputIterator, typename Predicate>
typename ::cuda::std::iterator_traits<InputIterator>::difference_type count_if(
  execution_policy<DerivedPolicy>& exec [[maybe_unused]], InputIterator first, InputIterator last, Predicate pred)
{
  // wrap pred
  hpx_wrapped_function<Predicate> wrapped_pred{pred};

  if constexpr (detail::is_hpx_compatible_iterator_v<InputIterator>)
  {
    return ::hpx::count_if(
      hpx::detail::to_hpx_execution_policy(exec),
      THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(first),
      THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(last),
      wrapped_pred);
  }
  else
  {
    typename ::cuda::std::iterator_traits<InputIterator>::difference_type result = 0;
    for (; first != last; ++first)
    {
      if (pred(THRUST_NS_QUALIFIER::raw_reference_cast(*first)))
      {
        ++result;
      }
    }
    return result;
  }
}
} // end namespace system::hpx::detail

THRUST_NAMESPACE_END
