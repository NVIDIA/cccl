// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/*! \file copy_if.h
 *   \brief HPX implementation of copy_if.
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
#include <thrust/system/detail/generic/copy_if.h>
#include <thrust/system/hpx/detail/contiguous_iterator.h>
#include <thrust/system/hpx/detail/execution_policy.h>
#include <thrust/system/hpx/detail/function.h>

#include <cuda/std/__type_traits/is_same.h>

#include <hpx/parallel/algorithms/copy.hpp>

THRUST_NAMESPACE_BEGIN
namespace system::hpx::detail
{
template <typename ExecutionPolicy, typename InputIterator, typename OutputIterator, typename Predicate>
OutputIterator
copy_if(execution_policy<ExecutionPolicy>& exec [[maybe_unused]],
        InputIterator first,
        InputIterator last,
        OutputIterator result,
        Predicate pred)
{
  hpx_wrapped_function<Predicate> wrapped_pred{pred};

  if constexpr (detail::is_hpx_compatible_iterator_v<InputIterator>
                && detail::is_hpx_compatible_iterator_v<OutputIterator>)
  {
    auto res = ::hpx::copy_if(
      hpx::detail::to_hpx_execution_policy(exec),
      THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(first),
      THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(last),
      THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(result),
      wrapped_pred);
    return detail::rewrap_contiguous_iterator(res, result);
  }
  else
  {
    for (; first != last; ++first)
    {
      if (pred(THRUST_NS_QUALIFIER::raw_reference_cast(*first)))
      {
        *result = *first;
        ++result;
      }
    }
    return result;
  }
}

template <typename ExecutionPolicy,
          typename InputIterator1,
          typename InputIterator2,
          typename OutputIterator,
          typename Predicate>
OutputIterator copy_if(
  execution_policy<ExecutionPolicy>& exec,
  InputIterator1 first,
  InputIterator1 last,
  InputIterator2 stencil,
  OutputIterator result,
  Predicate pred)
{
  if constexpr (::cuda::std::is_same_v<InputIterator1, InputIterator2>)
  {
    if (first == stencil)
    {
      return copy_if(exec, first, last, result, pred);
    }
  }

  return thrust::system::detail::generic::copy_if(exec, first, last, stencil, result, pred);
}
} // end namespace system::hpx::detail
THRUST_NAMESPACE_END
