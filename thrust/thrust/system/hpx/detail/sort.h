// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <thrust/detail/config.h>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/system/detail/sequential/sort.h>
#include <thrust/system/hpx/detail/contiguous_iterator.h>
#include <thrust/system/hpx/detail/execution_policy.h>
#include <thrust/system/hpx/detail/function.h>

#include <hpx/parallel/algorithms/stable_sort.hpp>

THRUST_NAMESPACE_BEGIN
namespace system::hpx::detail
{
template <typename DerivedPolicy, typename RandomAccessIterator, typename StrictWeakOrdering>
void stable_sort(execution_policy<DerivedPolicy>& exec [[maybe_unused]],
                 RandomAccessIterator first,
                 RandomAccessIterator last,
                 StrictWeakOrdering comp)
{
  // wrap comp
  hpx_wrapped_function<StrictWeakOrdering> wrapped_comp{comp};

  if constexpr (detail::is_hpx_compatible_iterator_v<RandomAccessIterator>
                && ::hpx::traits::is_random_access_iterator_v<
                  std::decay_t<decltype(THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(first))>>)
  {
    return ::hpx::stable_sort(
      hpx::detail::to_hpx_execution_policy(exec),
      THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(first),
      THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(last),
      wrapped_comp);
  }
  else
  {
    return thrust::system::detail::sequential::stable_sort(exec, first, last, comp);
  }
}
} // end namespace system::hpx::detail

THRUST_NAMESPACE_END
