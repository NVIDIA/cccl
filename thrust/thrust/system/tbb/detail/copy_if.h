// SPDX-FileCopyrightText: Copyright (c) 2008-2013, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/detail/function.h>
#include <thrust/detail/type_traits/minimum_type.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/system/detail/sequential/copy_if.h>
#include <thrust/system/tbb/detail/execution_policy.h>

#include <cuda/std/__iterator/advance.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__type_traits/is_convertible.h>

#include <tbb/blocked_range.h>
#include <tbb/parallel_scan.h>

THRUST_NAMESPACE_BEGIN
namespace system::tbb::detail
{
namespace copy_if_detail
{
template <typename InputIterator1, typename InputIterator2, typename OutputIterator, typename Predicate, typename Size>
struct body
{
  InputIterator1 first;
  InputIterator2 stencil;
  OutputIterator result;
  thrust::detail::wrapped_function<Predicate, bool> pred;
  Size sum;

  _CCCL_HOST_API body(InputIterator1 first, InputIterator2 stencil, OutputIterator result, Predicate pred)
      : first(first)
      , stencil(stencil)
      , result(result)
      , pred{pred}
      , sum(0)
  {}

  _CCCL_HOST_API body(body& b, ::tbb::split)
      : first(b.first)
      , stencil(b.stencil)
      , result(b.result)
      , pred{b.pred}
      , sum(0)
  {}

  _CCCL_HOST_API void operator()(const ::tbb::blocked_range<Size>& r, ::tbb::pre_scan_tag)
  {
    InputIterator2 iter = stencil + r.begin();

    for (Size i = r.begin(); i != r.end(); ++i, ++iter)
    {
      if (pred(*iter))
      {
        ++sum;
      }
    }
  }

  _CCCL_HOST_API void operator()(const ::tbb::blocked_range<Size>& r, ::tbb::final_scan_tag)
  {
    InputIterator1 iter1 = first + r.begin();
    InputIterator2 iter2 = stencil + r.begin();
    OutputIterator iter3 = result + sum;

    for (Size i = r.begin(); i != r.end(); ++i, ++iter1, ++iter2)
    {
      if (pred(*iter2))
      {
        *iter3 = *iter1;
        ++sum;
        ++iter3;
      }
    }
  }

  _CCCL_HOST_API void reverse_join(body& b)
  {
    sum = b.sum + sum;
  }

  _CCCL_HOST_API void assign(body& b)
  {
    sum = b.sum;
  }
}; // end body
} // namespace copy_if_detail

template <typename DerivedPolicy,
          typename InputIterator1,
          typename InputIterator2,
          typename OutputIterator,
          typename Predicate>
_CCCL_HOST_API OutputIterator copy_if(
  execution_policy<DerivedPolicy>& exec,
  InputIterator1 first,
  InputIterator1 last,
  InputIterator2 stencil,
  OutputIterator result,
  Predicate pred)
{
  using traversal = thrust::detail::minimum_type<typename iterator_traversal<InputIterator1>::type,
                                                 typename iterator_traversal<InputIterator2>::type,
                                                 typename iterator_traversal<OutputIterator>::type>;
  if constexpr (::cuda::std::is_convertible_v<traversal, random_access_traversal_tag>)
  {
    using Size = thrust::detail::it_difference_t<InputIterator1>;
    using Body = typename copy_if_detail::body<InputIterator1, InputIterator2, OutputIterator, Predicate, Size>;

    const Size n = ::cuda::std::distance(first, last);

    if (n != 0)
    {
      Body body(first, stencil, result, pred);
      ::tbb::parallel_scan(::tbb::blocked_range<Size>(0, n), body);
      ::cuda::std::advance(result, body.sum);
    }

    return result;
  }
  else
  {
    return system::detail::sequential::copy_if(exec, first, last, stencil, result, pred);
  }
} // end copy_if()
} // namespace system::tbb::detail
THRUST_NAMESPACE_END
