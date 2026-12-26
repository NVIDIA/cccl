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
#include <thrust/copy.h>
#include <thrust/detail/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/system/detail/generic/uninitialized_copy.h>

#include <cuda/std/__iterator/advance.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__tuple_dir/get.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_trivially_copy_constructible.h>

THRUST_NAMESPACE_BEGIN
namespace system::detail::generic
{
namespace detail
{
template <typename InputType, typename OutputType>
struct uninitialized_copy_functor
{
  template <typename Tuple>
  _CCCL_HOST_DEVICE_API void operator()(Tuple t)
  {
    const InputType& in = ::cuda::std::get<0>(t);
    OutputType& out     = ::cuda::std::get<1>(t);
    ::new (static_cast<void*>(::cuda::std::addressof(out))) OutputType(in);
  } // end operator()()
}; // end uninitialized_copy_functor

// non-trivial copy constructor path
template <typename ExecutionPolicy, typename InputIterator, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy(
  thrust::execution_policy<ExecutionPolicy>& exec,
  InputIterator first,
  InputIterator last,
  ForwardIterator result,
  ::cuda::std::false_type) // ::cuda::std::is_trivially_copy_constructible
{
  // zip up the iterators
  using IteratorTuple = ::cuda::std::tuple<InputIterator, ForwardIterator>;
  using ZipIterator   = thrust::zip_iterator<IteratorTuple>;

  const ZipIterator begin = thrust::make_zip_iterator(first, result);
  ZipIterator end         = begin;

  // get a zip_iterator pointing to the end
  const thrust::detail::it_difference_t<InputIterator> n = ::cuda::std::distance(first, last);
  ::cuda::std::advance(end, n);

  // create a functor
  using InputType  = thrust::detail::it_value_t<InputIterator>;
  using OutputType = thrust::detail::it_value_t<ForwardIterator>;

  const detail::uninitialized_copy_functor<InputType, OutputType> f;

  // do the for_each
  thrust::for_each(exec, begin, end, f);

  // return the end of the output range
  return ::cuda::std::get<1>(end.get_iterator_tuple());
} // end uninitialized_copy()

// trivial copy constructor path
template <typename ExecutionPolicy, typename InputIterator, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy(
  thrust::execution_policy<ExecutionPolicy>& exec,
  InputIterator first,
  InputIterator last,
  ForwardIterator result,
  ::cuda::std::true_type) // ::cuda::std::is_trivially_copy_constructible
{
  return thrust::copy(exec, first, last, result);
} // end uninitialized_copy()

// non-trivial copy constructor path
template <typename ExecutionPolicy, typename InputIterator, typename Size, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy_n(
  thrust::execution_policy<ExecutionPolicy>& exec,
  InputIterator first,
  Size n,
  ForwardIterator result,
  ::cuda::std::false_type) // ::cuda::std::is_trivially_copy_constructible
{
  // zip up the iterators
  using IteratorTuple = ::cuda::std::tuple<InputIterator, ForwardIterator>;
  using ZipIterator   = thrust::zip_iterator<IteratorTuple>;

  const ZipIterator zipped_first = thrust::make_zip_iterator(first, result);

  // create a functor
  using InputType  = thrust::detail::it_value_t<InputIterator>;
  using OutputType = thrust::detail::it_value_t<ForwardIterator>;

  const detail::uninitialized_copy_functor<InputType, OutputType> f;

  // do the for_each_n
  const ZipIterator zipped_last = thrust::for_each_n(exec, zipped_first, n, f);

  // return the end of the output range
  return ::cuda::std::get<1>(zipped_last.get_iterator_tuple());
} // end uninitialized_copy_n()

// trivial copy constructor path
template <typename ExecutionPolicy, typename InputIterator, typename Size, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy_n(
  thrust::execution_policy<ExecutionPolicy>& exec,
  InputIterator first,
  Size n,
  ForwardIterator result,
  ::cuda::std::true_type) // ::cuda::std::is_trivially_copy_constructible
{
  return thrust::copy_n(exec, first, n, result);
} // end uninitialized_copy_n()
} // namespace detail

template <typename ExecutionPolicy, typename InputIterator, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy(
  thrust::execution_policy<ExecutionPolicy>& exec, InputIterator first, InputIterator last, ForwardIterator result)
{
  using ResultType = thrust::detail::it_value_t<ForwardIterator>;

  using ResultTypeHasTrivialCopyConstructor = typename ::cuda::std::is_trivially_copy_constructible<ResultType>::type;

  return thrust::system::detail::generic::detail::uninitialized_copy(
    exec, first, last, result, ResultTypeHasTrivialCopyConstructor());
} // end uninitialized_copy()

template <typename ExecutionPolicy, typename InputIterator, typename Size, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy_n(
  thrust::execution_policy<ExecutionPolicy>& exec, InputIterator first, Size n, ForwardIterator result)
{
  using ResultType = thrust::detail::it_value_t<ForwardIterator>;

  using ResultTypeHasTrivialCopyConstructor = typename ::cuda::std::is_trivially_copy_constructible<ResultType>::type;

  return thrust::system::detail::generic::detail::uninitialized_copy_n(
    exec, first, n, result, ResultTypeHasTrivialCopyConstructor());
} // end uninitialized_copy_n()
} // namespace system::detail::generic
THRUST_NAMESPACE_END
