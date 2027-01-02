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
#include <thrust/detail/raw_reference_cast.h>
#include <thrust/for_each.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/iterator_traversal_tags.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/system/detail/generic/uninitialized_copy.h>

#include <cuda/std/__iterator/advance.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__tuple_dir/get.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_trivially_assignable.h>
#include <cuda/std/__type_traits/is_trivially_constructible.h>

THRUST_NAMESPACE_BEGIN
namespace system::detail::generic
{
namespace detail
{
// copy construction can be replaced by assignment only if constructing and assigning an output element from an input
// element are both trivial (same condition as the CUDA backend)
template <typename Iterator>
using raw_iter_reference_t = thrust::detail::raw_reference_t<::cuda::std::iter_reference_t<Iterator>>;

template <typename InputIterator, typename ForwardIterator>
using trivially_copyable_into = ::cuda::std::bool_constant<(
  ::cuda::std::is_trivially_constructible_v<thrust::detail::it_value_t<ForwardIterator>,
                                            raw_iter_reference_t<InputIterator>>
  && ::cuda::std::is_trivially_assignable_v<raw_iter_reference_t<ForwardIterator>, raw_iter_reference_t<InputIterator>>)>;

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

// a single pass input range cannot be measured first and traversed again, so the output is constructed in a plain loop
// while traversing the input once, which also keeps the input iterator out of zip_iterator, since its operators (like
// those of std::istream_iterator) may only be host functions
template <typename InputIterator>
inline constexpr bool is_single_pass_v =
  !::cuda::std::is_convertible_v<thrust::iterator_traversal_t<InputIterator>, thrust::forward_traversal_tag>;

// non-trivial copy constructor path
_CCCL_EXEC_CHECK_DISABLE
template <typename ExecutionPolicy, typename InputIterator, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy(
  thrust::execution_policy<ExecutionPolicy>& exec,
  InputIterator first,
  InputIterator last,
  ForwardIterator result,
  ::cuda::std::false_type) // ::cuda::std::is_trivially_copy_constructible
{
  // create a functor
  using InputType  = thrust::detail::it_value_t<InputIterator>;
  using OutputType = thrust::detail::it_value_t<ForwardIterator>;

  if constexpr (is_single_pass_v<InputIterator>)
  {
    for (; first != last; ++first, (void) ++result)
    {
      // unwrap proxy references, like thrust::for_each does for the forward path
      const InputType& in = thrust::raw_reference_cast(*first);
      ::new (static_cast<void*>(::cuda::std::addressof(thrust::raw_reference_cast(*result)))) OutputType(in);
    }
    return result;
  }
  else
  {
    const detail::uninitialized_copy_functor<InputType, OutputType> f;

    // zip up the iterators
    using IteratorTuple = ::cuda::std::tuple<InputIterator, ForwardIterator>;
    using ZipIterator   = thrust::zip_iterator<IteratorTuple>;

    const ZipIterator begin = thrust::make_zip_iterator(first, result);
    ZipIterator end         = begin;

    // get a zip_iterator pointing to the end
    const thrust::detail::it_difference_t<InputIterator> n = ::cuda::std::distance(first, last);
    ::cuda::std::advance(end, n);

    // do the for_each
    thrust::for_each(exec, begin, end, f);

    // return the end of the output range
    return ::cuda::std::get<1>(end.get_iterator_tuple());
  }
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
_CCCL_EXEC_CHECK_DISABLE
template <typename ExecutionPolicy, typename InputIterator, typename Size, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy_n(
  thrust::execution_policy<ExecutionPolicy>& exec,
  InputIterator first,
  Size n,
  ForwardIterator result,
  ::cuda::std::false_type) // ::cuda::std::is_trivially_copy_constructible
{
  // create a functor
  using InputType  = thrust::detail::it_value_t<InputIterator>;
  using OutputType = thrust::detail::it_value_t<ForwardIterator>;

  if constexpr (is_single_pass_v<InputIterator>)
  {
    for (; n > 0; ++first, (void) ++result, --n)
    {
      // unwrap proxy references, like thrust::for_each_n does for the forward path
      const InputType& in = thrust::raw_reference_cast(*first);
      ::new (static_cast<void*>(::cuda::std::addressof(thrust::raw_reference_cast(*result)))) OutputType(in);
    }
    return result;
  }
  else
  {
    // zip up the iterators
    using IteratorTuple = ::cuda::std::tuple<InputIterator, ForwardIterator>;
    using ZipIterator   = thrust::zip_iterator<IteratorTuple>;

    const ZipIterator zipped_first = thrust::make_zip_iterator(first, result);

    const detail::uninitialized_copy_functor<InputType, OutputType> f;

    // do the for_each_n
    const ZipIterator zipped_last = thrust::for_each_n(exec, zipped_first, n, f);

    // return the end of the output range
    return ::cuda::std::get<1>(zipped_last.get_iterator_tuple());
  }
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

_CCCL_EXEC_CHECK_DISABLE
template <typename ExecutionPolicy, typename InputIterator, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy(
  thrust::execution_policy<ExecutionPolicy>& exec, InputIterator first, InputIterator last, ForwardIterator result)
{
  using ResultTypeHasTrivialCopyConstructor = detail::trivially_copyable_into<InputIterator, ForwardIterator>;

  return thrust::system::detail::generic::detail::uninitialized_copy(
    exec, first, last, result, ResultTypeHasTrivialCopyConstructor());
} // end uninitialized_copy()

_CCCL_EXEC_CHECK_DISABLE
template <typename ExecutionPolicy, typename InputIterator, typename Size, typename ForwardIterator>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_copy_n(
  thrust::execution_policy<ExecutionPolicy>& exec, InputIterator first, Size n, ForwardIterator result)
{
  using ResultTypeHasTrivialCopyConstructor = detail::trivially_copyable_into<InputIterator, ForwardIterator>;

  return thrust::system::detail::generic::detail::uninitialized_copy_n(
    exec, first, n, result, ResultTypeHasTrivialCopyConstructor());
} // end uninitialized_copy_n()
} // namespace system::detail::generic
THRUST_NAMESPACE_END
