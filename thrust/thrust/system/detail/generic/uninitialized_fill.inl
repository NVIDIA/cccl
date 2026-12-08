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
#include <thrust/detail/execution_policy.h>
#include <thrust/detail/internal_functional.h>
#include <thrust/detail/raw_reference_cast.h>
#include <thrust/fill.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/system/detail/generic/uninitialized_fill.h>

#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_trivially_assignable.h>
#include <cuda/std/__type_traits/is_trivially_constructible.h>

THRUST_NAMESPACE_BEGIN
namespace system::detail::generic
{
namespace detail
{
template <typename DerivedPolicy, typename ForwardIterator, typename T>
_CCCL_HOST_DEVICE_API void uninitialized_fill(
  thrust::execution_policy<DerivedPolicy>& exec,
  ForwardIterator first,
  ForwardIterator last,
  const T& x,
  ::cuda::std::true_type) // ::cuda::std::is_trivially_copy_constructible
{
  thrust::fill(exec, first, last, x);
} // end uninitialized_fill()

template <typename DerivedPolicy, typename ForwardIterator, typename T>
_CCCL_HOST_DEVICE_API void uninitialized_fill(
  thrust::execution_policy<DerivedPolicy>& exec,
  ForwardIterator first,
  ForwardIterator last,
  const T& x,
  ::cuda::std::false_type) // ::cuda::std::is_trivially_copy_constructible
{
  using ValueType = thrust::detail::it_value_t<ForwardIterator>;

  thrust::for_each(exec, first, last, thrust::detail::uninitialized_fill_functor<ValueType>{static_cast<ValueType>(x)});
} // end uninitialized_fill()

template <typename DerivedPolicy, typename ForwardIterator, typename Size, typename T>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_fill_n(
  thrust::execution_policy<DerivedPolicy>& exec,
  ForwardIterator first,
  Size n,
  const T& x,
  ::cuda::std::true_type) // ::cuda::std::is_trivially_copy_constructible
{
  return thrust::fill_n(exec, first, n, x);
} // end uninitialized_fill()

template <typename DerivedPolicy, typename ForwardIterator, typename Size, typename T>
_CCCL_HOST_DEVICE_API ForwardIterator uninitialized_fill_n(
  thrust::execution_policy<DerivedPolicy>& exec,
  ForwardIterator first,
  Size n,
  const T& x,
  ::cuda::std::false_type) // ::cuda::std::is_trivially_copy_constructible
{
  using ValueType = thrust::detail::it_value_t<ForwardIterator>;

  return thrust::for_each_n(
    exec, first, n, thrust::detail::uninitialized_fill_functor<ValueType>{static_cast<ValueType>(x)});
} // end uninitialized_fill()
} // namespace detail

template <typename DerivedPolicy, typename ForwardIterator, typename T>
_CCCL_HOST_DEVICE_API void uninitialized_fill(
  thrust::execution_policy<DerivedPolicy>& exec, ForwardIterator first, ForwardIterator last, const T& x)
{
  using ValueType = thrust::detail::it_value_t<ForwardIterator>;

  using OutputReference = thrust::detail::raw_reference_t<::cuda::std::iter_reference_t<ForwardIterator>>;

  // fill assigns into the raw storage, which is only equivalent to constructing the elements if both are trivial
  using ValueTypeHasTrivialCopyConstructor =
    ::cuda::std::bool_constant<(::cuda::std::is_trivially_constructible_v<ValueType, const T&>
                                && ::cuda::std::is_trivially_assignable_v<OutputReference, const T&>)>;

  thrust::system::detail::generic::detail::uninitialized_fill(
    exec, first, last, x, ValueTypeHasTrivialCopyConstructor());
} // end uninitialized_fill()

template <typename DerivedPolicy, typename ForwardIterator, typename Size, typename T>
_CCCL_HOST_DEVICE_API ForwardIterator
uninitialized_fill_n(thrust::execution_policy<DerivedPolicy>& exec, ForwardIterator first, Size n, const T& x)
{
  using ValueType = thrust::detail::it_value_t<ForwardIterator>;

  using OutputReference = thrust::detail::raw_reference_t<::cuda::std::iter_reference_t<ForwardIterator>>;

  // fill assigns into the raw storage, which is only equivalent to constructing the elements if both are trivial
  using ValueTypeHasTrivialCopyConstructor =
    ::cuda::std::bool_constant<(::cuda::std::is_trivially_constructible_v<ValueType, const T&>
                                && ::cuda::std::is_trivially_assignable_v<OutputReference, const T&>)>;

  return thrust::system::detail::generic::detail::uninitialized_fill_n(
    exec, first, n, x, ValueTypeHasTrivialCopyConstructor());
} // end uninitialized_fill()
} // namespace system::detail::generic
THRUST_NAMESPACE_END
