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
#include <thrust/iterator/iterator_traits.h>
#include <thrust/tabulate.h>

#if _CCCL_HAS_NVFP16()
#  include <cuda/std/__floating_point/cast.h>
#  include <cuda/std/__floating_point/constants.h>
#  include <cuda/std/__type_traits/is_same.h>
#endif // _CCCL_HAS_NVFP16()

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__utility/move.h>

THRUST_NAMESPACE_BEGIN
namespace system::detail::generic
{
namespace detail
{
template <typename T>
struct compute_sequence_value
{
  T init;
  T step;

  _CCCL_EXEC_CHECK_DISABLE
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr T default_step()
  {
#if _CCCL_HAS_NVFP16()
    if constexpr (::cuda::std::is_same_v<T, __half>)
    {
      // T{1} is unavailable when __CUDA_NO_HALF_CONVERSIONS__ is defined.
      return ::cuda::std::__fp_one<T>();
    }
    else
#endif // _CCCL_HAS_NVFP16()
    {
      return T{1};
    }
  }

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_HOST_DEVICE_API T operator()(std::size_t i) const
  {
    if constexpr (::cuda::std::is_arithmetic_v<T>)
    {
      return init + step * static_cast<T>(i);
    }
#if _CCCL_HAS_NVFP16()
    else if constexpr (::cuda::std::is_same_v<T, __half>)
    {
      // All finite half values are multiples of 2^-24. A product small enough to
      // yield a finite half result after adding init is exactly representable in double.
      const double value =
        ::cuda::std::__fp_cast<double>(step) * static_cast<double>(i) + ::cuda::std::__fp_cast<double>(init);
      return ::cuda::std::__fp_cast<T>(value);
    }
#endif // _CCCL_HAS_NVFP16()
    else
    {
      return init + step * i;
    }
  }
};
} // namespace detail

template <typename DerivedPolicy, typename ForwardIterator, typename T = thrust::detail::it_value_t<ForwardIterator>>
_CCCL_HOST_DEVICE_API void sequence(
  thrust::execution_policy<DerivedPolicy>& exec,
  ForwardIterator first,
  ForwardIterator last,
  T init = T{},
  T step = detail::compute_sequence_value<T>::default_step())
{
  thrust::tabulate(
    exec, first, last, detail::compute_sequence_value<T>{::cuda::std::move(init), ::cuda::std::move(step)});
}
} // namespace system::detail::generic
THRUST_NAMESPACE_END
