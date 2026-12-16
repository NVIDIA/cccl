// SPDX-FileCopyrightText: Copyright (c) 2016, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION()

#  include <thrust/system/cuda/config.h>

#  include <cub/device/device_adjacent_difference.cuh>
#  include <cub/device/dispatch/dispatch_adjacent_difference.cuh>
#  include <cub/device/dispatch/dispatch_common.cuh>

#  include <thrust/detail/execution_policy.h>
#  include <thrust/detail/temporary_array.h>
#  include <thrust/iterator/iterator_traits.h>
#  include <thrust/system/cuda/detail/cdp_dispatch.h>
#  include <thrust/system/cuda/detail/dispatch.h>
#  include <thrust/system/cuda/detail/execution_policy.h>
#  include <thrust/system/cuda/detail/util.h>
#  include <thrust/type_traits/unwrap_contiguous_iterator.h>

#  include <cuda/__memory/check_address.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__functional/operations.h>
#  include <cuda/std/__iterator/distance.h>
#  include <cuda/std/__type_traits/is_pointer.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>

THRUST_NAMESPACE_BEGIN

template <typename DerivedPolicy, typename InputIterator, typename OutputIterator, typename BinaryFunction>
_CCCL_HOST_DEVICE_API OutputIterator adjacent_difference( // NOLINT(readability-redundant-declaration)
  const thrust::detail::execution_policy_base<DerivedPolicy>& exec,
  InputIterator first,
  InputIterator last,
  OutputIterator result,
  BinaryFunction binary_op);

namespace cuda_cub
{
namespace __adjacent_difference
{
template <class InputIt, class OutputIt, class BinaryOp>
cudaError_t THRUST_RUNTIME_FUNCTION doit_step(
  void* d_temp_storage,
  size_t& temp_storage_bytes,
  InputIt first,
  OutputIt result,
  BinaryOp binary_op,
  std::size_t num_items,
  cudaStream_t stream)
{
  if (num_items == 0)
  {
    return cudaSuccess;
  }

  using InputValueT                    = thrust::detail::it_value_t<InputIt>;
  using OutputValueT                   = thrust::detail::it_value_t<OutputIt>;
  constexpr bool can_compare_iterators = ::cuda::std::is_pointer_v<InputIt> && ::cuda::std::is_pointer_v<OutputIt>
                                      && ::cuda::std::is_same_v<InputValueT, OutputValueT>;

  if constexpr (can_compare_iterators)
  {
    cudaError_t status;
    // cub::DeviceAdjacentDifference only allows in-place (first and result iterator equal) or non-overlapping use cases
    if (first == result)
    {
      // in-place
      THRUST_INDEX_TYPE_DISPATCH(
        status,
        cub::DeviceAdjacentDifference::SubtractLeft,
        num_items,
        (d_temp_storage, temp_storage_bytes, result, num_items_fixed, binary_op, stream));
    }
    else
    {
      _CCCL_ASSERT(!::cuda::__are_ptrs_overlapping(first, result, num_items), "Ranges must not overlap");
      THRUST_INDEX_TYPE_DISPATCH(
        status,
        cub::DeviceAdjacentDifference::SubtractLeftCopy,
        num_items,
        (d_temp_storage, temp_storage_bytes, first, result, num_items_fixed, binary_op, stream));
    }
    return status;
  }
  else
  {
    // when we cannot compare the iterators, we have to assume they could alias
    // TODO(bgruber): expose a cub::DeviceAdjacentDifference::SubtractLeft with two different iterators
    cudaError_t status;
    THRUST_INDEX_TYPE_DISPATCH(
      status,
      (cub::detail::adjacent_difference::dispatch<cub::MayAlias::Yes, cub::ReadOption::Left>),
      num_items,
      (d_temp_storage, temp_storage_bytes, first, result, num_items_fixed, binary_op, stream));
    return status;
  }
}

template <typename Derived, typename InputIt, typename OutputIt, typename BinaryOp>
OutputIt THRUST_RUNTIME_FUNCTION
adjacent_difference(execution_policy<Derived>& policy, InputIt first, InputIt last, OutputIt result, BinaryOp binary_op)
{
  const auto num_items     = static_cast<std::size_t>(::cuda::std::distance(first, last));
  std::size_t storage_size = 0;
  cudaStream_t stream      = cuda_cub::stream(policy);

  const auto first_unwrap  = thrust::try_unwrap_contiguous_iterator(first);
  const auto result_unwrap = thrust::try_unwrap_contiguous_iterator(result);

  cudaError_t status = doit_step(nullptr, storage_size, first_unwrap, result_unwrap, binary_op, num_items, stream);
  cuda_cub::throw_on_error(status, "adjacent_difference failed on 1st step");

  // Allocate temporary storage.
  thrust::detail::temporary_array<std::uint8_t, Derived> tmp(policy, storage_size);

  status = doit_step(
    static_cast<void*>(tmp.data().get()), storage_size, first_unwrap, result_unwrap, binary_op, num_items, stream);
  cuda_cub::throw_on_error(status, "adjacent_difference failed on 2nd step");

  status = cuda_cub::synchronize_optional(policy);
  cuda_cub::throw_on_error(status, "adjacent_difference failed to synchronize");

  return result + num_items;
}
} // namespace __adjacent_difference

//-------------------------
// Thrust API entry points
//-------------------------

_CCCL_EXEC_CHECK_DISABLE
template <class Derived, class InputIt, class OutputIt, class BinaryOp>
OutputIt _CCCL_HOST_DEVICE_API
adjacent_difference(execution_policy<Derived>& policy, InputIt first, InputIt last, OutputIt result, BinaryOp binary_op)
{
  THRUST_CDP_DISPATCH(
    (result = __adjacent_difference::adjacent_difference(policy, first, last, result, binary_op);),
    (result = thrust::adjacent_difference(cvt_to_seq(derived_cast(policy)), first, last, result, binary_op);));
  return result;
}

template <class Derived, class InputIt, class OutputIt>
OutputIt _CCCL_HOST_DEVICE_API
adjacent_difference(execution_policy<Derived>& policy, InputIt first, InputIt last, OutputIt result)
{
  using input_type = thrust::detail::it_value_t<InputIt>;
  return cuda_cub::adjacent_difference(policy, first, last, result, ::cuda::std::minus<input_type>());
}
} // namespace cuda_cub
THRUST_NAMESPACE_END

//
#  include <thrust/adjacent_difference.h> // IWYU pragma: keep
#  include <thrust/memory.h> // IWYU pragma: keep
#endif // _CCCL_CUDA_COMPILATION()
