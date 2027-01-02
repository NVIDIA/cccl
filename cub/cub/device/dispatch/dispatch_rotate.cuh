// SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/logging.cuh>
#include <cub/detail/sync_stream.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_macro.cuh> // suppresses kernel visibility warnings
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::rotate
{
inline constexpr int threads_per_block = 256;

//! Reverses the @p num_items items starting at @p first in place, by swapping each item of the first half with its
//! mirrored item in the second half.
template <typename RandomAccessIteratorT>
__launch_bounds__(threads_per_block)
  _CCCL_KERNEL_ATTRIBUTES void reverse_kernel(RandomAccessIteratorT first, ::cuda::std::int64_t num_items)
{
  const ::cuda::std::int64_t num_swaps = num_items / 2;
  const ::cuda::std::int64_t stride    = ::cuda::std::int64_t{gridDim.x} * threads_per_block;
  for (::cuda::std::int64_t i = (::cuda::std::int64_t{blockIdx.x} * threads_per_block) + threadIdx.x; i < num_swaps;
       i += stride)
  {
    const auto lower       = first + i;
    const auto upper       = first + (num_items - 1 - i);
    const auto lower_value = static_cast<it_value_t<RandomAccessIteratorT>>(*lower);
    *lower                 = static_cast<it_value_t<RandomAccessIteratorT>>(*upper);
    *upper                 = lower_value;
  }
}

template <typename RandomAccessIteratorT, typename KernelLauncherFactory>
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t invoke_reverse(
  RandomAccessIteratorT first,
  ::cuda::std::int64_t num_items,
  cudaStream_t stream,
  KernelLauncherFactory& launcher_factory)
{
  const ::cuda::std::int64_t num_swaps = num_items / 2;
  if (num_swaps == 0)
  {
    return cudaSuccess;
  }

  // The kernel strides over the swaps, so the grid can be capped at the largest size supported by all devices
  constexpr ::cuda::std::int64_t max_grid_size = 0x7fffffff;
  const auto grid_size =
    static_cast<int>((::cuda::std::min) (::cuda::ceil_div(num_swaps, threads_per_block), max_grid_size));
  _CUB_LOG_KERNEL_LAUNCH("detail::rotate::reverse_kernel", grid_size, 1, 1, threads_per_block, 0, stream, "");
  if (const auto error = CubDebug(launcher_factory(grid_size, threads_per_block, 0, stream)
                                    .doit(reverse_kernel<RandomAccessIteratorT>, first, num_items)))
  {
    return error;
  }
  return CubDebug(_CUB::detail::DebugSyncStream(stream));
}

//! Rotates the items in `[d_data, d_data + num_items)` to the left in place, so the item at index @p middle becomes the
//! first item.
//!
//! This is a simple placeholder implementation: reversing both parts and then the entire sequence yields the rotated
//! sequence. It needs no temporary storage, but moves each item twice.
template <typename RandomAccessIteratorT, typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t dispatch(
  void* d_temp_storage,
  size_t& temp_storage_bytes,
  RandomAccessIteratorT d_data,
  ::cuda::std::int64_t num_items,
  ::cuda::std::int64_t middle,
  cudaStream_t stream,
  KernelLauncherFactory launcher_factory = {})
{
  if (d_temp_storage == nullptr)
  {
    temp_storage_bytes = 1;
    return cudaSuccess;
  }

  _CCCL_ASSERT(0 <= middle && middle <= num_items, "middle must be in the range [0, num_items]");
  if (middle == 0 || middle == num_items)
  {
    return cudaSuccess;
  }

  if (const auto error = _CUB::detail::rotate::invoke_reverse(d_data, middle, stream, launcher_factory))
  {
    return error;
  }
  if (const auto error =
        _CUB::detail::rotate::invoke_reverse(d_data + middle, num_items - middle, stream, launcher_factory))
  {
    return error;
  }
  return _CUB::detail::rotate::invoke_reverse(d_data, num_items, stream, launcher_factory);
}
} // namespace detail::rotate

CUB_NAMESPACE_END
