// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/cc_dispatch.cuh>
#include <cub/detail/check_streams_device_is_current.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/logging.cuh>
#include <cub/detail/ptx_version.cuh>
#include <cub/detail/sync_stream.cuh>
#include <cub/device/dispatch/kernels/kernel_for_each.cuh>
#include <cub/device/dispatch/tuning/tuning_for.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__device/compute_capability.h>

#include <nv/target>

CUB_NAMESPACE_BEGIN

namespace detail::for_each
{
template <typename PolicySelector, typename OffsetT, typename OpT>
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t
invoke_dynamic_block_size(OffsetT num_items, OpT op, cudaStream_t stream, ForPolicy active_policy)
{
  int threads_per_block = 256; // NOLINT(misc-const-correctness)
  auto kernel           = detail::for_each::dynamic_kernel<PolicySelector, OffsetT, OpT>;
  NV_IF_TARGET(NV_IS_HOST, ({
                 int _{};
                 if (const auto error = CubDebug(cudaOccupancyMaxPotentialBlockSize(&_, &threads_per_block, kernel)))
                 {
                   return error;
                 }
               }));

  const auto tile_size = static_cast<OffsetT>(threads_per_block * active_policy.items_per_thread);
  const auto num_tiles = ::cuda::ceil_div(num_items, tile_size);

  _CUB_LOG_KERNEL_LAUNCH(
    "detail::for_each::dynamic_kernel",
    static_cast<int>(num_tiles),
    1,
    1,
    static_cast<int>(threads_per_block),
    0,
    stream,
    "");

  if (const auto error = CubDebug(
        detail::TripleChevronFactory{}(
          static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(threads_per_block), 0, stream)
          .doit(kernel, num_items, op)))
  {
    return error;
  }

  if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
  {
    return error;
  }

  return cudaSuccess;
}

template <class PolicySelector, class OffsetT, class OpT>
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t
invoke_static_block_size(OffsetT num_items, OpT op, cudaStream_t stream, ForPolicy active_policy)
{
  const int threads_per_block = active_policy.threads_per_block;
  const int items_per_thread  = active_policy.items_per_thread;
  const auto tile_size        = static_cast<OffsetT>(threads_per_block) * static_cast<OffsetT>(items_per_thread);
  const auto num_tiles        = ::cuda::ceil_div(num_items, tile_size);

  _CUB_LOG_KERNEL_LAUNCH(
    "detail::for_each::static_kernel",
    static_cast<int>(num_tiles),
    1,
    1,
    static_cast<int>(threads_per_block),
    0,
    stream,
    "");

  if (const auto error = CubDebug(
        detail::TripleChevronFactory{}(
          static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(threads_per_block), 0, stream)
          .doit(detail::for_each::static_kernel<PolicySelector, OffsetT, OpT>, num_items, op)))
  {
    return error;
  }

  if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
  {
    return error;
  }

  return cudaSuccess;
}

// The dispatch layer is in the detail namespace until we figure out tuning API
template <class OffsetT, class OpT, class PolicySelector = policy_selector>
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t
dispatch(OffsetT num_items, OpT op, cudaStream_t stream, PolicySelector policy_selector = {})
{
  if (const auto error = CubDebug(detail::check_streams_device_is_current(stream)))
  {
    return error;
  }

  if (num_items == 0)
  {
    return cudaSuccess;
  }

  ::cuda::compute_capability cc{};
  if (const auto error = CubDebug(_CUB::detail::ptx_compute_cap(cc)))
  {
    return error;
  }

  return _CUB::detail::dispatch_compute_cap(policy_selector, cc, [&](auto policy_getter) {
    constexpr ForPolicy active_policy = policy_getter();

    _CUB::detail::log_dispatch("DeviceFor", cc, active_policy);

    if constexpr (active_policy.threads_per_block > 0)
    {
      return _CUB::detail::for_each::invoke_static_block_size<PolicySelector>(num_items, op, stream, active_policy);
    }
    else
    {
      return _CUB::detail::for_each::invoke_dynamic_block_size<PolicySelector>(num_items, op, stream, active_policy);
    }
  });
}
} // namespace detail::for_each

CUB_NAMESPACE_END
