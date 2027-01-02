// SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifndef CCCL_DISABLE_NVRTC_COMPATIBILITY_CHECK
#  if _CCCL_CUDA_COMPILER(NVRTC)
#    error \
      "Including <cub/device/device_rotate.cuh> is not supported when compiling with NVRTC. Include block-, warp-, or thread-level primitives instead (e.g. <cub/block/block_reduce.cuh>). You can define CCCL_DISABLE_NVRTC_COMPATIBILITY_CHECK to disable this warning."
#  endif // _CCCL_CUDA_COMPILER(NVRTC)
#endif // CCCL_DISABLE_NVRTC_COMPATIBILITY_CHECK

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/env_dispatch.cuh>
#include <cub/device/dispatch/dispatch_rotate.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__nvtx/nvtx.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__execution/env.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

//! @rst
//! DeviceRotate provides device-wide, parallel operations for rotating a sequence of items residing within
//! device-accessible memory in place.
//! @endrst
struct DeviceRotate
{
  //! @rst
  //! Overview
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //! Rotates the items in the range ``[d_data, d_data + num_items)`` to the left in place, so the item at index
  //! ``middle`` becomes the first item and the item at index ``middle - 1`` becomes the last item. The relative order
  //! of the items in ``[0, middle)`` and in ``[middle, num_items)`` is preserved. This is equivalent to
  //! ``std::rotate(d_data, d_data + middle, d_data + num_items)``. The item that was the first one before the call
  //! is at index ``num_items - middle`` afterwards.
  //!
  //! - To rotate to the right by ``n`` items, pass ``num_items - n`` as ``middle``.
  //! - The behavior is undefined unless ``0 <= middle && middle <= num_items``.
  //!
  //! .. versionadded:: 3.7.0
  //!    First appears in CUDA Toolkit 13.7.
  //!
  //! A Simple Example
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //!
  //! .. literalinclude:: ../../../cub/test/catch2_test_device_rotate_api.cu
  //!     :language: c++
  //!     :dedent:
  //!     :start-after: example-begin rotate
  //!     :end-before: example-end rotate
  //!
  //! @endrst
  //!
  //! @tparam RandomAccessIteratorT
  //!   **[deduced]** Random access iterator to the sequence to rotate. Its value type must be copyable and
  //!   assignable through the iterator's reference type.
  //!
  //! @tparam EnvT
  //!   **[deduced]** Execution environment type. Default is `cuda::std::execution::env<>`. Supports customization of
  //!   the stream via `cuda::get_stream`.
  //!
  //! @param[in] d_temp_storage
  //!   @devicestorage
  //!
  //! @param[in,out] temp_storage_bytes
  //!   Reference to size in bytes of `d_temp_storage` allocation.
  //!
  //! @param[in,out] d_data
  //!   Iterator to the beginning of the sequence to rotate.
  //!
  //! @param[in] num_items
  //!   Number of items in the sequence.
  //!
  //! @param[in] middle
  //!   Index of the item that becomes the first item of the rotated sequence. Must be in the range `[0, num_items]`.
  //!
  //! @param[in] env
  //!   @rst
  //!   **[optional]** Execution environment. Default is ``cuda::std::execution::env{}``.
  //!   @endrst
  template <typename RandomAccessIteratorT, typename EnvT = ::cuda::std::execution::env<>>
  CUB_RUNTIME_FUNCTION static cudaError_t Rotate(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    RandomAccessIteratorT d_data,
    ::cuda::std::int64_t num_items,
    ::cuda::std::int64_t middle,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE_IF(d_temp_storage, "cub::DeviceRotate::Rotate");
    return _CUB::detail::dispatch_with_env(
      d_temp_storage, temp_storage_bytes, env, [&](auto, void* storage, size_t& bytes, cudaStream_t stream) {
        return _CUB::detail::rotate::dispatch(storage, bytes, d_data, num_items, middle, stream);
      });
  }

  //! @rst
  //! Overview
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //! Rotates the items in the range ``[d_data, d_data + num_items)`` to the left in place, so the item at index
  //! ``middle`` becomes the first item and the item at index ``middle - 1`` becomes the last item. The relative order
  //! of the items in ``[0, middle)`` and in ``[middle, num_items)`` is preserved. This is equivalent to
  //! ``std::rotate(d_data, d_data + middle, d_data + num_items)``. The item that was the first one before the call
  //! is at index ``num_items - middle`` afterwards.
  //!
  //! - To rotate to the right by ``n`` items, pass ``num_items - n`` as ``middle``.
  //! - The behavior is undefined unless ``0 <= middle && middle <= num_items``.
  //!
  //! .. versionadded:: 3.7.0
  //!    First appears in CUDA Toolkit 13.7.
  //!
  //! This is an environment-based API that allows customization of:
  //!
  //! - Stream: Query via ``cuda::get_stream``
  //! - Memory resource: Query via ``cuda::mr::get_memory_resource``
  //!
  //! Snippet
  //!
  //! .. literalinclude:: ../../../cub/test/catch2_test_device_rotate_env_api.cu
  //!     :language: c++
  //!     :dedent:
  //!     :start-after: example-begin rotate-env
  //!     :end-before: example-end rotate-env
  //!
  //! @endrst
  //!
  //! @tparam RandomAccessIteratorT
  //!   **[deduced]** Random access iterator to the sequence to rotate. Its value type must be copyable and
  //!   assignable through the iterator's reference type.
  //!
  //! @tparam EnvT
  //!   **[deduced]** Environment type (e.g., `cuda::std::execution::env<...>`)
  //!
  //! @param[in,out] d_data
  //!   Iterator to the beginning of the sequence to rotate.
  //!
  //! @param[in] num_items
  //!   Number of items in the sequence.
  //!
  //! @param[in] middle
  //!   Index of the item that becomes the first item of the rotated sequence. Must be in the range `[0, num_items]`.
  //!
  //! @param[in] env
  //!   @rst
  //!   **[optional]** Execution environment. Default is ``cuda::std::execution::env{}``.
  //!   @endrst
  template <typename RandomAccessIteratorT, typename EnvT = ::cuda::std::execution::env<>>
  [[nodiscard]] CUB_RUNTIME_FUNCTION static cudaError_t Rotate(
    RandomAccessIteratorT d_data, ::cuda::std::int64_t num_items, ::cuda::std::int64_t middle, const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE("cub::DeviceRotate::Rotate");
    return _CUB::detail::dispatch_with_env(
      env, [&](auto, void* d_temp_storage, size_t& temp_storage_bytes, cudaStream_t stream) {
        return _CUB::detail::rotate::dispatch(d_temp_storage, temp_storage_bytes, d_data, num_items, middle, stream);
      });
  }
};

CUB_NAMESPACE_END
