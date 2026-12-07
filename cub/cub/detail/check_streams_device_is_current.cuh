// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

//! \file
//! Check that a stream belongs to the current CUDA device.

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
#include <cub/util_debug.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/std/__cccl/assert.h>

#include <nv/target>

#if !_CCCL_COMPILER(NVRTC)

CUB_NAMESPACE_BEGIN

namespace detail
{
//! @brief Checks that @p stream belongs to the current CUDA device. CUB queries properties of the current device (e.g.
//! the PTX version) but launches on @p stream, so both must refer to the same device.
//!
//! On a mismatch, this function asserts and, if assertions do not abort, returns `cudaErrorInvalidDevice`. The check
//! only exists in host code, with `CCCL_ENABLE_ASSERTIONS` and CUDA 12.8+ (`cudaStreamGetDevice`), and can be disabled
//! by defining `CCCL_DISABLE_STREAM_DEVICE_CHECK`. Otherwise, this function returns `cudaSuccess`.
CUB_RUNTIME_FUNCTION inline cudaError_t check_streams_device_is_current([[maybe_unused]] cudaStream_t stream) noexcept
{
#  if defined(CCCL_ENABLE_ASSERTIONS) && !defined(CCCL_DISABLE_STREAM_DEVICE_CHECK) && _CCCL_CTK_AT_LEAST(12, 8)
  NV_IF_TARGET(NV_IS_HOST, ({
                 int stream_device = -1;
                 if (const auto error = CubDebug(cudaStreamGetDevice(stream, &stream_device)))
                 {
                   return error;
                 }

                 int current_device = -1;
                 if (const auto error = CubDebug(cudaGetDevice(&current_device)))
                 {
                   return error;
                 }

                 // Many users ignore CUB's return codes, so hard assert to make sure that they notice.
                 _CCCL_ASSERT(stream_device == current_device, "CUB stream must belong to the current CUDA device");
                 if (stream_device != current_device)
                 {
                   return cudaErrorInvalidDevice;
                 }
               }))
#  endif // defined(CCCL_ENABLE_ASSERTIONS) && !defined(CCCL_DISABLE_STREAM_DEVICE_CHECK) && _CCCL_CTK_AT_LEAST(12, 8)

  return cudaSuccess;
}
} // namespace detail

CUB_NAMESPACE_END

#endif // !_CCCL_COMPILER(NVRTC)
