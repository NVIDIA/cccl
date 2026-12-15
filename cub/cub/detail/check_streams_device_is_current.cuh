// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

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

#include <cuda/__stream/stream_ref.h>
#include <cuda/std/__cccl/assert.h>
#include <cuda/std/__exception/cuda_error.h>
#include <cuda/std/__exception/exception_macros.h>

#include <nv/target>

#if !_CCCL_COMPILER(NVRTC)

CUB_NAMESPACE_BEGIN

namespace detail
{
//! @brief Checks that @p stream belongs to the current CUDA device. CUB queries properties of the current device (e.g.
//! the PTX version) but launches on @p stream, so both must refer to the same device. `triple_chevron::doit` (host
//! path) and the CUDA driver launcher call this before launching.
//!
//! On a mismatch, this function asserts and, if assertions do not abort, returns `cudaErrorInvalidDevice`. The check
//! only exists in host code with `CCCL_ENABLE_ASSERTIONS` and can be disabled by defining
//! `CCCL_DISABLE_STREAM_DEVICE_CHECK`. Otherwise, this function returns `cudaSuccess`. The default streams always
//! follow the current device and are accepted. Streams that are capturing a graph are not checked, because their
//! device cannot be queried.
[[nodiscard]] _CCCL_API inline ::cudaError_t
check_streams_device_is_current([[maybe_unused]] ::cudaStream_t stream) noexcept
{
#  if defined(CCCL_ENABLE_ASSERTIONS) && !defined(CCCL_DISABLE_STREAM_DEVICE_CHECK)
  NV_IF_TARGET(NV_IS_HOST, ({
                 // The default streams always follow the current device.
                 if (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread)
                 {
                   return ::cudaSuccess;
                 }

                 // Querying the device of a stream is not permitted, and invalidates the graph, while the stream is
                 // capturing.
                 ::cudaStreamCaptureStatus capture_status{};
                 if (const auto error = CubDebug(::cudaStreamIsCapturing(stream, &capture_status)))
                 {
                   return error;
                 }
                 if (capture_status != ::cudaStreamCaptureStatusNone)
                 {
                   return ::cudaSuccess;
                 }

                 int current_device = -1;
                 if (const auto error = CubDebug(::cudaGetDevice(&current_device)))
                 {
                   return error;
                 }

                 // stream_ref::device() goes through the driver API layer, which handles drivers older than the CTK.
                 int stream_device = -1;
                 _CCCL_TRY
                 {
                   stream_device = ::cuda::stream_ref{stream}.device().get();
                 }
                 _CCCL_CATCH (const ::cuda::cuda_error& e)
                 {
                   return CubDebug(static_cast<::cudaError_t>(e.status()));
                 }

                 // Many users ignore CUB's return codes, so hard assert to make sure that they notice.
                 _CCCL_ASSERT(
                   stream_device == current_device,
                   "CUB stream must belong to the current CUDA device. Define CCCL_DISABLE_STREAM_DEVICE_CHECK to "
                   "suppress this assertion.");
                 if (stream_device != current_device)
                 {
                   return ::cudaErrorInvalidDevice;
                 }
               }))
#  endif // defined(CCCL_ENABLE_ASSERTIONS) && !defined(CCCL_DISABLE_STREAM_DEVICE_CHECK)

  return ::cudaSuccess;
}
} // namespace detail

CUB_NAMESPACE_END

#endif // !_CCCL_COMPILER(NVRTC)
