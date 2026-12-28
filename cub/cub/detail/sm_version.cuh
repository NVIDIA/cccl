// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

//! \file
//! Query the SM version (compute capability) of a device.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/current_device.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/per_device_attribute_cache.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_namespace.cuh>

#include <nv/target>

#if !_CCCL_CUDA_COMPILER(NVRTC)

CUB_NAMESPACE_BEGIN

struct SmVersionCacheTag
{};

/**
 * \brief Retrieves the SM version (i.e. compute capability) of \p device (major * 100 + minor * 10)
 */
CUB_RUNTIME_FUNCTION inline cudaError_t SmVersionUncached(int& sm_version, int device = _CUB::CurrentDevice())
{
  cudaError_t error = cudaSuccess;
  do
  {
    int major = 0;
    int minor = 0;
    error     = CubDebug(::cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (cudaSuccess != error)
    {
      break;
    }

    error = CubDebug(::cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    if (cudaSuccess != error)
    {
      break;
    }
    sm_version = (major * 100) + (minor * 10);
  } while (false);

  return error;
}

/**
 * \brief Retrieves the SM version (i.e. compute capability) of \p device (major * 100 + minor * 10).
 *
 * \note This function may cache the result internally.
 * \note This function is thread safe.
 */
CUB_RUNTIME_FUNCTION inline cudaError_t SmVersion(int& sm_version, int device = _CUB::CurrentDevice())
{
  cudaError_t result = cudaErrorUnknown;
#  if _CCCL_HOSTED()
  NV_IF_ELSE_TARGET(NV_IS_HOST,
                    ({
                      auto const payload = _CUB::GetPerDeviceAttributeCache<SmVersionCacheTag>()(
                        // If this call fails, then we get the error code back in the payload, which we check with
                        // `CubDebug` below.
                        [=](int& pv) {
                          return _CUB::SmVersionUncached(pv, device);
                        },
                        device);

                      if (!CubDebug(payload.error))
                      {
                        sm_version = payload.attribute;
                      };

                      result = payload.error;
                    }),
                    (result = _CUB::SmVersionUncached(sm_version, device);));
#  else // ^^^ _CCCL_HOSTED() ^^^ / vvv !_CCCL_HOSTED() vvv
  result = _CUB::SmVersionUncached(sm_version, device);
#  endif // !_CCCL_HOSTED()

  return result;
}

CUB_NAMESPACE_END

#endif // !_CCCL_CUDA_COMPILER(NVRTC)
