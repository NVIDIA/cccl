// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

//! \file
//! Number of CUDA devices.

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

#include <nv/target>

#if !_CCCL_CUDA_COMPILER(NVRTC)

CUB_NAMESPACE_BEGIN

namespace detail
{
// TODO(bgruber): remove in CCCL 4.0
CUB_RUNTIME_FUNCTION inline int device_count_uncached()
{
  int count = -1;
  if (CubDebug(::cudaGetDeviceCount(&count)))
  {
    // CUDA makes no guarantees about the state of the output parameter if
    // `cudaGetDeviceCount` fails; in practice, they don't, but out of
    // paranoia we'll reset `count` to `-1`.
    count = -1;
  }
  return count;
}

// TODO(bgruber): remove in CCCL 4.0
_CCCL_HOST_API inline int device_count_cached_value()
{
  static const int count = _CUB::detail::device_count_uncached();
  return count;
}

// TODO(bgruber): remove in CCCL 4.0
CUB_RUNTIME_FUNCTION inline int device_count()
{
  int result = -1;

  NV_IF_ELSE_TARGET(NV_IS_HOST, ({ result = _CUB::detail::device_count_cached_value(); }), ({
                      result = _CUB::detail::device_count_uncached();
                    }));

  return result;
}
} // namespace detail

// TODO(bgruber): remove in CCCL 4.0
/**
 * \brief Returns the number of CUDA devices available or -1 if an error
 *        occurred.
 * Deprecated [Since 3.5]
 */
CCCL_DEPRECATED_BECAUSE("Use cuda::devices.size() instead") CUB_RUNTIME_FUNCTION inline int DeviceCountUncached()
{
  return _CUB::detail::device_count_uncached();
}

// TODO(bgruber): remove in CCCL 4.0
// Host code. This is a separate function to avoid defining a local static in a host/device function.
CCCL_DEPRECATED_BECAUSE("Use cuda::devices.size() instead") _CCCL_HOST_API inline int DeviceCountCachedValue()
{
  return _CUB::detail::device_count_cached_value();
}

// TODO(bgruber): remove in CCCL 4.0
/**
 * \brief Returns the number of CUDA devices available.
 *
 * \note This function may cache the result internally.
 *
 * \note This function is thread safe.
 *
 * Deprecated [Since 3.5]
 */
CCCL_DEPRECATED_BECAUSE("Use cuda::devices.size() instead") CUB_RUNTIME_FUNCTION inline int DeviceCount()
{
  return _CUB::detail::device_count();
}

CUB_NAMESPACE_END

#endif // !_CCCL_CUDA_COMPILER(NVRTC)
