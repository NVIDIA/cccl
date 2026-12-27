// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

//! \file
//! Query and switch the current CUDA device.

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

#if !_CCCL_CUDA_COMPILER(NVRTC)

CUB_NAMESPACE_BEGIN

/**
 * \brief Returns the current device or -1 if an error occurred.
 */
CUB_RUNTIME_FUNCTION inline int CurrentDevice()
{
  int device = -1;
  if (CubDebug(::cudaGetDevice(&device)))
  {
    return -1;
  }
  return device;
}

#  ifndef _CCCL_DOXYGEN_INVOKED // Do not document

//! @brief RAII helper which saves the current device and switches to the specified device on construction and switches
//! to the saved device on destruction.
class [[maybe_unused]] SwitchDevice
{
  int target_device_;
  int original_device_;

public:
  //! @brief Queries the current device and if that is different than @p target_device sets the current device to
  //! @p target_device
  _CCCL_HOST_API SwitchDevice(const int target_device)
      : target_device_(target_device)
      , original_device_(target_device)
  {
    static_cast<void>(CubDebug(::cudaGetDevice(&original_device_)));
    if (original_device_ != target_device_)
    {
      static_cast<void>(CubDebug(::cudaSetDevice(target_device_)));
    }
  }

  //! @brief If the @p original_device was not equal to @p target_device sets the current device back to
  //! @p original_device
  _CCCL_HOST_API ~SwitchDevice()
  {
    if (original_device_ != target_device_)
    {
      static_cast<void>(CubDebug(::cudaSetDevice(original_device_)));
    }
  }
};

#  endif // _CCCL_DOXYGEN_INVOKED

CUB_NAMESPACE_END

#endif // !_CCCL_CUDA_COMPILER(NVRTC)
