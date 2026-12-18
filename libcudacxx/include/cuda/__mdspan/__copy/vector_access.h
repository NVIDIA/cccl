//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___MDSPAN___COPY_VECTOR_ACCESS_H
#define _CUDA___MDSPAN___COPY_VECTOR_ACCESS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if !_CCCL_CUDA_COMPILER(NVRTC)
#  include <cuda/__driver/driver_api.h>
#  include <cuda/__memory/__vectorized_storage.h>
#  include <cuda/devices>
#endif // !_CCCL_CUDA_COMPILER(NVRTC)

#include <cuda/std/__cstddef/types.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

#if !_CCCL_CUDA_COMPILER(NVRTC)

//! @brief Query the maximum vector access width supported by the current GPU architecture.
//!
//! @return Maximum vector width in bytes (32 for SM >= 10.0 with CTK >= 13.0, 16 otherwise)
[[nodiscard]] _CCCL_HOST_API inline ::cuda::std::size_t __max_gpu_arch_vector_size()
{
#  if _CCCL_CTK_AT_LEAST(13, 0)
  const auto __dev_id = ::cuda::__driver::__cudevice_to_ordinal(::cuda::__driver::__ctxGetDevice());
  const auto __dev    = ::cuda::devices[__dev_id];
  const auto __major  = __dev.attribute<::cudaDevAttrComputeCapabilityMajor>();
  return (__major >= 10) ? 32 : __max_vector_size_pre_sm100;
#  else // ^^^ _CCCL_CTK_AT_LEAST(13, 0) ^^^ / vvv _CCCL_CTK_BELOW(13, 0) vvv
  return __max_vector_size_pre_sm100;
#  endif // _CCCL_CTK_BELOW(13, 0)
}

#endif // !_CCCL_CUDA_COMPILER(NVRTC)

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___MDSPAN___COPY_VECTOR_ACCESS_H
