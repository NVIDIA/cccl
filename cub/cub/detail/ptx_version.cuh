// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

//! \file
//! Query the PTX version (the virtual architecture of the code that runs on a device).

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
#include <cub/util_macro.cuh> // suppresses kernel visibility warnings
#include <cub/util_namespace.cuh>

#include <cuda/__device/compute_capability.h>
#include <cuda/std/__algorithm/find.h>

#include <nv/target>

CUB_NAMESPACE_BEGIN

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document

namespace detail
{
/**
 * \brief Empty kernel for querying PTX manifest metadata (e.g., version) for the current device
 */
template <typename T>
_CCCL_KERNEL_ATTRIBUTES void EmptyKernel()
{}
} // namespace detail

#endif // _CCCL_DOXYGEN_INVOKED

#if !_CCCL_CUDA_COMPILER(NVRTC)

/**
 * \brief Retrieves the PTX version that will be used on the current device (major * 100 + minor * 10).
 */
template <class T = void>
CUB_RUNTIME_FUNCTION cudaError_t PtxVersionUncached(int& ptx_version)
{
  // Instantiate `EmptyKernel<void>` in both host and device code to ensure
  // it can be called.
  [[maybe_unused]] const auto empty_kernel = detail::EmptyKernel<T>;

  cudaError_t result = cudaSuccess; // NOLINT(misc-const-correctness)
  NV_IF_ELSE_TARGET(NV_IS_HOST,
                    ({
                      cudaFuncAttributes empty_kernel_attrs{};
                      result      = CubDebug(cudaFuncGetAttributes(&empty_kernel_attrs, (const void*) empty_kernel));
                      ptx_version = empty_kernel_attrs.ptxVersion * 10;
                    }),
                    ({ ptx_version = ::cuda::device::current_compute_capability().get() * 10; }));
  return result;
}

/**
 * \brief Retrieves the PTX version that will be used on \p device (major * 100 + minor * 10).
 */
template <class T = void>
_CCCL_HOST_API cudaError_t PtxVersionUncached(int& ptx_version, int device)
{
  const SwitchDevice sd(device);
  return _CUB::PtxVersionUncached<T>(ptx_version);
}

struct PtxVersionCacheTag
{};

#  if _CCCL_HOSTED()
/**
 * \brief Retrieves the PTX virtual architecture that will be used on \p device (major * 100 + minor * 10). If
 * __CUDA_ARCH_LIST__ is defined, this value is one of __CUDA_ARCH_LIST__.
 *
 * \note This function may cache the result internally.
 * \note This function is thread safe.
 */
template <class T = void>
_CCCL_HOST_API cudaError_t PtxVersion(int& ptx_version, int device)
{
  // Note: the ChainedPolicy pruning (i.e., invoke_static) requites that there's an exact match between one of the
  // architectures in __CUDA_ARCH__ and the runtime queried ptx version.
  auto const payload = _CUB::GetPerDeviceAttributeCache<PtxVersionCacheTag>()(
    // If this call fails, then we get the error code back in the payload, which we check with `CubDebug` below.
    [=](int& pv) {
      return _CUB::PtxVersionUncached<T>(pv, device);
    },
    device);

  if (!CubDebug(payload.error))
  {
    ptx_version = payload.attribute;
  }

  return payload.error;
}
#  endif // _CCCL_HOSTED()

/**
 * \brief Retrieves the PTX virtual architecture that will be used on the current device (major * 100 + minor * 10).
 *
 * \note This function may cache the result internally.
 * \note This function is thread safe.
 */
template <class T = void>
CUB_RUNTIME_FUNCTION cudaError_t PtxVersion(int& ptx_version)
{
  // Note: the ChainedPolicy pruning (i.e., invoke_static) requites that there's an exact match between one of the
  // architectures in __CUDA_ARCH__ and the runtime queried ptx version.
  cudaError_t result = cudaErrorUnknown;
#  if _CCCL_HOSTED()
  NV_IF_ELSE_TARGET(NV_IS_HOST,
                    (result = _CUB::PtxVersion<T>(ptx_version, _CUB::CurrentDevice());),
                    (result = _CUB::PtxVersionUncached<T>(ptx_version);));
#  else // ^^^ _CCCL_HOSTED() ^^^ / vvv !_CCCL_HOSTED() vvv
  result = _CUB::PtxVersionUncached<T>(ptx_version);
#  endif // !_CCCL_HOSTED()
  return result;
}

namespace detail
{
//! @brief Retrieves the GPU architecture of the PTX or SASS that will be used on the current device.
template <class T = void>
CUB_RUNTIME_FUNCTION cudaError_t ptx_compute_cap(::cuda::compute_capability& cc)
{
  // When compiling with nvc++ in CUDA mode, we always use the minimum cc tuning for all architectures, because we don't
  // implement nvc++-compatible arch dispatch on device.
#  if _CCCL_CUDA_COMPILER(NVHPC)
  cc = ::cuda::compute_capability{NV_TARGET_MINIMUM_SM_INTEGER};
#  else // ^^^ _CCCL_CUDA_COMPILER(NVHPC) ^^^ / vvv !_CCCL_CUDA_COMPILER(NVHPC) vvv
  int ptx_version = 0;
  if (const auto error = _CUB::PtxVersion<T>(ptx_version))
  {
    return error;
  }
  cc = ::cuda::compute_capability{ptx_version / 10};
#  endif // ^^^ !_CCCL_CUDA_COMPILER(NVHPC) ^^^

#  if _CCCL_CUDA_COMPILATION()
  // PtxVersion() (via cudaFuncGetAttributes() and .ptxVersion) can report a virtual architecture that does not
  // correspond to any architecture in __CUDA_ARCH_LIST__. This can happen if a user compiles with -rdc=true and links
  // against a TU that is compiled for a lower architecture than the current TU. See
  // https://github.com/NVIDIA/cccl/issues/11403 for details.
  const auto& target_ccs = ::cuda::__target_compute_capabilities();
  _CCCL_VERIFY(::cuda::std::find(target_ccs.begin(), target_ccs.end(), cc) != target_ccs.end(),
               "The compute capability must be one of __CUDA_ARCH_LIST__/NV_TARGET_SM_INTEGER_LIST");
#  endif // _CCCL_CUDA_COMPILATION()

  return cudaSuccess;
}
} // namespace detail

#endif // !_CCCL_CUDA_COMPILER(NVRTC)

CUB_NAMESPACE_END
