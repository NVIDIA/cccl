// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3
#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/system/cuda/config.h>

#if !_CCCL_CUDA_COMPILER(NVRTC)
#  include <cub/detail/check_streams_device_is_current.cuh>
#endif // !_CCCL_CUDA_COMPILER(NVRTC)

#include <cuda/__cmath/ceil_div.h>
#include <cuda/std/__cccl/assert.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__cstring/memcpy.h> // IWYU pragma: keep

#include <nv/target>

THRUST_NAMESPACE_BEGIN

namespace cuda_cub::detail
{
struct _CCCL_VISIBILITY_HIDDEN triple_chevron
{
  using Size = size_t;
  dim3 const grid;
  dim3 const block;
  Size const shared_mem;
  bool const dependent_launch;
  cudaStream_t const stream;
  dim3 const cluster_dim;
  int const shared_memory_carveout;

  /// @param dependent_launch Launches the kernel using programmatic dependent launch if available.
  /// @param cluster_dim Launches the kernel with the given thread-block cluster dimension. A zero `x` means no cluster.
  /// @param shared_memory_carveout_ Preferred shared memory percentage (0-100), or -1 for the default behavior.
  THRUST_RUNTIME_FUNCTION triple_chevron(
    dim3 grid_,
    dim3 block_,
    Size shared_mem_            = 0,
    cudaStream_t stream_        = nullptr,
    bool dependent_launch       = false,
    dim3 cluster_dim_           = dim3{0, 0, 0},
    int shared_memory_carveout_ = -1)
      : grid(grid_)
      , block(block_)
      , shared_mem(shared_mem_)
      , dependent_launch(dependent_launch)
      , stream(stream_)
      , cluster_dim(cluster_dim_)
      , shared_memory_carveout(shared_memory_carveout_)
  {
    // A mix such as {1, 0, 0} is not launchable and surfaces a bug in the code that built `cluster_dim`.
    _CCCL_ASSERT((cluster_dim.x == 0u && cluster_dim.y == 0u && cluster_dim.z == 0u)
                   || (cluster_dim.x != 0u && cluster_dim.y != 0u && cluster_dim.z != 0u),
                 "cluster_dim must be all-zero (no cluster) or nonzero in every axis");
  }

  // cudaLaunchKernelEx requires C++11, but unfortunately <cuda_runtime.h> checks this using the __cplusplus macro,
  // which is reported wrongly for MSVC. CTK 12.3 fixed this by additionally detecting _MSV_VER. As a workaround, we
  // provide our own copy of cudaLaunchKernelEx when it is not available from the CTK.
#if _CCCL_COMPILER(MSVC) && _CCCL_CUDACC_BELOW(12, 3)
  // Copied from <cuda_runtime.h>
  template <typename... ExpTypes, typename... ActTypes>
  static cudaError_t _CCCL_HOST_API
  cudaLaunchKernelEx_MSVC_workaround(const cudaLaunchConfig_t* config, void (*kernel)(ExpTypes...), ActTypes&&... args)
  {
    return [&](ExpTypes... coercedArgs) {
      void* pArgs[] = {&coercedArgs...};
      return ::cudaLaunchKernelExC(config, (const void*) kernel, pArgs);
    }(std::forward<ActTypes>(args)...);
  }
#endif

#if !_CCCL_CUDA_COMPILER(NVRTC)
  template <class K, class... Args>
  cudaError_t _CCCL_HOST_API doit_host(K k, Args const&... args) const
  {
    if (const auto error = CubDebug(cub::detail::check_streams_device_is_current(stream)))
    {
      return error;
    }

#  if _CCCL_HAS_DYNAMIC_CLUSTER_LAUNCH()
    const bool has_cluster = cluster_dim.x != 0u;
#  else // _CCCL_HAS_DYNAMIC_CLUSTER_LAUNCH()
    // Dynamic cluster launch is disabled (_CCCL_DISABLE_DYNAMIC_CLUSTER_LAUNCH): any requested cluster fails rather
    // than silently launching without one. This includes a single-block cluster ({1, 1, 1}), whose presence still
    // affects launch/occupancy, so demoting it to a plain launch is not a safe silent default.
    if (cluster_dim.x != 0u)
    {
      return cudaErrorNotSupported;
    }
    const bool has_cluster = false;
#  endif // _CCCL_HAS_DYNAMIC_CLUSTER_LAUNCH()
    if (shared_memory_carveout < -1 || shared_memory_carveout > 100)
    {
      return cudaErrorInvalidValue;
    }

    const bool has_carveout = shared_memory_carveout != -1;

#  if !_CCCL_CTK_AT_LEAST(12, 5)
    if (has_carveout)
    {
      return cudaErrorNotSupported;
    }
#  endif

#  if _CCCL_HAS_PDL()
    const bool needs_launch_ex = dependent_launch || has_cluster || has_carveout;
#  else // _CCCL_HAS_PDL()
    const bool needs_launch_ex = has_cluster || has_carveout;
#  endif // _CCCL_HAS_PDL()
    if (needs_launch_ex)
    {
      // PDL, cluster dimension, and preferred shared memory carveout.
      cudaLaunchAttribute attribute[3];
      int num_attrs = 0;
#  if _CCCL_HAS_PDL()
      if (dependent_launch)
      {
        attribute[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
      }
#  endif // _CCCL_HAS_PDL()
#  if _CCCL_HAS_DYNAMIC_CLUSTER_LAUNCH()
      if (has_cluster)
      {
        attribute[num_attrs].id               = cudaLaunchAttributeClusterDimension;
        attribute[num_attrs].val.clusterDim.x = cluster_dim.x;
        attribute[num_attrs].val.clusterDim.y = cluster_dim.y;
        attribute[num_attrs].val.clusterDim.z = cluster_dim.z;
        ++num_attrs;
      }
#  endif // _CCCL_HAS_DYNAMIC_CLUSTER_LAUNCH()

#  if _CCCL_CTK_AT_LEAST(12, 5)
      if (has_carveout)
      {
        attribute[num_attrs].id                    = cudaLaunchAttributePreferredSharedMemoryCarveout;
        attribute[num_attrs].val.sharedMemCarveout = static_cast<unsigned int>(shared_memory_carveout);
        ++num_attrs;
      }
#  endif

      cudaLaunchConfig_t config{};
      config.gridDim          = grid;
      config.blockDim         = block;
      config.dynamicSmemBytes = shared_mem;
      config.stream           = stream;
      config.attrs            = attribute;
      config.numAttrs         = num_attrs;
#  if _CCCL_COMPILER(MSVC) && _CCCL_CUDACC_BELOW(12, 3)
      const auto status = cudaLaunchKernelEx_MSVC_workaround(&config, k, args...);
#  else
      const auto status = cudaLaunchKernelEx(&config, k, args...);
#  endif
      if (has_carveout && status != cudaSuccess)
      {
        return status;
      }
    }
    else
    {
      k<<<grid, block, shared_mem, stream>>>(args...);
    }
    return cudaPeekAtLastError();
  }
#endif // !_CCCL_CUDA_COMPILER(NVRTC)

  template <class T>
  size_t _CCCL_DEVICE_API align_up(size_t offset) const
  {
    return ::cuda::ceil_div(offset, alignof(T)) * alignof(T);
  }

  size_t _CCCL_DEVICE_API argument_pack_size(size_t size) const
  {
    return size;
  }

  template <class... Args>
  size_t _CCCL_DEVICE_API argument_pack_size(size_t size, Args const&...) const
  {
    // TODO(bgruber): replace by fold over comma in C++17 (make sure order of evaluation is left to right!)
    [[maybe_unused]] const int dummy[] = {(size = align_up<Args>(size) + sizeof(Args), 0)...};
    return size;
  }

  template <class Arg>
  void _CCCL_DEVICE_API copy_arg(char* buffer, size_t& offset, const Arg& arg) const
  {
    // TODO(bgruber): we should make sure that we can actually byte-wise copy Arg, but this fails with some tests
    // static_assert(::cuda::std::is_trivially_copyable<Arg>::value);
    offset = align_up<Arg>(offset);
    ::memcpy(buffer + offset, static_cast<const void*>(&arg), sizeof(arg));
    offset += sizeof(Arg);
  }

  _CCCL_DEVICE_API void fill_arguments(char*, size_t) const {}

  template <class... Args>
  _CCCL_DEVICE_API void fill_arguments(char* buffer, size_t offset, Args const&... args) const
  {
    // TODO(bgruber): replace by fold over comma in C++17 (make sure order of evaluation is left to right!)
    [[maybe_unused]] const int dummy[] = {(copy_arg(buffer, offset, args), 0)...};
  }

#ifdef THRUST_RDC_ENABLED
  template <class K, class... Args>
  cudaError_t _CCCL_DEVICE_API doit_device(K k, Args const&... args) const
  {
    // Device-side launch (cudaLaunchDevice) cannot honor thread-block clusters or shared memory carveout preferences.
    if (cluster_dim.x != 0u || shared_memory_carveout != -1)
    {
      return cudaErrorNotSupported;
    }
    const size_t size  = argument_pack_size(0, args...);
    void* param_buffer = cudaGetParameterBuffer(64, size);
    fill_arguments(static_cast<char*>(param_buffer), 0, args...);
    return launch_device(k, param_buffer);
  }

  template <class K>
  cudaError_t _CCCL_DEVICE_API launch_device(K k, void* buffer) const
  {
    return cudaLaunchDevice((void*) k, buffer, dim3(grid), dim3(block), shared_mem, stream);
  }
#else
  template <class K, class... Args>
  cudaError_t _CCCL_DEVICE_API doit_device(K, Args const&...) const
  {
    return cudaErrorNotSupported;
  }
#endif

  _CCCL_EXEC_CHECK_DISABLE
  template <class K, class... Args>
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE cudaError_t doit(K k, Args const&... args) const
  {
    NV_IF_TARGET(NV_IS_HOST, (return doit_host(k, args...);), (return doit_device(k, args...);));
  }

}; // struct triple_chevron
} // namespace cuda_cub::detail

THRUST_NAMESPACE_END
