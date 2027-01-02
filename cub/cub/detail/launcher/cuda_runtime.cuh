// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if !_CCCL_CUDA_COMPILER(NVRTC)
#  include <cub/detail/check_streams_device_is_current.cuh>
#endif // !_CCCL_CUDA_COMPILER(NVRTC)
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/max_sm_occupancy.cuh>
#include <cub/detail/policy_wrapper.cuh>
#include <cub/detail/ptx_version.cuh>
#include <cub/detail/sm_version.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__cccl/assert.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__cstring/memcpy.h> // IWYU pragma: keep

#include <nv/target>

// By default, CUB uses `cub::detail::TripleChevronFactory` to access the CUDA runtime.
// The `CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY` indirection is used to override the default kernel launcher factory
// in CUB tests. This allows us to:
//   1. retrieve kernel pointers on the usage side of the API, and
//   2. validate use of specified CUDA stream by accelerated algorithms.
#ifndef CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY
#  define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY cub::detail::TripleChevronFactory
#endif

CUB_NAMESPACE_BEGIN

namespace experimental
{
class DeviceDescription;
} // namespace experimental

namespace detail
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

  /// @param dependent_launch Launches the kernel using programmatic dependent launch if available.
  /// @param cluster_dim Launches the kernel with the given thread-block cluster dimension. A zero `x` means no cluster.
  CUB_RUNTIME_FUNCTION triple_chevron(
    dim3 grid_,
    dim3 block_,
    Size shared_mem_      = 0,
    cudaStream_t stream_  = nullptr,
    bool dependent_launch = false,
    dim3 cluster_dim_     = dim3{0, 0, 0})
      : grid(grid_)
      , block(block_)
      , shared_mem(shared_mem_)
      , dependent_launch(dependent_launch)
      , stream(stream_)
      , cluster_dim(cluster_dim_)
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
    if (const auto error = CubDebug(_CUB::detail::check_streams_device_is_current(stream)))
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
#  if _CCCL_HAS_PDL()
    const bool needs_launch_ex = dependent_launch || has_cluster;
#  else // _CCCL_HAS_PDL()
    const bool needs_launch_ex = has_cluster;
#  endif // _CCCL_HAS_PDL()
    if (needs_launch_ex)
    {
      // Up to two attributes: programmatic dependent launch and/or the cluster dimension.
      cudaLaunchAttribute attribute[2];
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

      cudaLaunchConfig_t config{};
      config.gridDim          = grid;
      config.blockDim         = block;
      config.dynamicSmemBytes = shared_mem;
      config.stream           = stream;
      config.attrs            = attribute;
      config.numAttrs         = num_attrs;
#  if _CCCL_COMPILER(MSVC) && _CCCL_CUDACC_BELOW(12, 3)
      cudaLaunchKernelEx_MSVC_workaround(&config, k, args...);
#  else
      ::cudaLaunchKernelEx(&config, k, args...);
#  endif
    }
    else
    {
      k<<<grid, block, shared_mem, stream>>>(args...);
    }
    return ::cudaPeekAtLastError();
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

#ifdef CUB_RDC_ENABLED
  template <class K, class... Args>
  cudaError_t _CCCL_DEVICE_API doit_device(K k, Args const&... args) const
  {
    // Device-side launch (cudaLaunchDevice) cannot honor a thread-block cluster; a requested one would otherwise be
    // silently dropped.
    if (cluster_dim.x != 0u)
    {
      return cudaErrorNotSupported;
    }
    const size_t size  = argument_pack_size(0, args...);
    void* param_buffer = ::cudaGetParameterBuffer(64, size);
    fill_arguments(static_cast<char*>(param_buffer), 0, args...);
    return launch_device(k, param_buffer);
  }

  template <class K>
  cudaError_t _CCCL_DEVICE_API launch_device(K k, void* buffer) const
  {
    return ::cudaLaunchDevice((void*) k, buffer, dim3(grid), dim3(block), shared_mem, stream);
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

struct TripleChevronFactory
{
  CUB_RUNTIME_FUNCTION void __assert_pdl_allowed(bool dependent_launch) const
  {
    if (dependent_launch)
    {
      [[maybe_unused]] int sm_version = 0; // NOLINT(misc-const-correctness)
      _CCCL_ASSERT(_CUB::SmVersion(sm_version) == cudaSuccess, "Failed to query SM compute capability");
      if (sm_version >= 900)
      {
        [[maybe_unused]] ::cuda::compute_capability cc; // NOLINT(misc-const-correctness)
        _CCCL_ASSERT(PtxComputeCap(cc) == cudaSuccess, "Failed to query PTX compute capability");
        _CCCL_ASSERT((cc >= ::cuda::compute_capability{9, 0}),
                     "Enabling PDL for a kernel launch requires CC 9.0+ PTX/SASS when running on SM90+");
      }
    }
  }

  [[nodiscard]] CUB_RUNTIME_FUNCTION triple_chevron operator()(
    dim3 grid,
    dim3 block,
    ::cuda::std::size_t shared_mem,
    ::cudaStream_t stream,
    bool dependent_launch = false,
    dim3 cluster_dim      = dim3{0, 0, 0}) const
  {
    __assert_pdl_allowed(dependent_launch);
    return triple_chevron(grid, block, shared_mem, stream, dependent_launch, cluster_dim);
  }

  template <class T = void>
  CUB_RUNTIME_FUNCTION ::cudaError_t PtxVersion(int& version)
  {
    return _CUB::PtxVersion<T>(version);
  }

  template <class T = void>
  CUB_RUNTIME_FUNCTION ::cudaError_t PtxComputeCap(::cuda::compute_capability& cc) const
  {
    return _CUB::detail::ptx_compute_cap<T>(cc);
  }

  _CCCL_HIDE_FROM_ABI CUB_RUNTIME_FUNCTION ::cudaError_t MultiProcessorCount(int& sm_count) const
  {
    int device_ordinal;
    const ::cudaError_t error = CubDebug(::cudaGetDevice(&device_ordinal));
    if (::cudaSuccess != error)
    {
      return error;
    }

    // Get SM count
    return ::cudaDeviceGetAttribute(&sm_count, ::cudaDevAttrMultiProcessorCount, device_ordinal);
  }

  template <typename Kernel>
  _CCCL_HIDE_FROM_ABI CUB_RUNTIME_FUNCTION ::cudaError_t
  MaxSmOccupancy(int& sm_occupancy, Kernel kernel_ptr, int block_size, int dynamic_smem_bytes = 0) const
  {
    return ::cudaOccupancyMaxActiveBlocksPerMultiprocessor(&sm_occupancy, kernel_ptr, block_size, dynamic_smem_bytes);
  }

  _CCCL_HIDE_FROM_ABI CUB_RUNTIME_FUNCTION ::cudaError_t MaxGridDimX(int& max_grid_dim_x) const
  {
    int device_ordinal;
    const ::cudaError_t error = CubDebug(::cudaGetDevice(&device_ordinal));
    if (::cudaSuccess != error)
    {
      return error;
    }

    // Get max grid dimension
    return ::cudaDeviceGetAttribute(&max_grid_dim_x, ::cudaDevAttrMaxGridDimX, device_ordinal);
  }

  _CCCL_HIDE_FROM_ABI CUB_RUNTIME_FUNCTION ::cudaError_t
  MemsetAsync(void* dst, unsigned char value, size_t num_bytes, ::cudaStream_t stream) const
  {
    return ::cudaMemsetAsync(dst, value, num_bytes, stream);
  }

  _CCCL_HIDE_FROM_ABI CUB_RUNTIME_FUNCTION ::cudaError_t
  MemcpyAsync(void* dst, const void* src, size_t num_bytes, ::cudaMemcpyKind kind, ::cudaStream_t stream) const
  {
    return ::cudaMemcpyAsync(dst, src, num_bytes, kind, stream);
  }

  _CCCL_HIDE_FROM_ABI CUB_RUNTIME_FUNCTION cudaError_t MaxSharedMemory(int& max_shared_memory) const
  {
    int device = 0;
    auto error = CubDebug(::cudaGetDevice(&device));
    if (error != cudaSuccess)
    {
      return error;
    }

    return ::cudaDeviceGetAttribute(&max_shared_memory, cudaDevAttrMaxSharedMemoryPerBlock, device);
  }

  template <typename Kernel>
  _CCCL_HIDE_FROM_ABI CUB_RUNTIME_FUNCTION ::cudaError_t
  max_dynamic_smem_size_for(int& max_dynamic_smem_size, [[maybe_unused]] Kernel kernel_ptr)
  {
    NV_IF_ELSE_TARGET(NV_IS_HOST, //
                      ({ return _CUB::MaxPotentialDynamicSmemBytes(max_dynamic_smem_size, kernel_ptr); }),
                      ({
                        ::cudaFuncAttributes func_attrs{};
                        if (const auto error = CubDebug(::cudaFuncGetAttributes(&func_attrs, kernel_ptr)))
                        {
                          return error;
                        }
                        max_dynamic_smem_size = func_attrs.maxDynamicSharedSizeBytes;
                        return cudaSuccess;
                      }))
  }

  template <typename Kernel>
  _CCCL_HIDE_FROM_ABI CUB_RUNTIME_FUNCTION ::cudaError_t set_max_dynamic_smem_size_for(Kernel kernel_ptr, int smem_size)
  {
    return CubDebug(::cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  }
};

/**
 * Kernel dispatch configuration
 */
struct KernelConfig
{
  int threads_per_block{0};
  int items_per_thread{0};
  int tile_size{0};
  int sm_occupancy{0};

  // TODO(bgruber): remove this overload in CCCL 4.0 when we drop the public dispatchers
  template <typename AgentPolicyT,
            typename KernelPtrT,
            typename LauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t
  Init(KernelPtrT kernel_ptr, AgentPolicyT agent_policy = {}, LauncherFactory launcher_factory = {})
  {
    threads_per_block = _CUB::detail::MakePolicyWrapper(agent_policy).ThreadsPerBlock();
    items_per_thread  = _CUB::detail::MakePolicyWrapper(agent_policy).ItemsPerThread();
    tile_size         = threads_per_block * items_per_thread;
    return launcher_factory.MaxSmOccupancy(sm_occupancy, kernel_ptr, threads_per_block);
  }

  template <typename AgentPolicyT,
            typename KernelPtrT,
            typename LauncherFactory,
            // This is always experimental::DeviceDescription, but we must make it a template
            // argument to stop compilers type-checking on incomplete types, because we don't
            // want to include the whole header for it here.
            //
            // The translation units that call this overload will already include the
            // appropriate header anyways.
            typename DeviceDescriptionT = experimental::DeviceDescription>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t __init(
    KernelPtrT kernel_ptr,
    AgentPolicyT agent_policy,
    const LauncherFactory& launcher_factory,
    const DeviceDescriptionT& device_descr,
    const void* d_temp_storage)
  {
    threads_per_block = agent_policy.threads_per_block;
    items_per_thread  = agent_policy.items_per_thread;
    tile_size         = threads_per_block * items_per_thread;
    return device_descr.__occupancy(kernel_ptr, launcher_factory, d_temp_storage, threads_per_block, 0, sm_occupancy);
  }

  // Using new tuning API conventions
  template <typename AgentPolicyT,
            typename KernelPtrT,
            typename LauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
  CUB_RUNTIME_FUNCTION _CCCL_VISIBILITY_HIDDEN _CCCL_FORCEINLINE cudaError_t
  __init(KernelPtrT kernel_ptr, AgentPolicyT agent_policy = {}, LauncherFactory launcher_factory = {})
  {
    threads_per_block = agent_policy.threads_per_block;
    items_per_thread  = agent_policy.items_per_thread;
    tile_size         = threads_per_block * items_per_thread;
    return launcher_factory.MaxSmOccupancy(sm_occupancy, kernel_ptr, threads_per_block);
  }
};
} // namespace detail

CUB_NAMESPACE_END
