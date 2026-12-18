// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/system/cuda/detail/execution_policy.h>
#include <thrust/system/cuda/error.h>
#include <thrust/system/detail/bad_alloc.h>

#include <cuda/__device/attributes.h>
#include <cuda/__memory_pool/device_memory_pool.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__utility/pair.h>

THRUST_NAMESPACE_BEGIN
namespace cuda_cub
{
namespace detail
{
// cudaMallocAsync allocates from the device's current memory pool, which is the default pool unless the user
// replaced it. The default pool's release threshold is 0 unless someone set it, so every synchronization returns
// the freed temporary storage to the driver and the next allocation has to map it again. libcu++ raises a zero
// threshold when it hands out the default pool; ask it for the pool once so par_nosync gets the same policy.
_CCCL_HOST_API inline void apply_default_memory_pool_policy()
{
  int device{};
  if (cudaGetDevice(&device) != cudaSuccess)
  {
    static_cast<void>(cudaGetLastError());
    return;
  }
  const ::cuda::device_ref dev{device};
  if (::cuda::device_attributes::memory_pools_supported(dev))
  {
    static_cast<void>(::cuda::device_default_memory_pool(dev));
  }
}
} // namespace detail

// If par_nosync does not have a user provided allocator attached, these
// overloads should be selected.

template <typename T>
_CCCL_HOST_API ::cuda::std::pair<T*, ::cuda::std::ptrdiff_t>
get_temporary_buffer(par_nosync_t&, ::cuda::std::ptrdiff_t n)
{
  detail::apply_default_memory_pool_policy();
  void* ptr;
  cudaError_t status = cudaMallocAsync(&ptr, sizeof(T) * n, nullptr);

  if (status != cudaSuccess)
  {
    static_cast<void>(cudaGetLastError()); // Clear the CUDA global error state.

    // That didn't work. We could be somewhere where async allocation isn't
    // supported like Windows, so try again with cudaMalloc.
    status = cudaMalloc(&ptr, sizeof(T) * n);

    if (status != cudaSuccess)
    {
      throw system::detail::bad_alloc(cuda_category().message(status));
    }
  }

  return ::cuda::std::make_pair(reinterpret_pointer_cast<T*>(ptr), n);
}

template <typename Pointer>
_CCCL_HOST_API void return_temporary_buffer(par_nosync_t&, Pointer ptr, ::cuda::std::ptrdiff_t)
{
  void* void_ptr = raw_pointer_cast(ptr);

  cudaError_t status = cudaFreeAsync(void_ptr, nullptr);

  if (status != cudaSuccess)
  {
    static_cast<void>(cudaGetLastError()); // Clear the CUDA global error state.

    // That didn't work. We could be somewhere where async allocation isn't
    // supported like Windows, so try again with cudaFree.
    status = cudaFree(void_ptr);

    if (status != cudaSuccess)
    {
      throw system::detail::bad_alloc(cuda_category().message(status));
    }
  }
}

template <typename T>
_CCCL_HOST_API ::cuda::std::pair<T*, ::cuda::std::ptrdiff_t>
get_temporary_buffer(execute_on_stream_nosync& system, ::cuda::std::ptrdiff_t n)
{
  detail::apply_default_memory_pool_policy();
  void* ptr;
  cudaError_t status = cudaMallocAsync(&ptr, sizeof(T) * n, get_stream(system));

  if (status != cudaSuccess)
  {
    static_cast<void>(cudaGetLastError()); // Clear the CUDA global error state.

    // That didn't work. We could be somewhere where async allocation isn't
    // supported like Windows, so try again with cudaFree.
    status = cudaMalloc(&ptr, sizeof(T) * n);

    if (status != cudaSuccess)
    {
      throw system::detail::bad_alloc(cuda_category().message(status));
    }
  }

  return ::cuda::std::make_pair(reinterpret_pointer_cast<T*>(ptr), n);
}

template <typename Pointer>
_CCCL_HOST_API void return_temporary_buffer(execute_on_stream_nosync& system, Pointer ptr, ::cuda::std::ptrdiff_t)
{
  void* void_ptr = raw_pointer_cast(ptr);

  cudaError_t status = cudaFreeAsync(void_ptr, get_stream(system));

  if (status != cudaSuccess)
  {
    static_cast<void>(cudaGetLastError()); // Clear the CUDA global error state.

    // That didn't work. We could be somewhere where async allocation isn't
    // supported like Windows, so try again with cudaMalloc.
    status = cudaFree(void_ptr);

    if (status != cudaSuccess)
    {
      throw system::detail::bad_alloc(cuda_category().message(status));
    }
  }
}
} // namespace cuda_cub
THRUST_NAMESPACE_END
