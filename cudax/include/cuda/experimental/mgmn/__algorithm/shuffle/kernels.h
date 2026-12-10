// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_KERNELS_H
#define _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_KERNELS_H

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif

#include <cuda/atomic>
#include <cuda/std/__algorithm/upper_bound.h>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN
namespace __detail::__shuffle
{
_CCCL_BEGIN_NAMESPACE_ARCH_DEPENDENT

using _IndexT _CCCL_NODEBUG = ::cuda::std::uint64_t;

inline constexpr _IndexT __threads_per_block = 256;
inline constexpr _IndexT __max_blocks        = 4096;
inline constexpr _IndexT __max_smem_ranks    = 1024;

[[nodiscard]] _CCCL_DEVICE_API _IndexT
__find_dest_rank(_IndexT __dst, const _IndexT* __restrict__ __prefix, _IndexT __ranks, _IndexT __uniform_size) noexcept
{
  if (__uniform_size != 0)
  {
    return __dst / __uniform_size;
  }

  // The first end offset greater than dst identifies its rank, skipping empty ranks.
  const auto* __ends = __prefix + 1;

  return static_cast<_IndexT>(::cuda::std::upper_bound(__ends, __ends + __ranks, __dst) - __ends);
}

template <bool _UseShared, class _Bijection>
struct _Histogram
{
  _Bijection __bijection;
  _IndexT __global_offset;
  _IndexT __local_count;
  const _IndexT* __prefix;
  _IndexT __ranks;
  _IndexT __uniform_size;
  _IndexT* __counts;

  _CCCL_DEVICE_API void operator()() const
  {
    extern __shared__ _IndexT __smem[];

    if constexpr (_UseShared)
    {
      for (_IndexT __r = threadIdx.x; __r < __ranks; __r += blockDim.x)
      {
        __smem[__r] = 0;
      }
      __syncthreads();
    }

    const _IndexT __stride = static_cast<_IndexT>(gridDim.x) * blockDim.x;

    for (_IndexT __i = static_cast<_IndexT>(blockIdx.x) * blockDim.x + threadIdx.x; __i < __local_count;
         __i += __stride)
    {
      const _IndexT __dst      = __bijection(__global_offset + __i);
      const _IndexT __dst_rank = __find_dest_rank(__dst, __prefix, __ranks, __uniform_size);

      if constexpr (_UseShared)
      {
        ::cuda::atomic_ref<_IndexT, ::cuda::thread_scope_block>{__smem[__dst_rank]}.fetch_add(1, ::cuda::std::memory_order_relaxed);
      }
      else
      {
        ::cuda::atomic_ref<_IndexT, ::cuda::thread_scope_device>{__counts[__dst_rank]}.fetch_add(1, ::cuda::std::memory_order_relaxed);
      }
    }

    if constexpr (_UseShared)
    {
      __syncthreads();
      for (_IndexT __r = threadIdx.x; __r < __ranks; __r += blockDim.x)
      {
        const _IndexT __count = __smem[__r];

        if (__count != 0)
        {
          ::cuda::atomic_ref<_IndexT, ::cuda::thread_scope_device>{__counts[__r]}.fetch_add(__count, ::cuda::std::memory_order_relaxed);
        }
      }
    }
  }
};

template <class _InputIt, class _Tp, class _Bijection>
struct _ScatterShared
{
  _InputIt __input;
  _Bijection __bijection;
  _IndexT __global_offset;
  _IndexT __local_count;
  const _IndexT* __prefix;
  _IndexT __ranks;
  _IndexT __uniform_size;
  _IndexT* __cursors;
  _Tp* __send_buf;

  _CCCL_DEVICE_API void operator()() const
  {
    extern __shared__ _IndexT __smem[];

    for (_IndexT __r = threadIdx.x; __r < __ranks; __r += blockDim.x)
    {
      __smem[__r] = 0;
    }
    __syncthreads();

    const _IndexT __stride = static_cast<_IndexT>(gridDim.x) * blockDim.x;

    for (_IndexT __i = static_cast<_IndexT>(blockIdx.x) * blockDim.x + threadIdx.x; __i < __local_count;
         __i += __stride)
    {
      const _IndexT __dst      = __bijection(__global_offset + __i);
      const _IndexT __dst_rank = __find_dest_rank(__dst, __prefix, __ranks, __uniform_size);

      ::cuda::atomic_ref<_IndexT, ::cuda::thread_scope_block>{__smem[__dst_rank]}.fetch_add(1, ::cuda::std::memory_order_relaxed);
    }
    __syncthreads();

    for (_IndexT __r = threadIdx.x; __r < __ranks; __r += blockDim.x)
    {
      const _IndexT __c = __smem[__r];

      if (__c != 0)
      {
        __smem[__r] = ::cuda::atomic_ref<_IndexT, ::cuda::thread_scope_device>{__cursors[__r]}.fetch_add(__c, ::cuda::std::memory_order_relaxed);
      }
    }
    __syncthreads();

    for (_IndexT __i = static_cast<_IndexT>(blockIdx.x) * blockDim.x + threadIdx.x; __i < __local_count;
         __i += __stride)
    {
      const _IndexT __dst      = __bijection(__global_offset + __i);
      const _IndexT __dst_rank = __find_dest_rank(__dst, __prefix, __ranks, __uniform_size);
      const _IndexT __pos      = ::cuda::atomic_ref<_IndexT, ::cuda::thread_scope_block>{__smem[__dst_rank]}.fetch_add(1, ::cuda::std::memory_order_relaxed);

      __send_buf[__pos] = __input[__i];
    }
  }
};

template <class _InputIt, class _Tp, class _Bijection>
struct _ScatterGlobal
{
  _InputIt __input;
  _Bijection __bijection;
  _IndexT __global_offset;
  _IndexT __local_count;
  const _IndexT* __prefix;
  _IndexT __ranks;
  _IndexT __uniform_size;
  _IndexT* __cursors;
  _Tp* __send_buf;

  _CCCL_DEVICE_API void operator()() const
  {
    const _IndexT __stride = static_cast<_IndexT>(gridDim.x) * blockDim.x;

    for (_IndexT __i = static_cast<_IndexT>(blockIdx.x) * blockDim.x + threadIdx.x; __i < __local_count;
         __i += __stride)
    {
      const _IndexT __dst      = __bijection(__global_offset + __i);
      const _IndexT __dst_rank = __find_dest_rank(__dst, __prefix, __ranks, __uniform_size);
      const _IndexT __pos      = ::cuda::atomic_ref<_IndexT, ::cuda::thread_scope_device>{__cursors[__dst_rank]}.fetch_add(1, ::cuda::std::memory_order_relaxed);

      __send_buf[__pos] = __input[__i];
    }
  }
};

_CCCL_END_NAMESPACE_ARCH_DEPENDENT
} // namespace __detail::__shuffle
_CCCL_END_NAMESPACE_CUDA_MGMN
// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_KERNELS_H
