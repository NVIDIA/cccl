/*
 * Copyright (c) 2017-2018, NVIDIA CORPORATION. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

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
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN
namespace __detail::__feistel_shuffle
{
_CCCL_BEGIN_NAMESPACE_ARCH_DEPENDENT

using _IndexT _CCCL_NODEBUG = ::cuda::std::uint64_t;

inline constexpr _IndexT __threads_per_block = 256;
inline constexpr _IndexT __max_blocks        = 4096;
inline constexpr _IndexT __max_smem_ranks    = 1024;

template <::cuda::thread_scope _Scope>
_CCCL_DEVICE_API _IndexT __atomic_add(_IndexT* __target, _IndexT __value) noexcept
{
  return ::cuda::atomic_ref<_IndexT, _Scope>{*__target}.fetch_add(__value, ::cuda::std::memory_order_relaxed);
}

[[nodiscard]] _CCCL_HOST_API _IndexT __mix64(_IndexT __value) noexcept
{
  // SplitMix64's fixed increment and mixing constants.
  constexpr _IndexT __increment   = 0x9e3779b97f4a7c15ULL;
  constexpr _IndexT __multiplier1 = 0xbf58476d1ce4e5b9ULL;
  constexpr _IndexT __multiplier2 = 0x94d049bb133111ebULL;

  __value += __increment;
  __value = (__value ^ (__value >> 30)) * __multiplier1;
  __value = (__value ^ (__value >> 27)) * __multiplier2;
  return __value ^ (__value >> 31);
}

[[nodiscard]] _CCCL_DEVICE_API _IndexT
__find_dest_rank(_IndexT __dst, const _IndexT* __restrict__ __prefix, _IndexT __ranks, _IndexT __uniform_size) noexcept
{
  if (__uniform_size != 0)
  {
    return __dst / __uniform_size;
  }
  // Upper-bound binary search on prefix[0..ranks] where prefix[r] <= dst < prefix[r+1].
  _IndexT __lo = 0;
  _IndexT __hi = __ranks;

  while (__lo + 1 < __hi)
  {
    const _IndexT __mid = __lo + (__hi - __lo) / 2;

    if (__prefix[__mid] <= __dst)
    {
      __lo = __mid;
    }
    else
    {
      __hi = __mid;
    }
  }
  return __lo;
}

template <class _Bijection>
struct _HistogramShared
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

      __atomic_add<::cuda::thread_scope_block>(&__smem[__dst_rank], 1);
    }
    __syncthreads();

    for (_IndexT __r = threadIdx.x; __r < __ranks; __r += blockDim.x)
    {
      const _IndexT __c = __smem[__r];

      if (__c != 0)
      {
        __atomic_add<::cuda::thread_scope_device>(&__counts[__r], __c);
      }
    }
  }
};

template <class _Bijection>
struct _HistogramGlobal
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
    const _IndexT __stride = static_cast<_IndexT>(gridDim.x) * blockDim.x;

    for (_IndexT __i = static_cast<_IndexT>(blockIdx.x) * blockDim.x + threadIdx.x; __i < __local_count;
         __i += __stride)
    {
      const _IndexT __dst      = __bijection(__global_offset + __i);
      const _IndexT __dst_rank = __find_dest_rank(__dst, __prefix, __ranks, __uniform_size);

      __atomic_add<::cuda::thread_scope_device>(&__counts[__dst_rank], 1);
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

      __atomic_add<::cuda::thread_scope_block>(&__smem[__dst_rank], 1);
    }
    __syncthreads();

    for (_IndexT __r = threadIdx.x; __r < __ranks; __r += blockDim.x)
    {
      const _IndexT __c = __smem[__r];

      if (__c != 0)
      {
        __smem[__r] = __atomic_add<::cuda::thread_scope_device>(&__cursors[__r], __c);
      }
    }
    __syncthreads();

    for (_IndexT __i = static_cast<_IndexT>(blockIdx.x) * blockDim.x + threadIdx.x; __i < __local_count;
         __i += __stride)
    {
      const _IndexT __dst      = __bijection(__global_offset + __i);
      const _IndexT __dst_rank = __find_dest_rank(__dst, __prefix, __ranks, __uniform_size);
      const _IndexT __pos      = __atomic_add<::cuda::thread_scope_block>(&__smem[__dst_rank], 1);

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
      const _IndexT __pos      = __atomic_add<::cuda::thread_scope_device>(&__cursors[__dst_rank], 1);

      __send_buf[__pos] = __input[__i];
    }
  }
};

_CCCL_END_NAMESPACE_ARCH_DEPENDENT
} // namespace __detail::__feistel_shuffle
_CCCL_END_NAMESPACE_CUDA_MGMN
// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_KERNELS_H
