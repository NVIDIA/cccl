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

#include <cub/block/block_histogram.cuh>

#include <cuda/atomic>
#include <cuda/std/cstdint>

#include <cuda/experimental/mgmn/__algorithm/shuffle/xxhash.h>

#include <cuda_runtime.h>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN
namespace __detail::__hashgraph_shuffle
{
// Adapted from HashGraph's nvsDeviceOperators.cuh, nvsPartition.cuh and
// NvshmemPermutationTest.cu. Keep the hash-partition/count/scan/scatter pipeline.
using _IndexT _CCCL_NODEBUG = ::cuda::std::uint64_t;

// The shared-memory path assigns one thread per bin for initialization and flushing.
inline constexpr unsigned __threads_per_block = 256;
inline constexpr unsigned __max_shared_bins   = __threads_per_block;

template <::cuda::thread_scope _Scope = ::cuda::thread_scope_device>
_CCCL_DEVICE_API inline _IndexT __atomic_add(_IndexT* __target, _IndexT __value) noexcept
{
  return ::cuda::atomic_ref<_IndexT, _Scope>{*__target}.fetch_add(__value, ::cuda::std::memory_order_relaxed);
}

template <class _Tp>
struct _Record
{
  _IndexT __hash_;
  _Tp __value_;
};

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _IndexT __mix64(_IndexT __value) noexcept
{
  __value += 0x9e3779b97f4a7c15ULL;
  __value = (__value ^ (__value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  __value = (__value ^ (__value >> 27)) * 0x94d049bb133111ebULL;
  return __value ^ (__value >> 31);
}

struct _Owner
{
  const _IndexT* __splits_;
  _IndexT __ranks_;

  [[nodiscard]] _CCCL_DEVICE_API _IndexT operator()(_IndexT __hash) const noexcept
  {
    _IndexT __first = 0;
    auto __last     = __ranks_;

    while (__first < __last)
    {
      const auto __mid = __first + (__last - __first) / 2;

      if (__splits_[__mid + 1] <= __hash)
      {
        __first = __mid + 1;
      }
      else
      {
        __last = __mid;
      }
    }
    return __first;
  }
};

struct _LocalBin
{
  _IndexT __start_;
  _IndexT __width_;

  [[nodiscard]] _CCCL_DEVICE_API _IndexT operator()(_IndexT __hash) const noexcept
  {
    return (__hash - __start_) / __width_;
  }
};

template <class _InputIt, class _Tp>
_CCCL_KERNEL_ATTRIBUTES void __generate(
  _InputIt __input,
  _Record<_Tp>* __records,
  _IndexT __count,
  _IndexT __first,
  _IndexT __seed,
  _IndexT __buckets,
  _IndexT __coarse_width,
  _IndexT* __coarse_counts)
{
  const auto __stride = _IndexT{blockDim.x} * gridDim.x;

  for (_IndexT __i = _IndexT{blockIdx.x} * blockDim.x + threadIdx.x; __i < __count; __i += __stride)
  {
    const _IndexT __hash =
      ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__xxhash32(
        ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__mix64(__first + __i + __seed))
      % __buckets;

    __records[__i] = {__hash, __input[__i]};
    ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__atomic_add(
      __coarse_counts + __hash / __coarse_width, 1);
  }
}

template <class _Tp, class _Bin>
_CCCL_KERNEL_ATTRIBUTES void __count(
  const _Record<_Tp>* __records, _IndexT __count, _Bin __bin, _IndexT __bins, _IndexT* __counts, _IndexT* __destinations)
{
  const auto __stride = _IndexT{blockDim.x} * gridDim.x;
  auto __tile         = _IndexT{blockIdx.x} * blockDim.x;

  if (__bins <= __max_shared_bins)
  {
    if (__tile >= __count)
    {
      return;
    }

    // __launch uses __threads_per_block threads. Every lane participates in each tile,
    // including inactive lanes, which vote into a private padding bin instead of a real bin.
    constexpr auto __padding_bin = __max_shared_bins;
    using _Histogram             = CUB_NS_QUALIFIER::
      BlockHistogram<unsigned, __threads_per_block, 1, __max_shared_bins + 1, CUB_NS_QUALIFIER::BLOCK_HISTO_ATOMIC>;
    __shared__ typename _Histogram::TempStorage __storage;
    __shared__ ::cuda::std::uint32_t __local_counts[__max_shared_bins + 1];
    _Histogram __histogram{__storage};

    // Cap each batch at 65,536 votes, even for a single hot bin. One 64-bit total per thread
    // preserves the single global update per nonempty bin per block.
    constexpr unsigned __tiles_per_batch = 256;
    _IndexT __total                      = 0;
    while (__tile < __count)
    {
      __histogram.InitHistogram(__local_counts);
      __syncthreads();
      for (unsigned __j = 0; __j < __tiles_per_batch && __tile < __count; ++__j, __tile += __stride)
      {
        unsigned __items[1] = {__padding_bin};
        const auto __i      = __tile + threadIdx.x;
        if (__i < __count)
        {
          const auto __dest   = __bin(__records[__i].__hash_);
          __destinations[__i] = __dest;
          __items[0]          = static_cast<unsigned>(__dest);
        }
        // The atomic specialization does not reuse temporary storage between tiles.
        __histogram.Composite(__items, __local_counts);
      }
      __syncthreads();
      __total += __local_counts[threadIdx.x];
      if (__tile < __count)
      {
        __syncthreads();
      }
    }
    if (threadIdx.x < __bins && __total != 0)
    {
      ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__atomic_add(__counts + threadIdx.x, __total);
    }
  }
  else
  {
    for (_IndexT __i = __tile + threadIdx.x; __i < __count; __i += __stride)
    {
      const auto __dest   = __bin(__records[__i].__hash_);
      __destinations[__i] = __dest;
      __atomic_add(__counts + __dest, 1);
    }
  }
}

template <class _Tp>
_CCCL_KERNEL_ATTRIBUTES void __pack(
  const _Record<_Tp>* __records,
  _Record<_Tp>* __output,
  _IndexT __count,
  const _IndexT* __destinations,
  const _IndexT* __offsets,
  _IndexT* __cursors,
  _IndexT __bins)
{
  __shared__ _IndexT __positions[__max_shared_bins];
  const auto __stride = _IndexT{blockDim.x} * gridDim.x;
  const auto __start  = _IndexT{blockIdx.x} * blockDim.x;
  const auto __first  = __start + threadIdx.x;

  if (__bins <= __max_shared_bins)
  {
    auto __tile = __start;
    if (__tile >= __count)
    {
      return;
    }

    // __launch uses __threads_per_block threads; inactive lanes vote into a private bin.
    constexpr auto __padding_bin = __max_shared_bins;
    using _Histogram             = CUB_NS_QUALIFIER::
      BlockHistogram<unsigned, __threads_per_block, 1, __max_shared_bins + 1, CUB_NS_QUALIFIER::BLOCK_HISTO_ATOMIC>;
    __shared__ typename _Histogram::TempStorage __storage;
    __shared__ ::cuda::std::uint32_t __local_counts[__max_shared_bins + 1];
    _Histogram __histogram{__storage};

    // Limit each shared counter to 65,536 votes per batch, even for a single hot bin.
    // Accumulate in 64 bits so each block still reserves one range per nonempty bin.
    constexpr unsigned __tiles_per_batch = 256;
    _IndexT __total                      = 0;
    while (__tile < __count)
    {
      __histogram.InitHistogram(__local_counts);
      __syncthreads();
      for (unsigned __j = 0; __j < __tiles_per_batch && __tile < __count; ++__j, __tile += __stride)
      {
        const auto __i      = __tile + threadIdx.x;
        unsigned __items[1] = {__i < __count ? static_cast<unsigned>(__destinations[__i]) : __padding_bin};
        // The atomic specialization does not reuse temporary storage between tiles.
        __histogram.Composite(__items, __local_counts);
      }
      __syncthreads();
      __total += __local_counts[threadIdx.x];
      if (__tile < __count)
      {
        __syncthreads();
      }
    }
    if (threadIdx.x < __bins && __total != 0)
    {
      __positions[threadIdx.x] =
        ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__atomic_add(__cursors + threadIdx.x, __total);
    }
    __syncthreads();
  }
  for (auto __i = __first; __i < __count; __i += __stride)
  {
    const auto __dest = __destinations[__i];
    const auto __pos  = __bins <= __max_shared_bins ? __atomic_add<::cuda::thread_scope_block>(__positions + __dest, 1)
                                                    : __atomic_add(__cursors + __dest, 1);

    __output[__offsets[__dest] + __pos] = __records[__i];
  }
}
} // namespace __detail::__hashgraph_shuffle
_CCCL_END_NAMESPACE_CUDA_MGMN
// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_KERNELS_H
