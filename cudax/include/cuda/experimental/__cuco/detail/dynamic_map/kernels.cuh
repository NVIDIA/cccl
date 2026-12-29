//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_KERNELS_CUH
#define _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_KERNELS_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__hierarchy/hierarchy_levels.h>
#include <cuda/__memory/uninitialized.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__memory/assume_aligned.h>
#include <cuda/std/cstdint>

#include <cuda/experimental/__cuco/detail/bitwise_compare.cuh>
#include <cuda/experimental/__cuco/detail/dynamic_map/dynamic_map_ref.cuh>

#include <cooperative_groups.h>

#include <cuda/std/__cccl/prologue.h>

#if _CCCL_CUDA_COMPILATION()

_CCCL_DIAG_PUSH
// As for the kernels of CUB: GCC can report the visibility attribute of `_CCCL_KERNEL_ATTRIBUTES` as ignored.
_CCCL_DIAG_SUPPRESS_GCC("-Wattributes")

namespace cuda::experimental::cuco::__dynamic_map
{
//! @brief Doubles the number of submaps of a map by splitting every submap in place.
//!
//! The old map has `S` submaps and the new one `2 * S`. Block `s` splits submap `s` into the submaps `s` and
//! `s + S`: a pair belongs to submap `s + S` if `hash & S` is not zero. Submap `s + S` lies in the newest buffer,
//! whose slots hold no value yet, and is written completely.
//!
//! Thread `t` of the block owns stride `t` of both submaps. First it reads its stride of submap `s`: a pair whose
//! probe sequence begins with this stride is stored into the stride again or into the stride of submap `s + S`, in
//! both without a gap, and the rest of both strides becomes empty. The probe sequence of a key does not depend on the
//! number of submaps, so such a pair is where a lookup looks first. A pair that reached this stride
//! after a full one is kept by the thread. After all threads of the block are done with that, the kept pairs are
//! inserted into the two submaps, which no other block touches. A submap cannot be full then: it receives pairs of one
//! old submap of its size only.
//!
//! @pre The kernel is launched with one block per submap of the old map and with `_BlockSize` threads per block.
//! A submap has at most `_BlockSize` strides.
//!
//! @tparam _BlockSize Number of threads per block, a multiple of the cooperative group size
//! @tparam _ContainerRef `__dynamic_map_insert_ref` with the `__insert` mode
//!
//! @param[in] __container_ref Ref over the map with twice the submaps. The address of the newest buffer is in its
//! array of buffers
template <int _BlockSize, class _ContainerRef>
_CCCL_KERNEL_ATTRIBUTES _CCCL_LAUNCH_BOUNDS(_BlockSize) void __submap_split(_ContainerRef __container_ref)
{
  using __value_type _CCCL_NODEBUG = typename _ContainerRef::value_type;

  constexpr int __cg_size = _ContainerRef::cg_size;
  static_assert(_BlockSize % __cg_size == 0, "The block size must be a multiple of the cooperative group size");

  const auto __ref         = __container_ref.__ref();
  const auto __storage_ref = __ref.__storage_ref();
  constexpr int __stride   = decltype(__ref)::__stride;
  static_assert(__stride <= 64, "The slots of a stride must fit a 64-bit mask");
  constexpr ::cuda::std::size_t __stride_size = __stride * sizeof(__value_type);
  static_assert(__stride_bytes % __stride_size == 0, "A buffer must begin at a multiple of the size of a stride");
  // nvcc 12.0 fails on this array type written as a template argument: its bound is a local constant.
  using __stride_type _CCCL_NODEBUG = __value_type[__stride];

  const auto __block           = ::cooperative_groups::this_thread_block();
  const auto __stride_index    = static_cast<::cuda::std::size_t>(__block.thread_rank());
  const auto __low_submap      = ::cuda::block.rank_as<::cuda::std::size_t>(::cuda::grid);
  const auto __num_old_submaps = (__storage_ref.__submap_mask_ + 1) / 2;
  _CCCL_ASSERT(
    __low_submap < __num_old_submaps && __ref.__num_strides() <= static_cast<::cuda::std::size_t>(_BlockSize),
    "the split needs one block per old submap and a thread per stride of a submap");
  const __value_type __empty_slot_sentinel{__ref.empty_key_sentinel(), __ref.empty_value_sentinel()};

  // The pairs of the stride of this thread whose probe sequence does not begin with the stride. Only the first
  // `__num_displaced` elements are ever written. A pair is not trivially default constructible: an array of pairs
  // would be zeroed by every thread first, also by those that have no stride.
  ::cuda::__uninitialized<__stride_type> __displaced;
  int __num_displaced = 0;

  if (__stride_index < __ref.__num_strides())
  {
    // A stride begins at a multiple of its size: a buffer is aligned to `__stride_bytes` and a submap is a whole
    // number of strides. The compiler does not know that of an address that it loaded from the array of buffers, and
    // without it moves a stride one key or mapped value at a time.
    auto* const __low =
      ::cuda::std::assume_aligned<__stride_size>(__storage_ref.__submap(__low_submap) + __stride_index * __stride);
    auto* const __high = ::cuda::std::assume_aligned<__stride_size>(
      __storage_ref.__submap(__low_submap + __num_old_submaps) + __stride_index * __stride);

    // The slots are read, then sorted out, then written, in three loops, so that the loads are issued together and
    // the stores are issued together. In one loop every load would wait for the hash of the pair before it.
    ::cuda::__uninitialized<__stride_type> __slots;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < __stride; ++__i)
    {
      __slots[__i] = __low[__i];
    }

    ::cuda::std::uint64_t __stays_low = 0;
    ::cuda::std::uint64_t __goes_high = 0;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < __stride; ++__i)
    {
      if (detail::__bitwise_compare(__slots[__i].first, __ref.empty_key_sentinel()))
      {
        continue;
      }
      const ::cuda::std::uint64_t __hash = __ref.__hash(__slots[__i].first);
      if (__ref.__initial_stride(__hash) != __stride_index)
      {
        __displaced[__num_displaced++] = __slots[__i];
      }
      else if ((__hash & __num_old_submaps) != 0)
      {
        __goes_high |= ::cuda::std::uint64_t{1} << __i;
      }
      else
      {
        __stays_low |= ::cuda::std::uint64_t{1} << __i;
      }
    }

    int __num_low  = 0;
    int __num_high = 0;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < __stride; ++__i)
    {
      if (((__stays_low >> __i) & 1) != 0)
      {
        __low[__num_low++] = __slots[__i];
      }
      else if (((__goes_high >> __i) & 1) != 0)
      {
        __high[__num_high++] = __slots[__i];
      }
    }
    for (; __num_low < __stride; ++__num_low)
    {
      __low[__num_low] = __empty_slot_sentinel;
    }
    for (; __num_high < __stride; ++__num_high)
    {
      __high[__num_high] = __empty_slot_sentinel;
    }
  }
  __block.sync();

  if constexpr (__cg_size == 1)
  {
    for (int __i = 0; __i < __num_displaced; ++__i)
    {
      (void) __container_ref.insert(__displaced[__i]);
    }
  }
  else
  {
    // A cooperative group inserts the displaced pairs of its threads, one thread after the other.
    const auto __tile = ::cooperative_groups::tiled_partition<__cg_size, ::cooperative_groups::thread_block>(__block);
    for (int __lane = 0; __lane < __cg_size; ++__lane)
    {
      const auto __num_lane = __tile.shfl(__num_displaced, __lane);
      for (int __i = 0; __i < __num_lane; ++__i)
      {
        // Every thread of the group offers a pair and the one of `__lane` is taken. A thread with fewer displaced
        // pairs has none at this position and must not read one.
        const auto __offered = __i < __num_displaced ? __displaced[__i] : __empty_slot_sentinel;
        (void) __container_ref.insert(__tile, __tile.shfl(__offered, __lane));
      }
    }
  }
}
} // namespace cuda::experimental::cuco::__dynamic_map

_CCCL_DIAG_POP

#endif // _CCCL_CUDA_COMPILATION()

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_KERNELS_CUH
