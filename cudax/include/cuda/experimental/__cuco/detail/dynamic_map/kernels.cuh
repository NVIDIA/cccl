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
#include <cuda/experimental/__cuco/detail/dynamic_map/stripe_ref.cuh>

#include <cooperative_groups.h>

#include <cuda/std/__cccl/prologue.h>

#if _CCCL_CUDA_COMPILATION()

_CCCL_DIAG_PUSH
// As for the kernels of CUB: GCC can report the visibility attribute of `_CCCL_KERNEL_ATTRIBUTES` as ignored.
_CCCL_DIAG_SUPPRESS_GCC("-Wattributes")

namespace cuda::experimental::cuco::__dynamic_map
{
//! @brief Doubles the number of stripes of a table by splitting every stripe in place.
//!
//! The old table has `S` stripes and the new one `2 * S`. Block `s` splits stripe `s` into the stripes `s` and
//! `s + S`: a pair belongs to stripe `s + S` if `hash & S` is not zero. Stripe `s + S` lies in the newest chunk,
//! whose slots hold no value yet, and is written completely.
//!
//! Thread `t` of the block owns window `t` of both stripes. First it reads its window of stripe `s`: a pair whose
//! probe sequence begins with this window is stored into the window again or into the window of stripe `s + S`, in
//! both without a gap, and the rest of both windows becomes empty. The probe sequence of a key does not depend on the
//! number of stripes, so such a pair is where a lookup looks first. A pair that reached the window after a full one
//! is kept by the thread. After all threads of the block are done with that, the kept pairs are inserted into the two
//! stripes, which no other block touches. A stripe cannot be full then: it receives pairs of one old stripe of its
//! size only.
//!
//! @pre The kernel is launched with one block per stripe of the old table and with `_BlockSize` threads per block.
//! A stripe has at most `_BlockSize` windows.
//!
//! @tparam _BlockSize Number of threads per block, a multiple of the cooperative group size
//! @tparam _InsertRef `__stripe_insert_ref` with the `__plain` flavor
//!
//! @param[in] __destination Ref over the table with twice the stripes. The address of the newest chunk is in its
//! array of chunks
template <int _BlockSize, class _InsertRef>
_CCCL_KERNEL_ATTRIBUTES _CCCL_LAUNCH_BOUNDS(_BlockSize) void __stripe_split(_InsertRef __destination)
{
  using __value_type _CCCL_NODEBUG = typename _InsertRef::value_type;

  constexpr int __cg_size = _InsertRef::cg_size;
  static_assert(_BlockSize % __cg_size == 0, "The block size must be a multiple of the cooperative group size");

  const auto __stripes         = __destination.__stripes();
  const auto __layout          = __stripes.__layout();
  constexpr int __window_slots = decltype(__stripes)::__window_slots;
  static_assert(__window_slots <= 64, "The slots of a window must fit a 64-bit mask");
  constexpr ::cuda::std::size_t __window_size = __window_slots * sizeof(__value_type);
  static_assert(__window_bytes % __window_size == 0, "A chunk must begin at a multiple of the size of a window");
  // nvcc 12.0 fails on this array type written as a template argument: its bound is a local constant.
  using __window_type _CCCL_NODEBUG = __value_type[__window_slots];

  const auto __block           = ::cooperative_groups::this_thread_block();
  const auto __window          = static_cast<::cuda::std::size_t>(__block.thread_rank());
  const auto __low_stripe      = ::cuda::block.rank_as<::cuda::std::size_t>(::cuda::grid);
  const auto __num_old_stripes = (__layout.__stripe_mask_ + 1) / 2;
  _CCCL_ASSERT(
    __low_stripe < __num_old_stripes && __stripes.__stripe_windows() <= static_cast<::cuda::std::size_t>(_BlockSize),
    "the split needs one block per old stripe and a thread per window of a stripe");
  const __value_type __empty_slot{__stripes.empty_key_sentinel(), __stripes.empty_value_sentinel()};

  // The pairs of the window of this thread whose probe sequence does not begin with the window. Only the first
  // `__num_displaced` elements are ever written. A pair is not trivially default constructible: an array of pairs
  // would be zeroed by every thread first, also by those that have no window.
  ::cuda::__uninitialized<__window_type> __displaced;
  int __num_displaced = 0;

  if (__window < __stripes.__stripe_windows())
  {
    // A window begins at a multiple of its size: a chunk is aligned to `__window_bytes` and a stripe is a whole
    // number of windows. The compiler does not know that of an address that it loaded from the array of chunks, and
    // without it moves a window one key or mapped value at a time.
    auto* const __low =
      ::cuda::std::assume_aligned<__window_size>(__layout.__stripe(__low_stripe) + __window * __window_slots);
    auto* const __high = ::cuda::std::assume_aligned<__window_size>(
      __layout.__stripe(__low_stripe + __num_old_stripes) + __window * __window_slots);

    // The window is read, then sorted out, then written, in three loops, so that its loads are issued together and
    // its stores are issued together. In one loop every load would wait for the hash of the pair before it.
    ::cuda::__uninitialized<__window_type> __slots;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < __window_slots; ++__i)
    {
      __slots[__i] = __low[__i];
    }

    ::cuda::std::uint64_t __stays_low = 0;
    ::cuda::std::uint64_t __goes_high = 0;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < __window_slots; ++__i)
    {
      if (detail::__bitwise_compare(__slots[__i].first, __stripes.empty_key_sentinel()))
      {
        continue;
      }
      const ::cuda::std::uint64_t __hash = __stripes.__hash(__slots[__i].first);
      if (__stripes.__first_window(__hash) != __window)
      {
        __displaced[__num_displaced++] = __slots[__i];
      }
      else if ((__hash & __num_old_stripes) != 0)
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
    for (int __i = 0; __i < __window_slots; ++__i)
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
    for (; __num_low < __window_slots; ++__num_low)
    {
      __low[__num_low] = __empty_slot;
    }
    for (; __num_high < __window_slots; ++__num_high)
    {
      __high[__num_high] = __empty_slot;
    }
  }
  __block.sync();

  if constexpr (__cg_size == 1)
  {
    for (int __i = 0; __i < __num_displaced; ++__i)
    {
      (void) __destination.insert(__displaced[__i]);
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
        const auto __offered = __i < __num_displaced ? __displaced[__i] : __empty_slot;
        (void) __destination.insert(__tile, __tile.shfl(__offered, __lane));
      }
    }
  }
}
} // namespace cuda::experimental::cuco::__dynamic_map

_CCCL_DIAG_POP

#endif // _CCCL_CUDA_COMPILATION()

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_KERNELS_CUH
