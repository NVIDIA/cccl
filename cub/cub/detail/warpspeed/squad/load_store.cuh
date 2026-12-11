// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/iket_support.cuh>
#include <cub/detail/warpspeed/resource/smem_ref.cuh>
#include <cub/detail/warpspeed/squad/squad.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__async_copy>
#include <cuda/__memcpy_async/elect_one.h>
#include <cuda/__memory/aligned_ptr.h>
#include <cuda/__memory/is_aligned.h>
#include <cuda/__ptx/instructions/cp_async_bulk_commit_group.h>
#include <cuda/__ptx/instructions/cp_async_bulk_wait_group.h>
#include <cuda/__ptx/instructions/fence.h>
#include <cuda/std/__cstddef/byte.h>
#include <cuda/std/__type_traits/is_default_constructible.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/bit>
#include <cuda/std/climits>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::warpspeed
{
_CCCL_IKET_CREATE_PUSH_POP_RANGE(LoadSmem);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(StoreSmem);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(LoadBulk);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(StoreBulk);

#if __cccl_ptx_isa >= 860

template <typename ResourceTp, typename Tp>
_CCCL_DEVICE_API void squadLoadBulk(
  Squad squad, SmemRef<ResourceTp>& refDestSmem, ::cuda::device::__aligned_ptr<Tp> ptrGmem, ::cuda::std::uint32_t bytes)
{
  _CCCL_IKET_RANGE_PUSH(LoadBulk);
  ::cuda::std::byte* ptrSmem = refDestSmem.data().inout;
  _CCCL_ASSERT(::cuda::is_aligned(ptrSmem, 16), "");
  ::cuda::std::uint64_t* ptrBar = refDestSmem.ptrCurBarrierRelease();

  if constexpr (alignof(Tp) >= 16)
  {
    // for alignments larger than 16, we can just bulk copy, even just a single element
    _CCCL_ASSERT(ptrGmem.__head_padding_ == 0, "");
    if (squad.isLeaderThread())
    {
      ::cuda::device::__bulk_load(ptrSmem, ptrGmem.data(), bytes, ptrBar);
    }
    refDestSmem.squadIncreaseTxCount(squad, bytes);
  }
  else
  {
    // for alignments smaller than 16, we can overcopy but need to declare the ignored bytes left and right
#  if __cccl_ptx_isa >= 920
    ::cuda::std::uint32_t copied = 0;
    if (squad.isLeaderThread())
    {
      copied = ::cuda::device::__bulk_load_unaligned_ignore_oob(
        ptrSmem, ptrGmem.__ptr_, bytes, ptrGmem.__head_padding_, ptrBar);
    }
    refDestSmem.squadIncreaseTxCount(squad, copied);
#  else // __cccl_ptx_isa >= 920
    // if we don't have cp_async_bulk_ignore_oob, we have to undercopy and copy head and tail elements manually,
    // which takes one thread per alignof(Tp) bytes of the up to 16 head or tail bytes
    _CCCL_ASSERT(static_cast<int>(16 / alignof(Tp)) <= squad.threadCount(), "");
    ::cuda::std::uint32_t copied = 0;
    ::cuda::device::__bulk_load_unaligned_precise<16, alignof(Tp)>(
      ptrSmem + ptrGmem.__head_padding_,
      ptrGmem.data(),
      bytes,
      ptrGmem.__head_padding_,
      ptrBar,
      squad.threadRank(),
      squad.isLeaderThread(),
      copied);
    refDestSmem.squadIncreaseTxCount(squad, copied);
#  endif // __cccl_ptx_isa >= 920
  }
  _CCCL_IKET_RANGE_POP();
}

template <typename OutputT>
_CCCL_DEVICE_API void squadStoreBulkSync(
  Squad squad,
  ::cuda::device::__aligned_ptr<OutputT> ptrGmem,
  ::cuda::std::uint32_t bytes,
  const ::cuda::std::byte* srcSmem)
{
  if (squad.isLeaderWarp())
  {
    _CCCL_IKET_RANGE_PUSH(StoreBulk);
    // Make the generic-proxy writes to shared memory visible to the async proxy. Executed by the full warp to avoid
    // BSSY/BSYNC around the elected copies.
    ::cuda::ptx::fence_proxy_async(::cuda::ptx::space_shared);
    // both pointers point to the data, which starts ptrGmem.__head_padding_ bytes after a 16-byte boundary
    ::cuda::device::__bulk_store_unaligned(
      const_cast<OutputT*>(ptrGmem.data()), srcSmem, bytes, squad.threadRank(), ::cuda::device::__warp_elect_one());
    // wait for the stores to have completed reading from shared memory
    ::cuda::ptx::cp_async_bulk_commit_group();
    ::cuda::ptx::cp_async_bulk_wait_group_read(::cuda::ptx::n32_t<0>{});
    _CCCL_IKET_RANGE_POP();
  }
}

#endif // __cccl_ptx_isa >= 860

template <typename SmemT, int ElemPerThread>
inline constexpr bool can_access_smem_in_4b_words =
  ::cuda::std::is_trivially_copyable_v<SmemT> && ::cuda::std::is_default_constructible_v<SmemT>
  && (sizeof(SmemT) == 1 || sizeof(SmemT) == 2);

template <typename SmemT, int ElemPerThread>
inline constexpr bool smem_per_thread_items_retain_4b_alignment =
  (ElemPerThread * sizeof(SmemT)) % sizeof(::cuda::std::uint32_t) == 0;

template <typename T>
struct smem_4b_word_items
{
  T items[sizeof(::cuda::std::uint32_t) / sizeof(T)];
};

// loads the items of each thread one by one
template <typename InputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
squadLoadSmem(Squad squad, AccumT (&outReg)[ElemPerThread], const InputT* smemBuf)
{
  _CCCL_IKET_RANGE_PUSH(LoadSmem);
  for (int i = 0; i < ElemPerThread; ++i)
  {
    const int elem_idx = (squad.threadRank() * ElemPerThread) + i;
    outReg[i]          = smemBuf[elem_idx];
  }
  _CCCL_IKET_RANGE_POP();
}

// loads the items of each thread as 4-byte words, requiring 4-byte alignment and size multiple of the SMEM source
template <typename InputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
squadLoadSmemAlignedWords(Squad squad, AccumT (&outReg)[ElemPerThread], const InputT* smemBuf)
{
  _CCCL_IKET_RANGE_PUSH(LoadSmem);
  using word_t                     = ::cuda::std::uint32_t;
  static constexpr int elemPerWord = static_cast<int>(sizeof(word_t) / sizeof(InputT));
  static constexpr int numWords    = ElemPerThread / elemPerWord;
  _CCCL_ASSERT(::cuda::is_aligned(smemBuf, sizeof(word_t)), "");

  const auto* ptrWords = reinterpret_cast<const word_t*>(smemBuf) + (squad.threadRank() * numWords);
  for (int w = 0; w < numWords; ++w)
  {
    const auto unpacked = ::cuda::std::bit_cast<smem_4b_word_items<InputT>>(ptrWords[w]);
    for (int k = 0; k < elemPerWord; ++k)
    {
      outReg[(w * elemPerWord) + k] = unpacked.items[k];
    }
  }
  _CCCL_IKET_RANGE_POP();
}

// loads the items of each thread as 4-byte words, allowing unaligned SMEM data at a non-multiple-of-4 byte size
template <typename InputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
squadLoadSmemUnalignedWords(Squad squad, AccumT (&outReg)[ElemPerThread], const InputT* smemBuf)
{
  _CCCL_IKET_RANGE_PUSH(LoadSmem);
  using word_t                        = ::cuda::std::uint32_t;
  static constexpr int bytesPerThread = ElemPerThread * static_cast<int>(sizeof(InputT));
  static constexpr int elemPerWord    = static_cast<int>(sizeof(word_t) / sizeof(InputT));
  static constexpr int numWords       = bytesPerThread / static_cast<int>(sizeof(word_t));

  const auto* ptrBytes = reinterpret_cast<const unsigned char*>(smemBuf) + (squad.threadRank() * bytesPerThread);
  const auto misalignment =
    static_cast<word_t>(reinterpret_cast<::cuda::std::uintptr_t>(ptrBytes) % sizeof(word_t)); // in bytes
  const auto* ptrWords = reinterpret_cast<const word_t*>(ptrBytes - misalignment);

  word_t lo = ptrWords[0];
  for (int w = 0; w < numWords; ++w)
  {
    // If the thread's bytes end at a word boundary, this loads a word behind them, which we do not use. For the last
    // thread, that word lies in the 16 bytes of padding behind the tile.
    const word_t hi = ptrWords[w + 1];
    // the next 4 bytes of this thread's items
    const auto unpacked =
      ::cuda::std::bit_cast<smem_4b_word_items<InputT>>(__funnelshift_r(lo, hi, misalignment * CHAR_BIT));
    for (int k = 0; k < elemPerWord; ++k)
    {
      outReg[(w * elemPerWord) + k] = unpacked.items[k];
    }
    lo = hi;
  }
  // at most 3 bytes are left
  for (int i = numWords * elemPerWord; i < ElemPerThread; ++i)
  {
    outReg[i] = smemBuf[(squad.threadRank() * ElemPerThread) + i];
  }
  _CCCL_IKET_RANGE_POP();
}

// stores the items of each thread one by one
template <typename OutputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
squadStoreSmem(Squad squad, OutputT* smemBuf, const AccumT (&inReg)[ElemPerThread])
{
  _CCCL_IKET_RANGE_PUSH(StoreSmem);
  for (int i = 0; i < ElemPerThread; ++i)
  {
    const int elem_idx = (squad.threadRank() * ElemPerThread) + i;
    smemBuf[elem_idx]  = inReg[i];
  }
  _CCCL_IKET_RANGE_POP();
}

// stores the items of each thread as 4-byte words, requiring 4-byte alignment and size multiple of the SMEM destination
template <typename OutputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
squadStoreSmemAlignedWords(Squad squad, OutputT* smemBuf, const AccumT (&inReg)[ElemPerThread])
{
  _CCCL_IKET_RANGE_PUSH(StoreSmem);
  using word_t                     = ::cuda::std::uint32_t;
  static constexpr int elemPerWord = static_cast<int>(sizeof(word_t) / sizeof(OutputT));
  static constexpr int numWords    = ElemPerThread / elemPerWord;
  _CCCL_ASSERT(::cuda::is_aligned(smemBuf, sizeof(word_t)), "");

  auto* ptrWords = reinterpret_cast<word_t*>(smemBuf) + (squad.threadRank() * numWords);
  for (int w = 0; w < numWords; ++w)
  {
    smem_4b_word_items<OutputT> packed;
    for (int k = 0; k < elemPerWord; ++k)
    {
      packed.items[k] = inReg[(w * elemPerWord) + k];
    }
    ptrWords[w] = ::cuda::std::bit_cast<word_t>(packed);
  }
  _CCCL_IKET_RANGE_POP();
}

// stores the items of each thread in the range [beginIndex;endIndex[ one by one
template <typename OutputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API void
squadStoreSmemPartial(Squad squad, OutputT* smemBuf, const AccumT (&inReg)[ElemPerThread], int beginIndex, int endIndex)
{
  _CCCL_IKET_RANGE_PUSH(StoreSmem);
  for (int i = 0; i < ElemPerThread; ++i)
  {
    const int elem_idx = (squad.threadRank() * ElemPerThread) + i;
    if (beginIndex <= elem_idx && elem_idx < endIndex)
    {
      smemBuf[elem_idx - beginIndex] = inReg[i];
    }
  }
  _CCCL_IKET_RANGE_POP();
}
} // namespace detail::warpspeed

CUB_NAMESPACE_END
