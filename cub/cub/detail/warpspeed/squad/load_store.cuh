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
#include <cub/util_namespace.cuh>

#include <cuda/__async_copy>
#include <cuda/__coop/__group/this_group.h>
#include <cuda/__hierarchy/hierarchy_levels.h>
#include <cuda/__memory/aligned_ptr.h>
#include <cuda/__memory/is_aligned.h>
#include <cuda/__ptx/instructions/cp_async_bulk_commit_group.h>
#include <cuda/__ptx/instructions/cp_async_bulk_wait_group.h>
#include <cuda/__ptx/instructions/fence.h>
#include <cuda/__ptx/instructions/prmt.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__bit/bit_cast.h>
#include <cuda/std/__cstddef/byte.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/make_nbit_int.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::warpspeed
{
_CCCL_IKET_CREATE_PUSH_POP_RANGE(LoadSmem);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(StoreSmem);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(LoadBulk);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(StoreBulk);

#if __cccl_ptx_isa >= 860

template <class Squad, typename ResourceTp, typename Tp>
_CCCL_DEVICE_API void squadLoadBulk(
  [[maybe_unused]] const Squad& squad,
  bool elected,
  SmemRef<ResourceTp>& refDestSmem,
  ::cuda::device::__aligned_ptr<Tp> ptrGmem,
  ::cuda::std::uint32_t bytes)
{
  _CCCL_IKET_RANGE_PUSH(LoadBulk);
  ::cuda::std::byte* ptrSmem = refDestSmem.data().inout;
  _CCCL_ASSERT(::cuda::is_aligned(ptrSmem, 16), "");
  ::cuda::std::uint64_t* ptrBar = refDestSmem.ptrCurBarrierRelease();

  ::cuda::std::uint32_t copied = 0;
  if constexpr (alignof(Tp) >= 16)
  {
    // for alignments larger than 16, we can just bulk copy, even just a single element
    _CCCL_ASSERT(ptrGmem.__head_padding_ == 0, "");
    if (elected)
    {
      ::cuda::device::__bulk_load(ptrSmem, ptrGmem.data(), bytes, ptrBar);
      copied = bytes;
    }
  }
  else
  {
    // for alignments smaller than 16, we can overcopy but need to declare the ignored bytes left and right
#  if __cccl_ptx_isa >= 920
    if (elected)
    {
      copied = ::cuda::device::__bulk_load_unaligned_ignore_oob(
        ptrSmem, ptrGmem.__ptr_, bytes, ptrGmem.__head_padding_, ptrBar);
    }
#  else // __cccl_ptx_isa >= 920
    // if we don't have cp_async_bulk_ignore_oob, we have to undercopy and copy head and tail elements manually,
    // which takes one thread per alignof(Tp) bytes of the up to 16 head or tail bytes
    _CCCL_ASSERT(static_cast<int>(16 / alignof(Tp)) <= ::cuda::gpu_thread.count_as<int>(squad), "");
    ::cuda::device::__bulk_load_unaligned_precise<16, alignof(Tp)>(
      ptrSmem + ptrGmem.__head_padding_,
      ptrGmem.data(),
      bytes,
      ptrGmem.__head_padding_,
      ptrBar,
      ::cuda::gpu_thread.rank_as<int>(squad),
      elected,
      copied);
#  endif // __cccl_ptx_isa >= 920
  }
  refDestSmem.increaseTxCount(static_cast<int>(copied));
  _CCCL_IKET_RANGE_POP();
}

template <class Squad, typename OutputT>
_CCCL_DEVICE_API void squadStoreBulkSync(
  const Squad& squad,
  bool elected,
  ::cuda::device::__aligned_ptr<OutputT> ptrGmem,
  ::cuda::std::uint32_t bytes,
  const ::cuda::std::byte* srcSmem)
{
  if (::cuda::warp.is_root_rank(squad))
  {
    _CCCL_IKET_RANGE_PUSH(StoreBulk);
    // Make the generic-proxy writes to shared memory visible to the async proxy. Executed by the full warp to avoid
    // BSSY/BSYNC around the elected copies.
    ::cuda::ptx::fence_proxy_async(::cuda::ptx::space_shared);
    // both pointers point to the data, which starts ptrGmem.__head_padding_ bytes after a 16-byte boundary
    const ::cuda::__coop::this_warp warp{squad};
    ::cuda::device::__bulk_store_unaligned(
      const_cast<OutputT*>(ptrGmem.data()), srcSmem, bytes, ::cuda::gpu_thread.rank_as<int>(warp), elected);
    // wait for the stores to have completed reading from shared memory
    ::cuda::ptx::cp_async_bulk_commit_group();
    ::cuda::ptx::cp_async_bulk_wait_group_read(::cuda::ptx::n32_t<0>{});
    _CCCL_IKET_RANGE_POP();
  }
}

#endif // __cccl_ptx_isa >= 860

//! @brief Whether a thread loads and stores its 2 byte items as 4 byte words.
template <typename ItemT>
inline constexpr bool is_2b_word_item =
  sizeof(ItemT) == 2 && alignof(ItemT) == 2 && ::cuda::is_trivially_copyable_v<ItemT>;

//! @brief Whether a thread can load its 1 or 2 byte items as 4 byte words.
template <typename SmemT>
inline constexpr bool is_1_or_2b_word_item =
  is_2b_word_item<SmemT> || (sizeof(SmemT) == 1 && ::cuda::is_trivially_copyable_v<SmemT>);

//! @brief Loads the items of a thread in a blocked arrangement from shared memory
//! @tparam LoadAs4BWords Whether items of 1 or 2 bytes are loaded as 4 byte words. Necessary to load several items per
//! access
template <bool LoadAs4BWords, class Squad, typename InputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API void squadLoadSmem(const Squad& squad, AccumT (&outReg)[ElemPerThread], const InputT* smemBuf)
{
  _CCCL_IKET_RANGE_PUSH(LoadSmem);
  if constexpr (LoadAs4BWords && is_1_or_2b_word_item<InputT>)
  {
    constexpr int item_size      = static_cast<int>(sizeof(InputT));
    constexpr int items_per_word = 4 / item_size;
    constexpr int num_words      = ElemPerThread / items_per_word;
    using item_bits_t            = ::cuda::std::__make_nbit_uint_t<item_size * 8>;

    // the items of a thread start at any item of a word
    const auto* smem_items = smemBuf + (::cuda::gpu_thread.rank_as<int>(squad) * ElemPerThread);
    const auto* smem_bytes = reinterpret_cast<const unsigned char*>(smem_items);
    const auto offset =
      static_cast<::cuda::std::uint32_t>(reinterpret_cast<::cuda::std::uintptr_t>(smem_bytes) & (4 - item_size));
    const auto* smem_words = reinterpret_cast<const ::cuda::std::uint32_t*>(smem_bytes - offset);

    ::cuda::std::uint32_t lo = smem_words[0];
    for (int w = 0; w < num_words; ++w)
    {
      // If the items end at a word boundary, this loads a word behind them, which is not used. For the last thread,
      // that word lies in the 16 bytes of padding behind the tile.
      const ::cuda::std::uint32_t hi = smem_words[w + 1];
      // registers cannot be indexed at runtime, so a funnel shift moves the items to the start of the word
      const ::cuda::std::uint32_t items = ::__funnelshift_r(lo, hi, offset * 8);
      for (int k = 0; k < items_per_word; ++k)
      {
        outReg[(w * items_per_word) + k] =
          ::cuda::std::bit_cast<InputT>(static_cast<item_bits_t>(items >> (k * item_size * 8)));
      }
      lo = hi;
    }
    // less than a word of items is left
    for (int i = num_words * items_per_word; i < ElemPerThread; ++i)
    {
      outReg[i] = smem_items[i];
    }
  }
  else
  {
    for (int i = 0; i < ElemPerThread; ++i)
    {
      const int elem_idx = (::cuda::gpu_thread.rank_as<int>(squad) * ElemPerThread) + i;
      outReg[i]          = smemBuf[elem_idx];
    }
  }
  _CCCL_IKET_RANGE_POP();
}

//! @brief Stores the 2 byte items of a thread as 4 byte words. Necessary to store two items per access
template <typename OutputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void threadStoreSmemWords(OutputT* smemItems, const AccumT (&inReg)[ElemPerThread])
{
  constexpr int item_bytes = 2 * ElemPerThread;
  constexpr int num_words  = ElemPerThread / 2;

  // item i in the low bytes of a register, whose other bytes do not matter
  const auto bits = [&](int i) -> ::cuda::std::uint32_t {
    if (i >= ElemPerThread)
    {
      return 0;
    }
    if constexpr (::cuda::std::is_integral_v<AccumT> && ::cuda::std::is_integral_v<OutputT>)
    { // the conversion to OutputT would only drop the upper bytes
      return static_cast<::cuda::std::uint32_t>(inReg[i]);
    }
    else
    {
      const OutputT item = inReg[i];
      return ::cuda::std::bit_cast<::cuda::std::uint16_t>(item);
    }
  };

  // the items as words, followed by zeros
  ::cuda::std::uint32_t items[num_words + 1] = {};
  for (int w = 0; w * 2 < ElemPerThread; ++w)
  {
    // a byte permute joins the low bytes of two registers
    items[w] = ::cuda::ptx::prmt(bits(2 * w), bits((2 * w) + 1), 0x5410u);
  }

  // the first whole word starts with the first or the second item
  auto* smem_bytes = reinterpret_cast<unsigned char*>(smemItems);
  const auto head  = static_cast<int>(reinterpret_cast<::cuda::std::uintptr_t>(smem_bytes) & 2);
  auto* smem_words = reinterpret_cast<::cuda::std::uint32_t*>(smem_bytes + head);
  for (int w = 0; w < num_words; ++w)
  {
    if (head + ((w + 1) * 4) <= item_bytes)
    { // only the last word can reach past the items
      smem_words[w] = ::__funnelshift_r(items[w], items[w + 1], head * 8);
    }
  }
  // the words leave out at most the first and the last item, storing both is cheaper than selecting them
  smemItems[0]                 = inReg[0];
  smemItems[ElemPerThread - 1] = inReg[ElemPerThread - 1];
}

//! @brief Stores the items of a thread in a blocked arrangement to shared memory
template <class Squad, typename OutputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API void squadStoreSmem(const Squad& squad, OutputT* smemBuf, const AccumT (&inReg)[ElemPerThread])
{
  _CCCL_IKET_RANGE_PUSH(StoreSmem);
  if constexpr (is_2b_word_item<OutputT>)
  {
    _CUB::detail::warpspeed::threadStoreSmemWords(
      smemBuf + (::cuda::gpu_thread.rank_as<int>(squad) * ElemPerThread), inReg);
  }
  else
  {
    for (int i = 0; i < ElemPerThread; ++i)
    {
      const int elem_idx = (::cuda::gpu_thread.rank_as<int>(squad) * ElemPerThread) + i;
      smemBuf[elem_idx]  = inReg[i];
    }
  }
  _CCCL_IKET_RANGE_POP();
}

template <class Squad, typename OutputT, typename AccumT, int ElemPerThread>
_CCCL_DEVICE_API void squadStoreSmemPartial(
  const Squad& squad, OutputT* smemBuf, const AccumT (&inReg)[ElemPerThread], int beginIndex, int endIndex)
{
  _CCCL_IKET_RANGE_PUSH(StoreSmem);
  for (int i = 0; i < ElemPerThread; ++i)
  {
    const int elem_idx = (::cuda::gpu_thread.rank_as<int>(squad) * ElemPerThread) + i;
    if (beginIndex <= elem_idx && elem_idx < endIndex)
    {
      smemBuf[elem_idx - beginIndex] = inReg[i];
    }
  }
  _CCCL_IKET_RANGE_POP();
}
} // namespace detail::warpspeed

CUB_NAMESPACE_END
