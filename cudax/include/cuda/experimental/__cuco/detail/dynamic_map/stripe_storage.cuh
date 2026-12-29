//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_STRIPE_STORAGE_CUH
#define _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_STRIPE_STORAGE_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)

#  include <cub/device/device_transform.cuh>
#  include <cub/util_namespace.cuh>

#  include <cuda/__cmath/pow2.h>
#  include <cuda/__container/buffer.h>
#  include <cuda/__memory_resource/allocation_alignment.h>
#  include <cuda/__runtime/api_wrapper.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/__utility/in_range.h>
#  include <cuda/__utility/no_init.h>
#  include <cuda/std/__bit/countr.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__execution/env.h>
#  include <cuda/std/__memory/unique_ptr.h>
#  include <cuda/std/__utility/move.h>
#  include <cuda/std/inplace_vector>
#  include <cuda/std/span>

#  include <cuda/experimental/__cuco/detail/dynamic_map/stripe_ref.cuh>

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco::__dynamic_map
{
//! @brief The slots of a striped table: its chunks and the device array of their addresses.
//!
//! Chunk 0 holds the stripes the table began with. A doubling adds one chunk that is as large as the table, so chunk
//! `j >= 1` holds as many stripes as the chunks before it together. No chunk is replaced or freed while the table
//! lives.
//!
//! @tparam _Slot Slot type
//! @tparam _MemoryResource Memory resource for device storage
template <class _Slot, class _MemoryResource>
class __stripe_storage
{
public:
  using __size_type _CCCL_NODEBUG   = ::cuda::std::size_t;
  using __layout_type _CCCL_NODEBUG = __stripe_layout<_Slot>;
  using __chunk_type _CCCL_NODEBUG  = ::cuda::device_buffer<_Slot>;
  using __chunk_list _CCCL_NODEBUG =
    ::cuda::std::inplace_vector<::cuda::std::unique_ptr<__chunk_type>, __max_stripe_chunks>;

private:
  __size_type __base_stripes_;
  __size_type __stripe_slots_;
  // Element `j` is the address of the first slot of chunk `j`.
  ::cuda::device_buffer<_Slot*> __chunk_addresses_;
  __chunk_list __chunks_;

  //! @brief Returns the number of stripes in a chunk.
  //!
  //! @param[in] __index Index of the chunk
  //!
  //! @return The number of stripes
  [[nodiscard]] _CCCL_HOST_API __size_type __chunk_stripes(int __index) const noexcept
  {
    return __index == 0 ? __base_stripes_ : __base_stripes_ << (__index - 1);
  }

  //! @brief Allocates a chunk, whose slots are not initialized.
  //!
  //! The chunk is aligned to the probe window, so that a probe step reads whole cache lines.
  //!
  //! @param[in] __stream Stream used for the allocation
  //! @param[in] __mr Memory resource to allocate from
  //! @param[in] __num_slots Number of slots
  //!
  //! @return The chunk
  [[nodiscard]] _CCCL_HOST_API static ::cuda::std::unique_ptr<__chunk_type>
  __allocate_chunk(::cuda::stream_ref __stream, const _MemoryResource& __mr, __size_type __num_slots)
  {
    return ::cuda::std::make_unique<__chunk_type>(
      __stream,
      __mr,
      __num_slots,
      ::cuda::no_init,
      ::cuda::std::execution::prop<::cuda::allocation_alignment_t, __size_type>{
        ::cuda::allocation_alignment, __window_bytes});
  }

public:
  //! @brief Allocates the chunks of a table and queues their initialization: every slot becomes empty and the
  //! addresses of the chunks are written to the device.
  //!
  //! @param[in] __stream Stream used for the allocations and the initialization
  //! @param[in] __mr Memory resource to allocate from
  //! @param[in] __base_stripes Number of stripes in chunk 0, a power of two
  //! @param[in] __stripe_slots Number of slots of a stripe
  //! @param[in] __num_chunks Number of chunks, in `[1, __max_stripe_chunks]`
  //! @param[in] __empty_slot Content of an empty slot
  //!
  //! @throws cuda_error if a device operation fails
  _CCCL_HOST_API __stripe_storage(
    ::cuda::stream_ref __stream,
    const _MemoryResource& __mr,
    __size_type __base_stripes,
    __size_type __stripe_slots,
    int __num_chunks,
    const _Slot& __empty_slot)
      : __base_stripes_{__base_stripes}
      , __stripe_slots_{__stripe_slots}
      , __chunk_addresses_{__stream, __mr, __max_stripe_chunks, ::cuda::no_init}
  {
    _CCCL_ASSERT(::cuda::is_power_of_two(__base_stripes), "the number of stripes in chunk 0 must be a power of two");
    _CCCL_ASSERT(::cuda::in_range(__num_chunks, 1, __max_stripe_chunks), "the number of chunks is out of range");
    for (int __index = 0; __index < __num_chunks; ++__index)
    {
      __chunks_.push_back(__allocate_chunk(__stream, __mr, __chunk_stripes(__index) * __stripe_slots));
    }
    for (int __index = 0; __index < __num_chunks; ++__index)
    {
      const auto __slots = __chunk_slots(__index);
      _CCCL_TRY_RUNTIME_API(
        CUB_NS_QUALIFIER::DeviceTransform::Fill,
        "cuco: failed to initialize slot storage",
        __slots.data(),
        __slots.size(),
        __empty_slot,
        __stream);
      __set_chunk_address(__stream, __index, __slots.data());
    }
  }

  __stripe_storage(const __stripe_storage&)                           = delete;
  __stripe_storage& operator=(const __stripe_storage&)                = delete;
  _CCCL_HIDE_FROM_ABI __stripe_storage(__stripe_storage&&)            = default;
  _CCCL_HIDE_FROM_ABI __stripe_storage& operator=(__stripe_storage&&) = default;

  // A non-defaulted destructor keeps owning storage destruction host-only under NVCC.
  _CCCL_HOST_API ~__stripe_storage() {} // NOLINT(modernize-use-equals-default)

  //! @brief Returns the number of chunks.
  [[nodiscard]] _CCCL_HOST_API int __num_chunks() const noexcept
  {
    return static_cast<int>(__chunks_.size());
  }

  //! @brief Returns the number of stripes in chunk 0.
  [[nodiscard]] _CCCL_HOST_API __size_type __base_stripes() const noexcept
  {
    return __base_stripes_;
  }

  //! @brief Returns the number of slots of a stripe.
  [[nodiscard]] _CCCL_HOST_API __size_type __stripe_slots() const noexcept
  {
    return __stripe_slots_;
  }

  //! @brief Returns the number of stripes.
  [[nodiscard]] _CCCL_HOST_API __size_type __num_stripes() const noexcept
  {
    return __base_stripes_ << (__num_chunks() - 1);
  }

  //! @brief Returns the number of slots.
  [[nodiscard]] _CCCL_HOST_API __size_type __capacity() const noexcept
  {
    return __num_stripes() * __stripe_slots_;
  }

  //! @brief Returns the slots of a chunk.
  //!
  //! @param[in] __index Index of the chunk, smaller than `__num_chunks()`
  //!
  //! @return The slots
  [[nodiscard]] _CCCL_HOST_API ::cuda::std::span<_Slot> __chunk_slots(int __index) const noexcept
  {
    _CCCL_ASSERT(::cuda::in_range(__index, 0, __num_chunks() - 1), "the table has no chunk with this index");
    return {__chunks_[__index]->data(), __chunks_[__index]->size()};
  }

  //! @brief Returns where the stripes are, for a table of the given number of stripes.
  //!
  //! @param[in] __routed_stripes Number of stripes: `__num_stripes()`, or twice as many for the table that the next
  //! doubling produces
  //!
  //! @return The layout for a device ref
  [[nodiscard]] _CCCL_HOST_API __layout_type __layout(__size_type __routed_stripes) const noexcept
  {
    _CCCL_ASSERT(__routed_stripes == __num_stripes() || __routed_stripes == 2 * __num_stripes(),
                 "a ref routes to the stripes of the table or of the table after its next doubling");
    const auto __base_shift = ::cuda::std::countr_zero(__base_stripes_);
    return {__chunk_addresses_.data(), __routed_stripes - 1, __stripe_slots_, __base_shift};
  }

  //! @brief Allocates the chunks that the next doublings add. The table does not change.
  //!
  //! If an allocation fails, the chunks allocated before it are freed.
  //!
  //! @param[in] __stream Stream used for the allocations
  //! @param[in] __mr Memory resource to allocate from
  //! @param[in] __num_doublings Number of doublings, at most `__max_stripe_chunks - __num_chunks()`
  //! @return The chunks, in the order in which they are to be added
  [[nodiscard]] _CCCL_HOST_API __chunk_list
  __allocate_doublings(::cuda::stream_ref __stream, const _MemoryResource& __mr, int __num_doublings) const
  {
    _CCCL_ASSERT(::cuda::in_range(__num_doublings, 0, __max_stripe_chunks - __num_chunks()),
                 "the table cannot have that many chunks");
    __chunk_list __new_chunks;
    auto __num_slots = __capacity();
    for (int __index = 0; __index < __num_doublings; ++__index)
    {
      __new_chunks.push_back(__allocate_chunk(__stream, __mr, __num_slots));
      __num_slots *= 2;
    }
    return __new_chunks;
  }

  //! @brief Queues the write of the address of a chunk to the device.
  //!
  //! @param[in] __stream Stream the write is queued on
  //! @param[in] __index Index of the chunk, smaller than `__max_stripe_chunks`
  //! @param[in] __address Address of the first slot of the chunk
  //!
  //! @throws cuda_error if the device operation fails
  _CCCL_HOST_API void __set_chunk_address(::cuda::stream_ref __stream, int __index, _Slot* __address)
  {
    _CCCL_ASSERT(::cuda::in_range(__index, 0, __max_stripe_chunks - 1),
                 "the table cannot have a chunk with this index");
    _CCCL_TRY_RUNTIME_API(
      CUB_NS_QUALIFIER::DeviceTransform::Fill,
      "cuco: failed to write the address of a chunk",
      __chunk_addresses_.data() + __index,
      1,
      __address,
      __stream);
  }

  //! @brief Adds a chunk, which doubles the number of stripes.
  //!
  //! @param[in] __new_chunk A chunk as large as the table, from `__allocate_doublings`
  _CCCL_HOST_API void __add_chunk(::cuda::std::unique_ptr<__chunk_type> __new_chunk) noexcept
  {
    _CCCL_ASSERT(__num_chunks() < __max_stripe_chunks && __new_chunk->size() == __capacity(),
                 "a doubling adds one chunk as large as the table");
    __chunks_.push_back(::cuda::std::move(__new_chunk));
  }

  //! @brief Replaces the table by another one and frees the old storage.
  //!
  //! @param[in] __stream Stream in whose order the old storage is freed. Its queued work may still use that storage
  //! @param[in] __new_storage Storage of the new table
  _CCCL_HOST_API void __replace(::cuda::stream_ref __stream, __stripe_storage&& __new_storage) noexcept
  {
    for (auto& __chunk : __chunks_)
    {
      __chunk->destroy(__stream);
    }
    __chunk_addresses_.destroy(__stream);
    *this = ::cuda::std::move(__new_storage);
  }
};
} // namespace cuda::experimental::cuco::__dynamic_map

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)
#endif // _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_STRIPE_STORAGE_CUH
