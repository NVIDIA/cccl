//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_SUBMAP_STORAGE_CUH
#define _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_SUBMAP_STORAGE_CUH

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

#  include <cuda/experimental/__cuco/detail/dynamic_map/dynamic_map_ref.cuh>

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco::__dynamic_map
{
//! @brief The slots of a map: its buffers and the device array of their addresses.
//!
//! Buffer 0 holds the submaps the map began with. A doubling adds one buffer that is as large as the map, so buffer
//! `j >= 1` holds as many submaps as the buffers before it together. No buffer is replaced or freed while the map
//! lives.
//!
//! @tparam _Slot Slot type
//! @tparam _MemoryResource Memory resource for device storage
template <class _Slot, class _MemoryResource>
class __submap_storage
{
public:
  using __size_type _CCCL_NODEBUG        = ::cuda::std::size_t;
  using __storage_ref_type _CCCL_NODEBUG = __submap_storage_ref<_Slot>;
  using __buffer_type _CCCL_NODEBUG      = ::cuda::device_buffer<_Slot>;
  using __buffer_list _CCCL_NODEBUG =
    ::cuda::std::inplace_vector<::cuda::std::unique_ptr<__buffer_type>, __max_num_buffers>;

private:
  __size_type __base_submaps_;
  __size_type __submap_capacity_;
  // Element `j` is the address of the first slot of buffer `j`.
  ::cuda::device_buffer<_Slot*> __buffer_addresses_;
  __buffer_list __buffers_;

  //! @brief Returns the number of submaps in a buffer.
  //!
  //! @param[in] __index Index of the buffer
  //!
  //! @return The number of submaps
  [[nodiscard]] _CCCL_HOST_API __size_type __buffer_submaps(int __index) const noexcept
  {
    return __index == 0 ? __base_submaps_ : __base_submaps_ << (__index - 1);
  }

  //! @brief Allocates a buffer, whose slots are not initialized.
  //!
  //! The buffer is aligned to the probe stride, so that a probe step reads whole cache lines.
  //!
  //! @param[in] __stream Stream used for the allocation
  //! @param[in] __mr Memory resource to allocate from
  //! @param[in] __num_slots Number of slots
  //!
  //! @return The buffer
  [[nodiscard]] _CCCL_HOST_API static ::cuda::std::unique_ptr<__buffer_type>
  __allocate_buffer(::cuda::stream_ref __stream, const _MemoryResource& __mr, __size_type __num_slots)
  {
    return ::cuda::std::make_unique<__buffer_type>(
      __stream,
      __mr,
      __num_slots,
      ::cuda::no_init,
      ::cuda::std::execution::prop<::cuda::allocation_alignment_t, __size_type>{
        ::cuda::allocation_alignment, __stride_bytes});
  }

public:
  //! @brief Allocates the buffers of a map and queues their initialization: every slot becomes empty and the
  //! addresses of the buffers are written to the device.
  //!
  //! @param[in] __stream Stream used for the allocations and the initialization
  //! @param[in] __mr Memory resource to allocate from
  //! @param[in] __base_submaps Number of submaps in buffer 0, a power of two
  //! @param[in] __submap_capacity Number of slots of a submap
  //! @param[in] __num_buffers Number of buffers, in `[1, __max_num_buffers]`
  //! @param[in] __empty_slot_sentinel Content of an empty slot
  //!
  //! @throws cuda_error if a device operation fails
  _CCCL_HOST_API __submap_storage(
    ::cuda::stream_ref __stream,
    const _MemoryResource& __mr,
    __size_type __base_submaps,
    __size_type __submap_capacity,
    int __num_buffers,
    const _Slot& __empty_slot_sentinel)
      : __base_submaps_{__base_submaps}
      , __submap_capacity_{__submap_capacity}
      , __buffer_addresses_{__stream, __mr, __max_num_buffers, ::cuda::no_init}
  {
    _CCCL_ASSERT(::cuda::is_power_of_two(__base_submaps), "the number of submaps in buffer 0 must be a power of two");
    _CCCL_ASSERT(::cuda::in_range(__num_buffers, 1, __max_num_buffers), "the number of buffers is out of range");
    for (int __index = 0; __index < __num_buffers; ++__index)
    {
      __buffers_.push_back(__allocate_buffer(__stream, __mr, __buffer_submaps(__index) * __submap_capacity));
    }
    for (int __index = 0; __index < __num_buffers; ++__index)
    {
      const auto __slots = __buffer_slots(__index);
      _CCCL_TRY_RUNTIME_API(
        CUB_NS_QUALIFIER::DeviceTransform::Fill,
        "cuco: failed to initialize slot storage",
        __slots.data(),
        __slots.size(),
        __empty_slot_sentinel,
        __stream);
      __set_buffer_address(__stream, __index, __slots.data());
    }
  }

  __submap_storage(const __submap_storage&)                           = delete;
  __submap_storage& operator=(const __submap_storage&)                = delete;
  _CCCL_HIDE_FROM_ABI __submap_storage(__submap_storage&&)            = default;
  _CCCL_HIDE_FROM_ABI __submap_storage& operator=(__submap_storage&&) = default;

  // A non-defaulted destructor keeps owning storage destruction host-only under NVCC.
  _CCCL_HOST_API ~__submap_storage() {} // NOLINT(modernize-use-equals-default)

  //! @brief Returns the number of buffers.
  [[nodiscard]] _CCCL_HOST_API int __num_buffers() const noexcept
  {
    return static_cast<int>(__buffers_.size());
  }

  //! @brief Returns the number of submaps in buffer 0.
  [[nodiscard]] _CCCL_HOST_API __size_type __base_submaps() const noexcept
  {
    return __base_submaps_;
  }

  //! @brief Returns the number of slots of a submap.
  [[nodiscard]] _CCCL_HOST_API __size_type __submap_capacity() const noexcept
  {
    return __submap_capacity_;
  }

  //! @brief Returns the number of submaps.
  [[nodiscard]] _CCCL_HOST_API __size_type __num_submaps() const noexcept
  {
    return __base_submaps_ << (__num_buffers() - 1);
  }

  //! @brief Returns the number of slots.
  [[nodiscard]] _CCCL_HOST_API __size_type __capacity() const noexcept
  {
    return __num_submaps() * __submap_capacity_;
  }

  //! @brief Returns the slots of a buffer.
  //!
  //! @param[in] __index Index of the buffer, smaller than `__num_buffers()`
  //!
  //! @return The slots
  [[nodiscard]] _CCCL_HOST_API ::cuda::std::span<_Slot> __buffer_slots(int __index) const noexcept
  {
    _CCCL_ASSERT(::cuda::in_range(__index, 0, __num_buffers() - 1), "the map has no buffer with this index");
    return {__buffers_[__index]->data(), __buffers_[__index]->size()};
  }

  //! @brief Returns a storage ref for a map with the given number of submaps.
  //!
  //! @param[in] __n Number of submaps: `__num_submaps()`, or twice as many for the map that the next doubling
  //! produces
  //!
  //! @return The storage ref
  [[nodiscard]] _CCCL_HOST_API __storage_ref_type __storage_ref(__size_type __n) const noexcept
  {
    _CCCL_ASSERT(__n == __num_submaps() || __n == 2 * __num_submaps(),
                 "a storage ref covers the submaps of the map before or after its next doubling");
    const auto __base_shift = ::cuda::std::countr_zero(__base_submaps_);
    return {__buffer_addresses_.data(), __n - 1, __submap_capacity_, __base_shift};
  }

  //! @brief Allocates the buffers that the next doublings add. The map does not change.
  //!
  //! If an allocation fails, the buffers allocated before it are freed.
  //!
  //! @param[in] __stream Stream used for the allocations
  //! @param[in] __mr Memory resource to allocate from
  //! @param[in] __num_doublings Number of doublings, at most `__max_num_buffers - __num_buffers()`
  //! @return The buffers, in the order in which they are to be added
  [[nodiscard]] _CCCL_HOST_API __buffer_list
  __allocate_doublings(::cuda::stream_ref __stream, const _MemoryResource& __mr, int __num_doublings) const
  {
    _CCCL_ASSERT(::cuda::in_range(__num_doublings, 0, __max_num_buffers - __num_buffers()),
                 "the map cannot have that many buffers");
    __buffer_list __new_buffers;
    auto __num_slots = __capacity();
    for (int __index = 0; __index < __num_doublings; ++__index)
    {
      __new_buffers.push_back(__allocate_buffer(__stream, __mr, __num_slots));
      __num_slots *= 2;
    }
    return __new_buffers;
  }

  //! @brief Queues the write of the address of a buffer to the device.
  //!
  //! @param[in] __stream Stream the write is queued on
  //! @param[in] __index Index of the buffer, smaller than `__max_num_buffers`
  //! @param[in] __address Address of the first slot of the buffer
  //!
  //! @throws cuda_error if the device operation fails
  _CCCL_HOST_API void __set_buffer_address(::cuda::stream_ref __stream, int __index, _Slot* __address)
  {
    _CCCL_ASSERT(::cuda::in_range(__index, 0, __max_num_buffers - 1), "the map cannot have a buffer with this index");
    _CCCL_TRY_RUNTIME_API(
      CUB_NS_QUALIFIER::DeviceTransform::Fill,
      "cuco: failed to write the address of a buffer",
      __buffer_addresses_.data() + __index,
      1,
      __address,
      __stream);
  }

  //! @brief Adds a buffer, which doubles the number of submaps.
  //!
  //! @param[in] __new_buffer A buffer as large as the map, from `__allocate_doublings`
  _CCCL_HOST_API void __add_buffer(::cuda::std::unique_ptr<__buffer_type> __new_buffer) noexcept
  {
    _CCCL_ASSERT(__num_buffers() < __max_num_buffers && __new_buffer->size() == __capacity(),
                 "a doubling adds one buffer as large as the map");
    __buffers_.push_back(::cuda::std::move(__new_buffer));
  }

  //! @brief Replaces the storage by another one and frees the old one.
  //!
  //! @param[in] __stream Stream in whose order the old storage is freed. Its queued work may still use that storage
  //! @param[in] __new_storage The new storage
  _CCCL_HOST_API void __replace(::cuda::stream_ref __stream, __submap_storage&& __new_storage) noexcept
  {
    for (auto& __buffer : __buffers_)
    {
      __buffer->destroy(__stream);
    }
    __buffer_addresses_.destroy(__stream);
    *this = ::cuda::std::move(__new_storage);
  }
};
} // namespace cuda::experimental::cuco::__dynamic_map

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)
#endif // _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_SUBMAP_STORAGE_CUH
