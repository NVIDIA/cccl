//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_DYNAMIC_MAP_REF_CUH
#define _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_DYNAMIC_MAP_REF_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__bit/integral.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__utility/pair.h>
#include <cuda/std/cstdint>
#include <cuda/std/span>

#include <cuda/experimental/__cuco/detail/bitwise_compare.cuh>
#include <cuda/experimental/__cuco/detail/probing_scheme_base.cuh>
#include <cuda/experimental/__cuco/detail/utility/atomic.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_map_ref.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <cooperative_groups.h>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco::__dynamic_map
{
//! @brief Number of bytes that one probe step reads: two cache lines.
inline constexpr int __stride_bytes = 128;

//! @brief Largest number of buffers a map can have.
inline constexpr int __max_num_buffers = 48;

//! @brief Lightweight non-owning reference to the slots of a map.
//!
//! A map has a power of two number of submaps of equal capacity. The submaps live in buffers: buffer 0 holds the first
//! `2^__base_shift_` submaps, and every later buffer holds as many submaps as all buffers before it together, so that a
//! map doubles by adding one buffer.
//!
//! @tparam _Slot Slot type
template <class _Slot>
struct __submap_storage_ref
{
  _Slot* const* __buffers_; //!< Device array with the first slot of every buffer
  ::cuda::std::size_t __submap_mask_; //!< Number of submaps minus one
  ::cuda::std::size_t __submap_capacity_; //!< Number of slots of a submap
  int __base_shift_; //!< Binary logarithm of the number of submaps in buffer 0

#if _CCCL_CUDA_COMPILATION()
  //! @brief Returns the first slot of a submap.
  //!
  //! @param[in] __index Index of the submap, at most `__submap_mask_`
  //!
  //! @return Pointer to the first slot of the submap
  [[nodiscard]] _CCCL_DEVICE_API constexpr _Slot* __submap(::cuda::std::size_t __index) const noexcept
  {
    _CCCL_ASSERT(__index <= __submap_mask_, "the map has no submap with this index");
    // Buffer `j >= 1` begins with submap `2^(__base_shift_ + j - 1)`.
    const auto __buffer = ::cuda::std::bit_width(__index >> __base_shift_);
    const auto __first_submap =
      __buffer == 0 ? ::cuda::std::size_t{0} : ::cuda::std::size_t{1} << (__base_shift_ + __buffer - 1);
    return __buffers_[__buffer] + (__index - __first_submap) * __submap_capacity_;
  }
#endif // _CCCL_CUDA_COMPILATION()
};

//! @brief Hasher that returns a stored hash value for any key.
//!
//! A ref over one submap that is built for one key with this hasher starts probing at the position the stored value
//! selects and does not hash the key again.
struct __prehashed
{
  ::cuda::std::uint64_t __hash_; //!< The value to return

  //! @brief Returns the stored hash value.
  template <class _ProbeKey>
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr ::cuda::std::uint64_t operator()(const _ProbeKey&) const noexcept
  {
    return __hash_;
  }
};

//! @brief The operation of the submap that inserts a pair.
//!
//! One kernel launch must use one mode for all pairs that can reach the same slots: on 16-byte slots an `insert` that
//! meets an `insert_and_find` of the same key can wait forever.
enum class __insert_mode
{
  //! `insert`. Only for the split, which moves distinct keys into submaps that cannot become full.
  __insert,
  //! `insert_and_find`, which distinguishes a key that is present from a full submap.
  __insert_and_find
};

//! @brief Device ref over a map for lookups.
//!
//! For a key it computes the hash once, picks the submap from the low bits of the hash and forwards to a
//! `fixed_capacity_map_ref` over the slots of that submap. Inside the submap the strides are probed by double hashing:
//! the high bits of the hash select the initial stride and the high bits of a multiple of the hash select the step.
//! Neither depends on the number of submaps, so a key keeps its probe sequence when the map doubles.
//!
//! @tparam _Key Key type
//! @tparam _Tp Mapped value type
//! @tparam _KeyEqual Key equality comparator
//! @tparam _Hash Hash function that returns a `cuda::std::uint64_t` whose bits are all uniformly distributed
//! @tparam _CgSize Number of threads that probe for one key. It must divide the probe stride
template <class _Key, class _Tp, class _KeyEqual, class _Hash, int _CgSize>
class __dynamic_map_ref
{
public:
  //! @brief The probe stride: number of slots that one probe step reads.
  static constexpr int __stride = __stride_bytes / static_cast<int>(sizeof(::cuda::std::pair<_Key, _Tp>));
  //! @brief Number of slots that one thread reads per probe step.
  static constexpr int __bucket_size = __stride / _CgSize;

  using __probing_scheme_type _CCCL_NODEBUG = double_hashing<_CgSize, __prehashed, __prehashed>;
  using __submap_ref_type _CCCL_NODEBUG =
    fixed_capacity_map_ref<_Key, _Tp, ::cuda::thread_scope_device, _KeyEqual, __probing_scheme_type, __bucket_size>;

  using key_type    = typename __submap_ref_type::key_type;
  using mapped_type = typename __submap_ref_type::mapped_type;
  using value_type  = typename __submap_ref_type::value_type;
  using size_type   = typename __submap_ref_type::size_type;

  static constexpr int cg_size       = _CgSize;
  static constexpr auto thread_scope = __submap_ref_type::thread_scope;

  using __storage_ref_type _CCCL_NODEBUG = __submap_storage_ref<value_type>;

  //! @brief Constructs the ref.
  //!
  //! @param[in] __storage_ref Reference to the slots
  //! @param[in] __empty_key_sentinel Key of an empty slot
  //! @param[in] __empty_value_sentinel Mapped value of an empty slot
  //! @param[in] __pred Key equality binary callable
  //! @param[in] __hash Hash function
  _CCCL_HOST_DEVICE_API constexpr __dynamic_map_ref(
    const __storage_ref_type& __storage_ref,
    key_type __empty_key_sentinel,
    mapped_type __empty_value_sentinel,
    const _KeyEqual& __pred,
    const _Hash& __hash)
      : __storage_ref_{__storage_ref}
      , __empty_key_sentinel_{__empty_key_sentinel}
      , __empty_value_sentinel_{__empty_value_sentinel}
      , __pred_{__pred}
      , __hash_{__hash}
  {}

  //! @brief Returns the key of an empty slot.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr key_type empty_key_sentinel() const noexcept
  {
    return __empty_key_sentinel_;
  }

  //! @brief Returns the mapped value of an empty slot.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr mapped_type empty_value_sentinel() const noexcept
  {
    return __empty_value_sentinel_;
  }

  //! @brief Returns the reference to the slots.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __storage_ref_type __storage_ref() const noexcept
  {
    return __storage_ref_;
  }

  //! @brief Returns the number of strides of a submap.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr size_type __num_strides() const noexcept
  {
    return __storage_ref_.__submap_capacity_ / size_type{__stride};
  }

#if _CCCL_CUDA_COMPILATION()
  //! @brief Returns the hash of a key. Its low bits select the submap of the key.
  //!
  //! @param[in] __key Key to hash
  //!
  //! @return The hash value
  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint64_t __hash(const key_type& __key) const noexcept
  {
    return __hash_(__key);
  }

  //! @brief Returns the initial stride of the probe sequence of a key.
  //!
  //! @param[in] __key_hash Hash of the key
  //!
  //! @return Index of the stride in the submap
  [[nodiscard]] _CCCL_DEVICE_API constexpr size_type __initial_stride(::cuda::std::uint64_t __key_hash) const noexcept
  {
    // What `double_hashing::make_iterator` computes from the first hasher of `__submap_ref`.
    return detail::__hash_to_index(__key_hash, __num_strides());
  }

  //! @brief Returns a ref over the submap of a key that probes from the stride the hash of the key selects.
  //!
  //! @param[in] __key Key that the ref is used for
  //!
  //! @return The ref. It must not be used for another key
  [[nodiscard]] _CCCL_DEVICE_API __submap_ref_type __submap_ref(const key_type& __key) const noexcept
  {
    // Any odd constant with well mixed bits does: the high bits of the product select the step.
    constexpr ::cuda::std::uint64_t __step_hash_multiplier = 0x9E3779B97F4A7C15ull;

    const auto __key_hash = __hash(__key);
    return __submap_ref_type{
      empty_key<_Key>{__empty_key_sentinel_},
      empty_value<_Tp>{__empty_value_sentinel_},
      __pred_,
      __probing_scheme_type{__prehashed{__key_hash}, __prehashed{__key_hash * __step_hash_multiplier}},
      ::cuda::std::span<value_type>{
        __storage_ref_.__submap(__key_hash & __storage_ref_.__submap_mask_), __storage_ref_.__submap_capacity_}};
  }

  //! @brief Indicates whether a key is present, with a single thread.
  //!
  //! @param[in] __key Key to look up
  //!
  //! @return Whether the key is present
  [[nodiscard]] _CCCL_DEVICE_API bool contains(key_type __key) const noexcept
  {
    static_assert(cg_size == 1, "A single thread looks a key up only in a map whose probing scheme has one thread");
    return __submap_ref(__key).contains(__key);
  }

  //! @brief Indicates whether a key is present, with a cooperative group.
  //!
  //! @tparam _ParentCG Type of parent cooperative group
  //!
  //! @param[in] __group The cooperative group that looks the key up
  //! @param[in] __key Key to look up, the same in all threads of the group
  //!
  //! @return Whether the key is present
  template <class _ParentCG>
  [[nodiscard]] _CCCL_DEVICE_API bool
  contains(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, key_type __key) const noexcept
  {
    return __submap_ref(__key).contains(__group, __key);
  }
#endif // _CCCL_CUDA_COMPILATION()

private:
  __storage_ref_type __storage_ref_;
  key_type __empty_key_sentinel_;
  mapped_type __empty_value_sentinel_;
  _KeyEqual __pred_;
  _Hash __hash_;
};

//! @brief Device ref over a map for inserts.
//!
//! It has the members the insert kernels use. A key can only go into its own submap.
//!
//! @tparam _Mode The operation of the submap that inserts a pair
//! @tparam _Ref `__dynamic_map_ref` over the map
template <__insert_mode _Mode, class _Ref>
class __dynamic_map_insert_ref
{
public:
  using key_type   = typename _Ref::key_type;
  using value_type = typename _Ref::value_type;
  using size_type  = typename _Ref::size_type;

  static constexpr auto cg_size      = _Ref::cg_size;
  static constexpr auto thread_scope = _Ref::thread_scope;

  //! @brief Constructs the ref.
  //!
  //! @param[in] __ref Ref over the map
  //! @param[in] __submap_is_full Device word that is set to 1 if a submap is full; not used by the `__insert` mode
  _CCCL_HOST_DEVICE_API constexpr __dynamic_map_insert_ref(const _Ref& __ref, size_type* __submap_is_full)
      : __ref_{__ref}
      , __submap_is_full_{__submap_is_full}
  {}

  //! @brief Returns the ref over the map.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _Ref __ref() const
  {
    return __ref_;
  }

#if _CCCL_CUDA_COMPILATION()
  //! @brief Inserts a pair with a single thread.
  //!
  //! @pre For `__insert_and_find` the mapped value differs from the empty value sentinel.
  //!
  //! @param[in] __value Pair to insert
  //!
  //! @return `true` if the key was not present and is stored now
  _CCCL_DEVICE_API bool insert(value_type __value) noexcept
  {
    static_assert(cg_size == 1, "A single thread inserts only into a map whose probing scheme has one thread");
    return __insert(__value);
  }

  //! @brief Inserts a pair with a cooperative group.
  //!
  //! @pre For `__insert_and_find` the mapped value differs from the empty value sentinel.
  //!
  //! @tparam _ParentCG Type of parent cooperative group
  //!
  //! @param[in] __group The cooperative group that inserts the pair
  //! @param[in] __value Pair to insert, the same in all threads of the group
  //!
  //! @return `true` if the key was not present and is stored now
  template <class _ParentCG>
  _CCCL_DEVICE_API bool
  insert(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, value_type __value) noexcept
  {
    if constexpr (cg_size == 1)
    {
      // nvcc 12.0 does not compile the group insert of one thread over a stride of 64 slots within half an hour.
      return __insert(__value);
    }
    else
    {
      return __insert(__value, __group);
    }
  }
#endif // _CCCL_CUDA_COMPILATION()

private:
  _Ref __ref_;
  size_type* __submap_is_full_;

#if _CCCL_CUDA_COMPILATION()
  //! @brief Inserts a pair into its submap with the given cooperative group, or with a single thread if none is given.
  template <class... _Group>
  _CCCL_DEVICE_API bool __insert(value_type __value, _Group... __group) noexcept
  {
    auto __submap_ref = __ref_.__submap_ref(__value.first);
    if constexpr (_Mode == __insert_mode::__insert)
    {
      return __submap_ref.insert(__group..., __value);
    }
    else
    {
      _CCCL_ASSERT(!detail::__bitwise_compare(__value.second, __submap_ref.empty_value_sentinel()),
                   "mapped values must differ from the empty value sentinel");
      const auto [__slot, __inserted] = __submap_ref.insert_and_find(__group..., __value);
      if (_CCCL_BUILTIN_EXPECT(__slot == __submap_ref.end(), 0))
      {
        if (((__group.thread_rank() == 0) && ...))
        {
          detail::__atomic_store(__submap_is_full_, size_type{1});
        }
        return false;
      }
      return __inserted;
    }
  }
#endif // _CCCL_CUDA_COMPILATION()
};
} // namespace cuda::experimental::cuco::__dynamic_map

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_DYNAMIC_MAP_REF_CUH
