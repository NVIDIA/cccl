//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_STRIPE_REF_CUH
#define _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_STRIPE_REF_CUH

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
#include <cuda/experimental/__cuco/detail/utility/cuda.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_map_ref.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <cooperative_groups.h>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco::__dynamic_map
{
//! @brief Number of bytes that one probe step reads: two cache lines.
inline constexpr int __window_bytes = 128;

//! @brief Largest number of chunks a table can have.
inline constexpr int __max_stripe_chunks = 48;

//! @brief Odd constant the hash of a key is multiplied with to get the hash that selects its probe step.
inline constexpr ::cuda::std::uint64_t __step_hash_multiplier = 0x9E3779B97F4A7C15ull;

//! @brief Where the stripes of a table are.
//!
//! A table is a power of two number of stripes of equal size. The stripes live in chunks: chunk 0 holds the first
//! `2^__base_shift_` stripes, and every later chunk holds as many stripes as all chunks before it together, so that a
//! table doubles by adding one chunk.
//!
//! @tparam _Slot Slot type
template <class _Slot>
struct __stripe_layout
{
  _Slot* const* __chunks_; //!< Device array with the first slot of every chunk
  ::cuda::std::size_t __stripe_mask_; //!< Number of stripes minus one
  ::cuda::std::size_t __stripe_slots_; //!< Number of slots of a stripe
  int __base_shift_; //!< Binary logarithm of the number of stripes in chunk 0

#if _CCCL_CUDA_COMPILATION()
  //! @brief Returns the first slot of the stripe with the given index, which is at most `__stripe_mask_`.
  [[nodiscard]] _CCCL_DEVICE_API constexpr _Slot* __stripe(::cuda::std::size_t __index) const noexcept
  {
    _CCCL_ASSERT(__index <= __stripe_mask_, "the table has no stripe with this index");
    // Chunk `j >= 1` begins with stripe `2^(__base_shift_ + j - 1)`.
    const auto __chunk = ::cuda::std::bit_width(__index >> __base_shift_);
    const auto __first_stripe =
      __chunk == 0 ? ::cuda::std::size_t{0} : ::cuda::std::size_t{1} << (__base_shift_ + __chunk - 1);
    return __chunks_[__chunk] + (__index - __first_stripe) * __stripe_slots_;
  }
#endif // _CCCL_CUDA_COMPILATION()
};

//! @brief Hasher that returns a stored hash value for any key.
//!
//! A ref over one stripe that is built for one key with this hasher starts probing at the position the stored value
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

//! @brief Whether the `insert` of a device ref reports a full stripe.
enum class __insert_flavor
{
  //! `insert` of the stripe. Only for the split, which moves distinct keys into stripes that cannot become full.
  __plain,
  //! `insert_and_find` of the stripe: a key that is present is found and not counted, and a full stripe sets the
  //! overflow word.
  __checked
};

#if _CCCL_CUDA_COMPILATION()
//! @brief Inserts a pair into one stripe with a cooperative group.
//!
//! One kernel launch must use one flavor for all rows that can reach the same slots: on 16-byte slots a plain insert
//! that meets an `insert_and_find` of the same key can wait forever.
//!
//! @pre For `__checked` the mapped value differs from the empty value sentinel.
//!
//! @tparam _Flavor Insert flavor
//! @tparam _PartRef `fixed_capacity_map_ref` over the slots of the stripe
//! @tparam _Tile Cooperative group of `_PartRef::cg_size` threads
//!
//! @param[in] __part Ref over the stripe the key belongs to
//! @param[in] __tile The cooperative group; all of its threads make this call with the same arguments
//! @param[in] __value Pair to insert
//! @param[out] __overflow Word that is set to 1 if the stripe is full; not used by `__plain`
//! @return `true` if the key was not present and is stored now
template <__insert_flavor _Flavor, class _PartRef, class _Tile>
_CCCL_DEVICE_API bool __insert_with(
  _PartRef __part, _Tile __tile, typename _PartRef::value_type __value, ::cuda::std::size_t* __overflow) noexcept
{
  static_assert(detail::__tile_size_v<_Tile> == _PartRef::cg_size,
                "The cooperative group must have as many threads as the probing scheme of the stripe");
  if constexpr (_Flavor == __insert_flavor::__plain)
  {
    return __part.insert(__tile, __value);
  }
  else
  {
    _CCCL_ASSERT(!detail::__bitwise_compare(__value.second, __part.empty_value_sentinel()),
                 "mapped values must differ from the empty value sentinel");
    const auto [__slot, __inserted] = __part.insert_and_find(__tile, __value);
    if (_CCCL_BUILTIN_EXPECT(__slot == __part.end(), 0))
    {
      if (__tile.thread_rank() == 0)
      {
        detail::__atomic_store(__overflow, ::cuda::std::size_t{1});
      }
      return false;
    }
    return __inserted;
  }
}

//! @brief Inserts a pair into one stripe with a single thread.
//!
//! @pre For `__checked` the mapped value differs from the empty value sentinel.
//!
//! @tparam _Flavor Insert flavor
//! @tparam _PartRef `fixed_capacity_map_ref` over the slots of the stripe, with `cg_size == 1`
//!
//! @param[in] __part Ref over the stripe the key belongs to
//! @param[in] __value Pair to insert
//! @param[out] __overflow Word that is set to 1 if the stripe is full; not used by `__plain`
//! @return `true` if the key was not present and is stored now
template <__insert_flavor _Flavor, class _PartRef>
_CCCL_DEVICE_API bool
__insert_with(_PartRef __part, typename _PartRef::value_type __value, ::cuda::std::size_t* __overflow) noexcept
{
  static_assert(_PartRef::cg_size == 1,
                "A single thread inserts only into a stripe whose probing scheme has one thread");
  if constexpr (_Flavor == __insert_flavor::__plain)
  {
    return __part.insert(__value);
  }
  else
  {
    _CCCL_ASSERT(!detail::__bitwise_compare(__value.second, __part.empty_value_sentinel()),
                 "mapped values must differ from the empty value sentinel");
    const auto [__slot, __inserted] = __part.insert_and_find(__value);
    if (_CCCL_BUILTIN_EXPECT(__slot == __part.end(), 0))
    {
      detail::__atomic_store(__overflow, ::cuda::std::size_t{1});
      return false;
    }
    return __inserted;
  }
}
#endif // _CCCL_CUDA_COMPILATION()

//! @brief Device ref over a striped table for lookups.
//!
//! For a key it computes the hash once, picks the stripe from the low bits of the hash and forwards to a
//! `fixed_capacity_map_ref` over the slots of that stripe. Inside the stripe the windows are probed by double hashing:
//! the high bits of the hash select the first window and the high bits of a multiple of the hash select the step.
//! Neither depends on the number of stripes, so a key keeps its probe sequence when the table doubles.
//!
//! @tparam _Key Key type
//! @tparam _Tp Mapped value type
//! @tparam _KeyEqual Key equality comparator
//! @tparam _Hash Hash function that returns a `cuda::std::uint64_t` whose bits are all uniformly distributed
//! @tparam _CgSize Number of threads that probe for one key
//! @tparam _BucketSize Number of slots each of them reads per probe step
template <class _Key, class _Tp, class _KeyEqual, class _Hash, int _CgSize, int _BucketSize>
class __stripe_ref
{
public:
  using key_type    = _Key;
  using mapped_type = _Tp;
  using value_type  = ::cuda::std::pair<_Key, _Tp>;
  using size_type   = ::cuda::std::size_t;

  static constexpr int cg_size       = _CgSize;
  static constexpr auto thread_scope = ::cuda::thread_scope_device;

  //! @brief Number of slots that one probe step reads.
  static constexpr int __window_slots = _CgSize * _BucketSize;

  using __layout_type _CCCL_NODEBUG         = __stripe_layout<value_type>;
  using __probing_scheme_type _CCCL_NODEBUG = double_hashing<_CgSize, __prehashed, __prehashed>;
  using __part_type _CCCL_NODEBUG =
    fixed_capacity_map_ref<_Key, _Tp, ::cuda::thread_scope_device, _KeyEqual, __probing_scheme_type, _BucketSize>;

  //! @brief Constructs the ref.
  //!
  //! @param[in] __layout Where the stripes are
  //! @param[in] __empty_key_sentinel Key of an empty slot
  //! @param[in] __empty_value_sentinel Mapped value of an empty slot
  //! @param[in] __pred Key equality binary callable
  //! @param[in] __hash Hash function
  _CCCL_HOST_DEVICE_API constexpr __stripe_ref(
    const __layout_type& __layout,
    key_type __empty_key_sentinel,
    mapped_type __empty_value_sentinel,
    const _KeyEqual& __pred,
    const _Hash& __hash)
      : __layout_{__layout}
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

  //! @brief Returns where the stripes are.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __layout_type __layout() const noexcept
  {
    return __layout_;
  }

  //! @brief Returns the number of windows of a stripe.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr size_type __stripe_windows() const noexcept
  {
    return __layout_.__stripe_slots_ / size_type{__window_slots};
  }

#if _CCCL_CUDA_COMPILATION()
  //! @brief Returns the hash of a key. Its low bits select the stripe of the key.
  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint64_t __hash(const key_type& __key) const noexcept
  {
    return __hash_(__key);
  }

  //! @brief Returns the window of its stripe that the probe sequence of a key with the given hash begins with.
  [[nodiscard]] _CCCL_DEVICE_API constexpr size_type __first_window(::cuda::std::uint64_t __key_hash) const noexcept
  {
    // What `double_hashing::make_iterator` computes from the first hasher of `__part`.
    return detail::__hash_to_index(__key_hash, __stripe_windows());
  }

  //! @brief Returns a ref over the stripe of a key that probes from the window the hash of the key selects.
  [[nodiscard]] _CCCL_DEVICE_API __part_type __part(const key_type& __key) const noexcept
  {
    const auto __key_hash = __hash(__key);
    return __part_type{
      empty_key<_Key>{__empty_key_sentinel_},
      empty_value<_Tp>{__empty_value_sentinel_},
      __pred_,
      __probing_scheme_type{__prehashed{__key_hash}, __prehashed{__key_hash * __step_hash_multiplier}},
      ::cuda::std::span<value_type>{
        __layout_.__stripe(__key_hash & __layout_.__stripe_mask_), __layout_.__stripe_slots_}};
  }

  //! @brief Indicates whether a key is present, with a single thread.
  [[nodiscard]] _CCCL_DEVICE_API bool contains(key_type __key) const noexcept
  {
    static_assert(cg_size == 1, "A single thread looks a key up only in a table whose probing scheme has one thread");
    return __part(__key).contains(__key);
  }

  //! @brief Indicates whether a key is present, with a cooperative group whose threads all pass the same key.
  template <class _ParentCG>
  [[nodiscard]] _CCCL_DEVICE_API bool
  contains(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, key_type __key) const noexcept
  {
    return __part(__key).contains(__group, __key);
  }
#endif // _CCCL_CUDA_COMPILATION()

private:
  __layout_type __layout_;
  key_type __empty_key_sentinel_;
  mapped_type __empty_value_sentinel_;
  _KeyEqual __pred_;
  _Hash __hash_;
};

//! @brief Device ref over a striped table whose `insert` has a chosen flavor.
//!
//! It has the members the insert kernels use. A key can only go into its own stripe.
//!
//! @tparam _Flavor Insert flavor
//! @tparam _StripeRef `__stripe_ref` over the table
template <__insert_flavor _Flavor, class _StripeRef>
class __stripe_insert_ref
{
public:
  using key_type   = typename _StripeRef::key_type;
  using value_type = typename _StripeRef::value_type;
  using size_type  = typename _StripeRef::size_type;

  static constexpr auto cg_size      = _StripeRef::cg_size;
  static constexpr auto thread_scope = _StripeRef::thread_scope;

  //! @brief Constructs the ref.
  //!
  //! @param[in] __stripes Ref over the table
  //! @param[in] __overflow Device word that is set to 1 if a stripe is full; not used by the `__plain` flavor
  _CCCL_HOST_DEVICE_API constexpr __stripe_insert_ref(const _StripeRef& __stripes, size_type* __overflow)
      : __stripes_{__stripes}
      , __overflow_{__overflow}
  {}

  //! @brief Returns the ref over the table.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _StripeRef __stripes() const
  {
    return __stripes_;
  }

#if _CCCL_CUDA_COMPILATION()
  //! @brief Inserts a pair with a single thread and returns whether its key was not present.
  _CCCL_DEVICE_API bool insert(value_type __value) noexcept
  {
    return __insert_with<_Flavor>(__stripes_.__part(__value.first), __value, __overflow_);
  }

  //! @brief Inserts a pair with a cooperative group whose threads all pass the same pair and returns whether its key
  //! was not present.
  template <class _ParentCG>
  _CCCL_DEVICE_API bool
  insert(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, value_type __value) noexcept
  {
    if constexpr (cg_size == 1)
    {
      // nvcc 12.0 does not compile the group insert of one thread over a window of 64 slots within half an hour.
      return insert(__value);
    }
    else
    {
      return __insert_with<_Flavor>(__stripes_.__part(__value.first), __group, __value, __overflow_);
    }
  }
#endif // _CCCL_CUDA_COMPILATION()

private:
  _StripeRef __stripes_;
  size_type* __overflow_;
};
} // namespace cuda::experimental::cuco::__dynamic_map

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_STRIPE_REF_CUH
