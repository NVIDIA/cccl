//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DYNAMIC_MAP_CUH
#define _CUDAX___CUCO_DYNAMIC_MAP_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && !_CCCL_COMPILER(NVRTC)

#  include <cuda/__cmath/ceil_div.h>
#  include <cuda/__cmath/pow2.h>
#  include <cuda/__functional/hash.h>
#  include <cuda/__hierarchy/level_dimensions.h>
#  include <cuda/__launch/configuration.h>
#  include <cuda/__launch/launch.h>
#  include <cuda/__memory_pool/device_memory_pool.h>
#  include <cuda/__numeric/mul_overflow.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/__type_traits/is_bitwise_comparable.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__bit/integral.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__exception/exception_macros.h>
#  include <cuda/std/__exception/throw_error.h>
#  include <cuda/std/__functional/operations.h>
#  include <cuda/std/__iterator/distance.h>
#  include <cuda/std/__limits/numeric_limits.h>
#  include <cuda/std/__type_traits/is_constructible.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__utility/declval.h>
#  include <cuda/std/__utility/move.h>
#  include <cuda/std/__utility/pair.h>
#  include <cuda/std/cstdint>

#  include <cuda/experimental/__cuco/capacity.cuh>
#  include <cuda/experimental/__cuco/detail/dynamic_map/insert_state.cuh>
#  include <cuda/experimental/__cuco/detail/dynamic_map/kernels.cuh>
#  include <cuda/experimental/__cuco/detail/dynamic_map/stripe_ref.cuh>
#  include <cuda/experimental/__cuco/detail/dynamic_map/stripe_storage.cuh>
#  include <cuda/experimental/__cuco/detail/prime.cuh>
#  include <cuda/experimental/__cuco/types.cuh>

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco
{
//! @brief A GPU-accelerated, unordered, associative container of key-value pairs with unique keys that grows on
//! demand.
//!
//! The map owns device slot storage and supports bulk host operations. It grows by doubling its capacity. A bulk
//! insert grows the map before it inserts pairs that the map might not have room for within its load limit, so the
//! map can also grow when the keys of those pairs are already present. A growth of a map that holds pairs allocates
//! the slots it adds and frees nothing, so the memory in use while the map grows is that of the grown map. A map that
//! holds no pair gets new storage instead. Its old storage is freed once the new one is allocated, so that a failed
//! allocation leaves the map as it was.
//!
//! The slots are divided into stripes of equal size, and a key is only ever stored in the stripe that its hash
//! selects. If a stripe is full although the map is less than half as full as its load limit, the keys are not spread
//! by the hash: they arrive in the slot order of another map with the same seed, or the hash ignores part of the key.
//! The map then rebuilds itself once with another seed, which holds a second set of slots for the duration of the
//! rebuild, and grows if that does not help.
//!
//! @note Concurrent calls on one map are not supported.
//! @note Construction enqueues initialization on the supplied stream. Operations on other streams must wait for
//! initialization and any conflicting earlier work to complete.
//! @note Device memory is freed in the order of the stream it was allocated on or, when a call replaces the storage,
//! of the stream of that call. Every stream passed to the map must outlive it.
//!
//! @tparam _Key Key type of size 1, 2, 4, or 8 bytes. Requires `cuda::is_bitwise_comparable_v<_Key>`
//! @tparam _Tp Mapped value type of size 1, 2, 4, or 8 bytes. Requires `cuda::is_bitwise_comparable_v<_Tp>`; use
//! `CUDAX_CUCO_DECLARE_BITWISE_COMPARABLE` to explicitly opt in when safe. The size of a key-value pair must be a
//! power of two, and a pair of at most 8 bytes must have no padding bytes
//! @tparam _KeyEqual Key equality comparator
//! @tparam _Hash Hash function. It must be constructible from a `cuda::std::uint64_t` seed and return a
//! `cuda::std::uint64_t` whose bits are all uniformly distributed: the map uses the low and the high bits. The map
//! constructs its hash functions itself, from the seed given to the constructor or from seeds that it draws
//! @tparam _CgSize Number of threads that handle one key. It must divide the number of slots that one probe step
//! reads, which is 128 divided by the size of a key-value pair
//! @tparam _MemoryResource Memory resource for device storage
template <class _Key,
          class _Tp,
          class _KeyEqual       = ::cuda::std::equal_to<_Key>,
          class _Hash           = ::cuda::hash<_Key>,
          int _CgSize           = 4,
          class _MemoryResource = ::cuda::device_memory_pool_ref>
class dynamic_map
{
public:
  using key_type    = _Key; ///< Key type
  using mapped_type = _Tp; ///< Mapped value type
  using value_type  = ::cuda::std::pair<_Key, _Tp>; ///< Key-value pair type
  using size_type   = ::cuda::std::size_t; ///< Size type
  using key_equal   = _KeyEqual; ///< Key equality comparator type
  using hasher      = _Hash; ///< Hash function type

private:
  // The slots that one probe step reads, with `_CgSize` threads.
  static constexpr int __window_slots = __dynamic_map::__window_bytes / static_cast<int>(sizeof(value_type));
  static constexpr int __bucket_size  = __window_slots / _CgSize;
  // Smallest number of windows of a stripe. A stripe has less than about twice as many.
  static constexpr int __min_stripe_windows = 503;
  // Number of threads of a block of the split kernel. A thread splits one window of a stripe.
  static constexpr int __split_block_size = 1024;

  using __ref_type _CCCL_NODEBUG     = __dynamic_map::__stripe_ref<_Key, _Tp, _KeyEqual, _Hash, _CgSize, __bucket_size>;
  using __storage_type _CCCL_NODEBUG = __dynamic_map::__stripe_storage<value_type, _MemoryResource>;
  using __state_type _CCCL_NODEBUG   = __dynamic_map::__insert_state<_MemoryResource>;
  template <__dynamic_map::__insert_flavor _Flavor>
  using __insert_ref_type _CCCL_NODEBUG = __dynamic_map::__stripe_insert_ref<_Flavor, __ref_type>;

  static_assert(sizeof(_Key) <= 8 && ::cuda::is_power_of_two(sizeof(_Key)),
                "Key type size must be 1, 2, 4, or 8 bytes");
  static_assert(::cuda::is_bitwise_comparable_v<_Key>,
                "Key type must have unique object representations or have been explicitly declared as safe for "
                "bitwise comparison via specialization of cuda::is_bitwise_comparable_v<Key>.");
  static_assert(sizeof(_Tp) <= 8 && ::cuda::is_power_of_two(sizeof(_Tp)),
                "Mapped type size must be 1, 2, 4, or 8 bytes");
  static_assert(::cuda::is_power_of_two(sizeof(value_type)), "The size of a key-value pair must be a power of two");
  // A pair of at most 8 bytes is compared and exchanged as one word, padding bytes included.
  static_assert(sizeof(value_type) > 8 || sizeof(value_type) == sizeof(_Key) + sizeof(_Tp),
                "A key-value pair of at most 8 bytes must have no padding bytes");
  static_assert(_CgSize > 0 && __window_slots % _CgSize == 0,
                "The cooperative group size must divide the number of slots that one probe step reads");
  static_assert(detail::__next_prime(::cuda::std::uint64_t{2} * __min_stripe_windows) <= __split_block_size,
                "A stripe must not have more probe windows than a block of the split kernel has threads");
  static_assert(::cuda::std::is_constructible_v<_Hash, ::cuda::std::uint64_t>,
                "The hash function must be constructible from a cuda::std::uint64_t seed");
  static_assert(
    ::cuda::std::is_same_v<decltype(::cuda::std::declval<const _Hash&>()(::cuda::std::declval<const _Key&>())),
                           ::cuda::std::uint64_t>,
    "The hash function must return a cuda::std::uint64_t");
  static_assert(::cuda::is_bitwise_comparable_v<_Tp>,
                "Mapped type must have unique object representations or have been explicitly declared as safe for "
                "bitwise comparison via specialization of cuda::is_bitwise_comparable_v<T>.");

  // The insert loop calls `__launch`, `__grow` and `__reseed`.
  friend __state_type;

  _MemoryResource __mr_;
  key_type __empty_key_sentinel_;
  mapped_type __empty_value_sentinel_;
  key_equal __pred_;
  ::cuda::std::uint64_t __seed_;
  __state_type __state_;
  __storage_type __storage_;

public:
  //! @brief Constructs an empty map and enqueues empty-slot initialization.
  //!
  //! @throws cuda_error if allocation or initialization fails
  //! @throws std::invalid_argument if a valid capacity cannot be represented
  //! @param[in] __stream Stream for allocation and initialization. It must outlive the map
  //! @param[in] __mr Memory resource for device slot storage
  //! @param[in] __capacity Requested minimum number of slots. It is rounded up to whole stripes, at least one. The
  //! stripe size is chosen for this capacity and kept when the map grows, unless the map holds no pair then
  //! @param[in] __empty_key_sentinel Reserved key value marking empty slots
  //! @param[in] __empty_value_sentinel Reserved mapped value of empty slots
  //! @param[in] __pred Key equality predicate
  //! @param[in] __seed Seed of the hash function. 0, the default, draws a seed that differs from map to map and from
  //! process to process. Maps that exchange pairs should not share a seed: pairs that arrive in the slot order of a
  //! map with the same seed fill one stripe after the other. A stripe is then full before the map is above its load
  //! limit, and with every growth that this causes, part of the input is processed a second time
  _CCCL_HOST_API dynamic_map(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    size_type __capacity,
    empty_key<_Key> __empty_key_sentinel,
    empty_value<_Tp> __empty_value_sentinel,
    const _KeyEqual& __pred      = {},
    ::cuda::std::uint64_t __seed = 0)
      : __mr_{__mr}
      , __empty_key_sentinel_{static_cast<key_type>(__empty_key_sentinel)}
      , __empty_value_sentinel_{static_cast<mapped_type>(__empty_value_sentinel)}
      , __pred_{__pred}
      , __seed_{__seed != 0 ? __seed : __dynamic_map::__next_seed()}
      , __state_{__stream, __mr}
      , __storage_{__allocate_storage(__stream, __mr, __capacity)}
  {
    __storage_.__initialize(__stream, __empty_slot());
  }

  _CCCL_HIDE_FROM_ABI dynamic_map()                              = delete;
  _CCCL_HIDE_FROM_ABI dynamic_map(const dynamic_map&)            = delete;
  _CCCL_HIDE_FROM_ABI dynamic_map& operator=(const dynamic_map&) = delete;
  _CCCL_HIDE_FROM_ABI dynamic_map(dynamic_map&&)                 = default;
  _CCCL_HIDE_FROM_ABI dynamic_map& operator=(dynamic_map&&)      = default;

  // A non-defaulted destructor keeps owning storage destruction host-only under NVCC.
  _CCCL_HOST_API ~dynamic_map() {} // NOLINT(modernize-use-equals-default)

  //! @brief Inserts pairs whose keys are not present and returns the number of pairs inserted.
  //!
  //! A key that is present keeps its mapped value. The map grows as needed. If multiple input pairs have equivalent
  //! keys, it is unspecified which of them is inserted.
  //!
  //! If an allocation fails, the exception of the memory resource leaves the call. One growth is exempt: the one that
  //! only brings the map back within its load limit after pairs were inserted. If it fails and the map stays usable,
  //! the call goes on and can return with all pairs inserted; the map then grows, or throws, when it next needs room.
  //! Unless the map is unusable, the pairs inserted before an exception stay inserted, `size()` is exact, and the
  //! call can be made again.
  //! @pre No input key equals the empty key sentinel and no input mapped value equals the empty value sentinel.
  //! @note Synchronizes the supplied stream for nonempty input. There is no asynchronous variant: the map counts the
  //! pairs that one part of the input adds before it processes the next part.
  //! @throws cuda_error if a device operation fails. If it fails while the slots are modified, the map is unusable
  //! @throws std::runtime_error if the same pairs find a stripe full five times in a row, although the map tried
  //! another seed or doubled after each of the first four, or if an earlier call failed while it modified the slots
  //! @throws std::length_error if the map cannot grow further
  //! @tparam _InputIt Device-accessible random-access iterator whose values are convertible to `value_type`
  //! @param[in] __stream Stream used for insertion
  //! @param[in] __first Beginning of the input range
  //! @param[in] __last End of the input range
  //! @return Number of inserted pairs
  template <class _InputIt>
  _CCCL_HOST_API size_type insert(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    const auto __old_size = __state_.size();
    __state_.insert(*this, __stream, __first, __last);
    return __state_.size() - __old_size;
  }

  //! @brief Writes whether each query key is present.
  //!
  //! @pre No query key equals the empty key sentinel.
  //! @note Synchronizes the supplied stream. For asynchronous execution use `contains_async`.
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _OutputIt Device-accessible random-access iterator assignable from `bool`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[out] __output_begin Beginning of the output range
  template <class _InputIt, class _OutputIt>
  _CCCL_HOST_API void
  contains(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin) const
  {
    contains_async(__stream, __first, __last, __output_begin);
    __stream.sync();
  }

  //! @brief Asynchronously writes whether each query key is present.
  //!
  //! @pre No query key equals the empty key sentinel.
  //! @note The map must not be modified or destroyed before the lookup is complete.
  //! @throws cuda_error if lookup fails to launch
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _OutputIt Device-accessible random-access iterator assignable from `bool`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[out] __output_begin Beginning of the output range
  template <class _InputIt, class _OutputIt>
  _CCCL_HOST_API void
  contains_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin) const
  {
    const auto __num_keys = static_cast<size_type>(::cuda::std::distance(__first, __last));
    __dynamic_map::__launch_contains(__stream, __first, __num_keys, __output_begin, __ref());
  }

  //! @brief Returns the number of pairs in the map.
  //!
  //! The map counts the pairs that every insert call adds, so this does no device work.
  //! @return The number of pairs in the map
  [[nodiscard]] _CCCL_HOST_API size_type size() const noexcept
  {
    return __state_.size();
  }

  //! @brief Returns the total number of slots that are allocated right now.
  //! @return The slot count
  [[nodiscard]] _CCCL_HOST_API size_type capacity() const noexcept
  {
    return __storage_.__capacity();
  }

  //! @brief Returns the fraction of the slots that hold a pair.
  //! @return `size()` divided by `capacity()`
  [[nodiscard]] _CCCL_HOST_API double load_factor() const noexcept
  {
    return static_cast<double>(size()) / static_cast<double>(capacity());
  }

private:
  //! @brief Allocates the storage of a new table with at least `__capacity` slots, all in one chunk.
  //!
  //! The table gets the largest power of two number of stripes for which a stripe has at least
  //! `__min_stripe_windows` windows. The number of windows of a stripe is then rounded up to a prime number, which
  //! double hashing needs to visit every window. The slots are not initialized.
  //!
  //! @throws std::invalid_argument if no table can have that many slots
  [[nodiscard]] _CCCL_HOST_API static __storage_type
  __allocate_storage(::cuda::stream_ref __stream, const _MemoryResource& __mr, size_type __capacity)
  {
    constexpr auto __stride    = static_cast<size_type>(__window_slots);
    constexpr auto __min_slots = ::cuda::std::max(__dynamic_map::__min_capacity, __min_stripe_windows * __stride);
    const auto __num_slots     = ::cuda::std::max(__capacity, __min_slots);
    const auto __num_windows   = ::cuda::ceil_div(__num_slots, __stride);
    const auto __num_stripes   = ::cuda::std::bit_floor(__num_windows / __min_stripe_windows);
    const auto __stripe_slots  = make_valid_capacity<typename __ref_type::__probing_scheme_type, __bucket_size>(
      ::cuda::ceil_div(__num_slots, __num_stripes));
    const auto __table_slots = ::cuda::mul_overflow(__stripe_slots, __num_stripes);
    if (__table_slots.overflow || ::cuda::mul_overflow(__table_slots.value, sizeof(value_type)).overflow)
    {
      _CCCL_THROW_STD(invalid_argument, "Invalid input capacity");
    }
    return __storage_type{__stream, __mr, __num_stripes, __stripe_slots, 1};
  }

  //! @brief Returns the content of an empty slot.
  [[nodiscard]] _CCCL_HOST_API value_type __empty_slot() const
  {
    return {__empty_key_sentinel_, __empty_value_sentinel_};
  }

  //! @brief Returns a device ref over `__storage` that routes to `__num_stripes` stripes and hashes with `__seed`.
  [[nodiscard]] _CCCL_HOST_API __ref_type
  __ref(const __storage_type& __storage, size_type __num_stripes, ::cuda::std::uint64_t __seed) const
  {
    return {__storage.__layout(__num_stripes), __empty_key_sentinel_, __empty_value_sentinel_, __pred_, _Hash{__seed}};
  }

  //! @brief Returns a device ref over the table.
  [[nodiscard]] _CCCL_HOST_API __ref_type __ref() const
  {
    return __ref(__storage_, __storage_.__num_stripes(), __seed_);
  }

  //! @brief Inserts `__num_rows` rows from `__first` on and returns with the stream synchronized.
  //!
  //! @throws cuda_error if a device operation fails
  //! @return The number of new keys and whether a row found its stripe full
  template <class _InputIt>
  [[nodiscard]] _CCCL_HOST_API __dynamic_map::__launch_result
  __launch(::cuda::stream_ref __stream, _InputIt __first, size_type __num_rows)
  {
    return __state_.__launch_counted(
      __stream,
      __first,
      __num_rows,
      __insert_ref_type<__dynamic_map::__insert_flavor::__checked>{__ref(), __state_.__overflow_word()});
  }

  //! @brief Doubles the number of stripes until the map has room for `__need` keys within its soft load limit, at
  //! least once.
  //!
  //! Queues the work and does not synchronize. Every doubling allocates one chunk as large as the table and splits
  //! every stripe in place. All chunks are allocated before a slot is written, so if an allocation fails, the
  //! exception leaves the map unchanged. A map that holds no key is replaced by a new table for the target instead;
  //! for the same reason the old table is freed only after the new one is allocated.
  //!
  //! @throws std::invalid_argument or std::length_error if no table can have the slots that `__need` keys ask for
  //! @throws cuda_error if a device operation fails. If the map holds keys, it is marked unusable
  _CCCL_HOST_API void __grow(::cuda::stream_ref __stream, size_type __need)
  {
    if (__state_.size() == 0)
    {
      // There is nothing to split, so the stripes need not keep their size.
      const auto __target =
        ::cuda::std::max(__dynamic_map::__twice(__storage_.__capacity()), __dynamic_map::__slots_for(__need));
      auto __new_storage = __allocate_storage(__stream, __mr_, __target);
      __new_storage.__initialize(__stream, __empty_slot());
      __storage_.__destroy(__stream);
      __storage_ = ::cuda::std::move(__new_storage);
      return;
    }

    int __num_doublings = 0;
    auto __new_capacity = __storage_.__capacity();
    do
    {
      if (__storage_.__num_chunks() + __num_doublings == __dynamic_map::__max_stripe_chunks
          || ::cuda::mul_overflow(__new_capacity, 2 * sizeof(value_type)).overflow)
      {
        _CCCL_THROW_STD(length_error, "cuco: the dynamic_map cannot grow to the requested size");
      }
      __new_capacity *= 2;
      ++__num_doublings;
    } while (__dynamic_map::__soft_limit(__new_capacity) < __need);

    auto __new_chunks = __storage_.__allocate_doublings(__stream, __mr_, __num_doublings);
    _CCCL_TRY
    {
      for (int __index = 0; __index < __num_doublings; ++__index)
      {
        using __split_ref_type _CCCL_NODEBUG = __insert_ref_type<__dynamic_map::__insert_flavor::__plain>;
        const auto __num_stripes             = __storage_.__num_stripes();
        _CCCL_ASSERT(__num_stripes <= ::cuda::std::numeric_limits<unsigned>::max(),
                     "the stripes need more blocks than one kernel launch has");
        __storage_.__set_chunk_address(__stream, __storage_.__num_chunks(), __new_chunks[__index]->data());
        const auto __config = ::cuda::make_config(
          ::cuda::grid_dims(static_cast<unsigned>(__num_stripes)), ::cuda::block_dims<__split_block_size>());
        const auto& __kernel = __dynamic_map::__stripe_split<__split_block_size, __split_ref_type>;
        // The split moves distinct keys into stripes that cannot become full, so it needs no overflow word.
        ::cuda::launch(
          __stream, __config, __kernel, __split_ref_type{__ref(__storage_, 2 * __num_stripes, __seed_), nullptr});
        // The split is queued: from here on the table has twice the stripes.
        __storage_.__add_chunk(::cuda::std::move(__new_chunks[__index]));
      }
    }
    _CCCL_CATCH_ALL
    {
      // A split may be queued that the caller does not know of.
      __state_.__mark_broken();
      _CCCL_RETHROW;
    }
  }

  //! @brief Inserts every pair into a second table of the same shape whose hash has a new seed, and replaces the
  //! table by it unless a stripe of the second table was full.
  //!
  //! While this runs both tables are alive. Returns with the stream synchronized. If it throws, the map is unchanged.
  //!
  //! @throws cuda_error if a device operation fails
  _CCCL_HOST_API void __reseed(::cuda::stream_ref __stream)
  {
    const auto __new_seed = __dynamic_map::__next_seed();
    __storage_type __new_storage{
      __stream, __mr_, __storage_.__base_stripes(), __storage_.__stripe_slots(), __storage_.__num_chunks()};
    __new_storage.__initialize(__stream, __empty_slot());
    __state_.__reset_counters(__stream);
    const __insert_ref_type<__dynamic_map::__insert_flavor::__checked> __destination{
      __ref(__new_storage, __new_storage.__num_stripes(), __new_seed), __state_.__overflow_word()};
    for (int __index = 0; __index < __storage_.__num_chunks(); ++__index)
    {
      __dynamic_map::__launch_rehash(__stream, __storage_.__chunk_slots(__index), __destination, __empty_key_sentinel_);
    }
    if (__state_.__read_counters(__stream).__overflow_)
    {
      return;
    }
    __storage_.__destroy(__stream);
    __storage_ = ::cuda::std::move(__new_storage);
    __seed_    = __new_seed;
  }
};
} // namespace cuda::experimental::cuco

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_COMPILER(NVRTC)
#endif // _CUDAX___CUCO_DYNAMIC_MAP_CUH
