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

#if _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)

#  include <cuda/__algorithm/fill.h>
#  include <cuda/__cmath/ceil_div.h>
#  include <cuda/__cmath/pow2.h>
#  include <cuda/__container/buffer.h>
#  include <cuda/__functional/hash.h>
#  include <cuda/__hierarchy/level_dimensions.h>
#  include <cuda/__iterator/constant_iterator.h>
#  include <cuda/__launch/configuration.h>
#  include <cuda/__launch/launch.h>
#  include <cuda/__memory_pool/device_memory_pool.h>
#  include <cuda/__numeric/mul_overflow.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/__type_traits/is_bitwise_comparable.h>
#  include <cuda/__utility/no_init.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__bit/integral.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__exception/exception_macros.h>
#  include <cuda/std/__exception/throw_error.h>
#  include <cuda/std/__functional/identity.h>
#  include <cuda/std/__functional/operations.h>
#  include <cuda/std/__iterator/distance.h>
#  include <cuda/std/__limits/numeric_limits.h>
#  include <cuda/std/__numeric/saturating_add.h>
#  include <cuda/std/__numeric/saturating_mul.h>
#  include <cuda/std/__type_traits/is_constructible.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__utility/declval.h>
#  include <cuda/std/__utility/move.h>
#  include <cuda/std/__utility/pair.h>
#  include <cuda/std/array>
#  include <cuda/std/cstdint>

#  include <cuda/experimental/__cuco/capacity.cuh>
#  include <cuda/experimental/__cuco/detail/dynamic_map/dynamic_map_ref.cuh>
#  include <cuda/experimental/__cuco/detail/dynamic_map/kernels.cuh>
#  include <cuda/experimental/__cuco/detail/dynamic_map/submap_storage.cuh>
#  include <cuda/experimental/__cuco/detail/open_addressing/functors.cuh>
#  include <cuda/experimental/__cuco/detail/open_addressing/launch.cuh>
#  include <cuda/experimental/__cuco/detail/open_addressing/slot_storage_ref.cuh>
#  include <cuda/experimental/__cuco/detail/prime.cuh>
#  include <cuda/experimental/__cuco/types.cuh>

// libcu++ has no counterpart of `std::random_device`.
#  include <random>

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco
{
//! @brief A GPU-accelerated, unordered, associative container of key-value pairs with unique keys that grows on
//! demand.
//!
//! The map owns device slot storage and supports bulk host operations. It grows by doubling its capacity. A bulk
//! insert grows the map before it inserts pairs that could exceed its maximum load factor of 0.8, so the map can also
//! grow when the keys of those pairs are already present. A growth of a map that holds pairs allocates the slots it
//! adds and frees nothing, so the memory in use while the map grows is that of the grown map. A map that holds no pair
//! gets new storage instead. Its old storage is freed once the new one is allocated, so that a failed allocation leaves
//! the map as it was.
//!
//! The slots are divided into submaps of equal capacity. The hash of a key selects the one submap that can store it, so
//! a lookup probes a single submap however many there are. If a submap is full although the load factor of the map is
//! less than half of the maximum, the keys are not spread by the hash: they arrive in the slot order of another map
//! with the same seed, or the hash ignores part of the key. The map then rehashes once with another seed, which holds a
//! second set of slots for the duration of the rehash, and grows if that does not help.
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
  // Smallest capacity of a map.
  static constexpr size_type __min_capacity = 1024;
  // An insert call whose remaining pairs do not all fit grows the map until at least this many do.
  static constexpr size_type __min_insert_size = size_type{1} << 18;
  // Number of attempts to insert the same pairs when a submap is full.
  static constexpr int __max_attempts = 5;
  // Smallest number of strides of a submap. A submap has less than about twice as many.
  static constexpr int __min_submap_strides = 503;
  // Number of threads of a block of the split kernel. A thread splits one stride of a submap.
  static constexpr int __split_block_size = 1024;

  using __ref_type _CCCL_NODEBUG     = __dynamic_map::__dynamic_map_ref<_Key, _Tp, _KeyEqual, _Hash, _CgSize>;
  using __storage_type _CCCL_NODEBUG = __dynamic_map::__submap_storage<value_type, _MemoryResource>;
  template <__dynamic_map::__insert_mode _Mode>
  using __insert_ref_type _CCCL_NODEBUG = __dynamic_map::__dynamic_map_insert_ref<_Mode, __ref_type>;

  // The requirements that `fixed_capacity_map_ref` has as well are checked by the one that `__ref_type` contains.
  static_assert(_CgSize > 0 && __ref_type::__stride % _CgSize == 0,
                "The cooperative group size must divide the number of slots that one probe step reads");
  static_assert(::cuda::is_power_of_two(sizeof(_Tp)), "Mapped type size must be 1, 2, 4, or 8 bytes");
  static_assert(::cuda::is_bitwise_comparable_v<_Tp>,
                "Mapped type must have unique object representations or have been explicitly declared as safe for "
                "bitwise comparison via specialization of cuda::is_bitwise_comparable_v<T>.");
  static_assert(::cuda::std::is_constructible_v<_Hash, ::cuda::std::uint64_t>,
                "The hash function must be constructible from a cuda::std::uint64_t seed");
  static_assert(
    ::cuda::std::is_same_v<decltype(::cuda::std::declval<const _Hash&>()(::cuda::std::declval<const _Key&>())),
                           ::cuda::std::uint64_t>,
    "The hash function must return a cuda::std::uint64_t");
  static_assert(detail::__next_prime(::cuda::std::uint64_t{2} * __min_submap_strides) <= __split_block_size,
                "A submap must not have more probe strides than a block of the split kernel has threads");

  _MemoryResource __mr_;
  key_type __empty_key_sentinel_;
  mapped_type __empty_value_sentinel_;
  key_equal __pred_;
  ::cuda::std::uint64_t __seed_;
  size_type __size_ = 0;
  // Whether a rehash with a new seed can help against a full submap.
  bool __rehash_helps_ = true;
  // Whether a device operation failed after it may have written slots.
  bool __broken_ = false;
  // Two device words: the number of keys that a launch inserted and whether it found a submap full.
  ::cuda::device_buffer<size_type> __counters_;
  __storage_type __storage_;

public:
  //! @brief Constructs an empty map and enqueues empty-slot initialization.
  //!
  //! @throws cuda_error if allocation or initialization fails
  //! @throws std::invalid_argument if a valid capacity cannot be represented
  //! @param[in] __stream Stream for allocation and initialization. It must outlive the map
  //! @param[in] __mr Memory resource for device slot storage
  //! @param[in] __capacity Requested minimum number of slots. It is rounded up to whole submaps, at least one. The
  //! capacity of a submap is chosen here and kept when the map grows, unless the map holds no pair then
  //! @param[in] __empty_key_sentinel Reserved key value marking empty slots
  //! @param[in] __empty_value_sentinel Reserved mapped value of empty slots
  //! @param[in] __pred Key equality predicate
  //! @param[in] __seed Seed of the hash function. 0, the default, draws a seed that differs from map to map and from
  //! process to process. Maps that exchange pairs should not share a seed: pairs that arrive in the slot order of a
  //! map with the same seed fill one submap after the other. A submap is then full before the map reaches its maximum
  //! load factor, and with every growth that this causes, part of the input is processed a second time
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
      , __seed_{__seed != 0 ? __seed : __random_seed()}
      , __counters_{__stream, __mr, 2, ::cuda::no_init}
      , __storage_{__make_storage(__stream, __capacity)}
  {}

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
  //! If an allocation fails, the exception of the memory resource leaves the call. Unless the map is unusable, the
  //! pairs inserted before an exception stay inserted, `size()` is exact, and the call can be made again.
  //! @pre No input key equals the empty key sentinel and no input mapped value equals the empty value sentinel.
  //! @note Synchronizes the supplied stream for nonempty input. There is no asynchronous variant: the map counts the
  //! pairs that one part of the input adds before it processes the next part.
  //! @throws cuda_error if a device operation fails. If it fails while the slots are modified, the map is unusable
  //! @throws std::runtime_error if the same pairs find a submap full five times in a row, although the map tried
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
    if (__broken_)
    {
      _CCCL_THROW_STD(runtime_error, "cuco: the dynamic_map is unusable after a failed device operation");
    }
    const auto __old_size = __size_;
    auto __num_to_insert  = static_cast<size_type>(::cuda::std::distance(__first, __last));
    // Pairs that met a full submap are inserted again without further pairs, which could fill the submap again.
    auto __max_keys = __num_to_insert;
    // The attempts to insert the same pairs that found a submap full, and whether a rehash followed one of them.
    int __num_attempts = 0;
    bool __rehashed    = false;
    // Whether a growth is queued that no launch has synchronized yet. No exception leaves with one queued.
    bool __pending = false;
    while (__num_to_insert > 0)
    {
      // Every pair may have a new key, so a launch takes only as many pairs as there is capacity for.
      const auto __capacity_remaining = __size_at_max_load_factor(capacity()) - __size_;
      const auto __min_keys           = ::cuda::std::min(__num_to_insert, __min_insert_size);
      if (__capacity_remaining < __min_keys)
      {
        if (__pending)
        {
          __stream.sync();
        }
        __grow(__stream, __size_ + __min_keys);
        __pending = true;
        continue;
      }

      const auto __num_keys       = ::cuda::std::min(__capacity_remaining, __max_keys);
      const auto __submap_is_full = __insert_n(__stream, __first, __num_keys);
      __pending                   = false;
      if (!__submap_is_full)
      {
        __first += __num_keys;
        __num_to_insert -= __num_keys;
        __max_keys     = __num_to_insert;
        __num_attempts = 0;
        __rehashed     = false;
        continue;
      }

      // The same pairs are inserted again: those that are stored are found.
      if (++__num_attempts == __max_attempts)
      {
        _CCCL_THROW_STD(runtime_error, "cuco: a submap of the dynamic_map is full and growing it did not help");
      }
      __max_keys = __num_keys;
      if (__rehash_helps_ && !__rehashed && __size_ < __size_at_max_load_factor(capacity()) / 2)
      {
        // A full submap in a map this empty means the keys are not spread: try another seed, once.
        __rehash(__stream);
        __rehashed = true;
      }
      else
      {
        // If a new seed did not cure it, the hash ignores part of the key.
        __rehash_helps_ = __rehash_helps_ && !__rehashed;
        __grow(__stream, __size_at_max_load_factor(capacity()) + 1);
      }
      __pending = true;
    }
    if (__pending)
    {
      __stream.sync();
    }
    return __size_ - __old_size;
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
    __open_addressing::__launch_contains_if(
      __stream,
      __first,
      __num_keys,
      ::cuda::constant_iterator<bool>{true},
      ::cuda::std::identity{},
      __output_begin,
      __ref());
  }

  //! @brief Returns the number of pairs in the map.
  //!
  //! The map counts the pairs that every insert call adds, so this does no device work.
  //! @return The number of pairs in the map
  [[nodiscard]] _CCCL_HOST_API size_type size() const noexcept
  {
    return __size_;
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
  //! @brief Draws a hash seed.
  //!
  //! @return 64 random bits
  [[nodiscard]] _CCCL_HOST_API static ::cuda::std::uint64_t __random_seed()
  {
    ::std::random_device __device;
    return (::cuda::std::uint64_t{__device()} << 32) | __device();
  }

  //! @brief Returns the number of keys that a map holds at its maximum load factor of 0.8.
  //!
  //! @param[in] __num_slots Number of slots of the map
  //!
  //! @return The number of keys
  [[nodiscard]] _CCCL_HOST_API static constexpr size_type __size_at_max_load_factor(size_type __num_slots) noexcept
  {
    return __num_slots - ::cuda::ceil_div(__num_slots, size_type{5});
  }

  //! @brief Makes the storage of an empty map, all in one buffer, and queues its initialization.
  //!
  //! The map gets the largest power of two number of submaps for which a submap has at least
  //! `__min_submap_strides` strides. The number of strides of a submap is then rounded up to a prime number, which
  //! double hashing needs to visit every stride.
  //!
  //! @param[in] __stream Stream used for the allocation and the initialization
  //! @param[in] __capacity Smallest number of slots
  //!
  //! @return The storage
  //!
  //! @throws std::invalid_argument if no map can have that many slots
  //! @throws cuda_error if a device operation fails
  [[nodiscard]] _CCCL_HOST_API __storage_type __make_storage(::cuda::stream_ref __stream, size_type __capacity) const
  {
    constexpr auto __stride    = static_cast<size_type>(__ref_type::__stride);
    constexpr auto __min_slots = ::cuda::std::max(__min_capacity, __min_submap_strides * __stride);
    const auto __num_slots     = ::cuda::std::max(__capacity, __min_slots);
    const auto __num_strides   = ::cuda::ceil_div(__num_slots, __stride);
    const auto __num_submaps   = ::cuda::std::bit_floor(__num_strides / __min_submap_strides);
    const auto __submap_capacity =
      make_valid_capacity<typename __ref_type::__probing_scheme_type, __ref_type::__bucket_size>(
        ::cuda::ceil_div(__num_slots, __num_submaps));
    const auto __total_capacity = ::cuda::mul_overflow(__submap_capacity, __num_submaps);
    if (__total_capacity.overflow || ::cuda::mul_overflow(__total_capacity.value, sizeof(value_type)).overflow)
    {
      _CCCL_THROW_STD(invalid_argument, "Invalid input capacity");
    }
    return __storage_type{__stream, __mr_, __num_submaps, __submap_capacity, 1, __empty_slot_sentinel()};
  }

  //! @brief Returns the content of an empty slot.
  [[nodiscard]] _CCCL_HOST_API value_type __empty_slot_sentinel() const
  {
    return {__empty_key_sentinel_, __empty_value_sentinel_};
  }

  //! @brief Returns a device ref over a storage.
  //!
  //! @param[in] __storage The storage
  //! @param[in] __num_submaps Number of submaps that a key can be stored in
  //! @param[in] __seed Seed of the hash function
  //!
  //! @return The ref
  [[nodiscard]] _CCCL_HOST_API __ref_type
  __ref(const __storage_type& __storage, size_type __num_submaps, ::cuda::std::uint64_t __seed) const
  {
    return {
      __storage.__storage_ref(__num_submaps), __empty_key_sentinel_, __empty_value_sentinel_, __pred_, _Hash{__seed}};
  }

  //! @brief Returns a device ref over the map.
  [[nodiscard]] _CCCL_HOST_API __ref_type __ref() const
  {
    return __ref(__storage_, __storage_.__num_submaps(), __seed_);
  }

  //! @brief Returns a device ref for `insert_and_find` that reports a full submap in `__counters_`.
  //!
  //! @param[in] __container_ref Device ref to insert through
  //!
  //! @return The ref
  [[nodiscard]] _CCCL_HOST_API __insert_ref_type<__dynamic_map::__insert_mode::__insert_and_find>
  __insert_and_find_ref(const __ref_type& __container_ref)
  {
    return {__container_ref, __counters_.data() + 1};
  }

  //! @brief Inserts pairs with one kernel launch and adds the number of new keys to the size of the map.
  //!
  //! @note Synchronizes the supplied stream.
  //!
  //! @tparam _InputIt Device-accessible random-access iterator whose values are convertible to `value_type`
  //!
  //! @param[in] __stream Stream used for insertion
  //! @param[in] __first Beginning of the input range
  //! @param[in] __num_keys Number of pairs, at least 1
  //!
  //! @return Whether a submap was full. The pairs that met it are not inserted
  //!
  //! @throws cuda_error if a device operation fails. The map is unusable then
  template <class _InputIt>
  [[nodiscard]] _CCCL_HOST_API bool __insert_n(::cuda::stream_ref __stream, _InputIt __first, size_type __num_keys)
  {
    ::cuda::std::array<size_type, 2> __counts{};
    _CCCL_TRY
    {
      ::cuda::fill_bytes(__stream, __counters_, ::cuda::std::uint8_t{0});
      __open_addressing::__launch_insert_if(
        __stream,
        __first,
        __num_keys,
        ::cuda::constant_iterator<bool>{true},
        ::cuda::std::identity{},
        __counters_.data(),
        __insert_and_find_ref(__ref()));
      __counts = __open_addressing::__read_counters<2>(__counters_, __stream);
    }
    _CCCL_CATCH_ALL
    {
      // The kernel may have written slots that are not counted.
      __broken_ = true;
      _CCCL_RETHROW;
    }
    __size_ += __counts[0];
    return __counts[1] != 0;
  }

  //! @brief Doubles the number of submaps, at least once, until the map can hold a number of keys.
  //!
  //! Queues the work and does not synchronize. Every doubling allocates one buffer as large as the map and splits
  //! every submap in place. All buffers are allocated before a slot is written, so if an allocation fails, the
  //! exception leaves the map unchanged. A map that holds no key gets new storage instead; for the same reason the old
  //! storage is freed only after the new one is allocated.
  //!
  //! @param[in] __stream Stream used for the allocations and the device work
  //! @param[in] __num_keys Number of keys
  //!
  //! @throws std::invalid_argument or std::length_error if no map can hold that many keys
  //! @throws cuda_error if a device operation fails. If the map holds keys, it is unusable then
  _CCCL_HOST_API void __grow(::cuda::stream_ref __stream, size_type __num_keys)
  {
    if (__size_ == 0)
    {
      // There is nothing to split, so the submaps need not keep their capacity. The load factor of `n` keys in
      // `n * 5 / 4` slots is 0.8.
      const auto __new_capacity =
        ::cuda::std::max(::cuda::std::saturating_mul(capacity(), size_type{2}),
                         ::cuda::std::saturating_add(__num_keys, ::cuda::ceil_div(__num_keys, size_type{4})));
      __storage_.__replace(__stream, __make_storage(__stream, __new_capacity));
      return;
    }

    int __num_doublings = 0;
    auto __new_capacity = capacity();
    do
    {
      if (__storage_.__num_buffers() + __num_doublings == __dynamic_map::__max_num_buffers
          || ::cuda::mul_overflow(__new_capacity, 2 * sizeof(value_type)).overflow)
      {
        _CCCL_THROW_STD(length_error, "cuco: the dynamic_map cannot grow to the requested size");
      }
      __new_capacity *= 2;
      ++__num_doublings;
    } while (__size_at_max_load_factor(__new_capacity) < __num_keys);

    auto __new_buffers = __storage_.__allocate_doublings(__stream, __mr_, __num_doublings);
    _CCCL_TRY
    {
      for (auto& __new_buffer : __new_buffers)
      {
        using __split_ref_type _CCCL_NODEBUG = __insert_ref_type<__dynamic_map::__insert_mode::__insert>;
        const auto __num_submaps             = __storage_.__num_submaps();
        _CCCL_ASSERT(__num_submaps <= ::cuda::std::numeric_limits<unsigned>::max(),
                     "the submaps need more blocks than one kernel launch has");
        __storage_.__set_buffer_address(__stream, __storage_.__num_buffers(), __new_buffer->data());
        const auto __config = ::cuda::make_config(
          ::cuda::grid_dims(static_cast<unsigned>(__num_submaps)), ::cuda::block_dims<__split_block_size>());
        const auto& __kernel = __dynamic_map::__submap_split<__split_block_size, __split_ref_type>;
        // The split moves distinct keys into submaps that cannot become full, so it reports no full submap.
        ::cuda::launch(
          __stream, __config, __kernel, __split_ref_type{__ref(__storage_, 2 * __num_submaps, __seed_), nullptr});
        // The split is queued: from here on the map has twice the submaps.
        __storage_.__add_buffer(::cuda::std::move(__new_buffer));
      }
    }
    _CCCL_CATCH_ALL
    {
      // A split may be queued that the caller does not know of.
      __broken_ = true;
      _CCCL_RETHROW;
    }
  }

  //! @brief Inserts every pair into a second storage of the same shape with a new hash seed and replaces the storage
  //! by it, unless one of its submaps was full.
  //!
  //! While this runs both storages are alive. If it throws, the map is unchanged.
  //!
  //! @note Synchronizes the supplied stream.
  //!
  //! @param[in] __stream Stream used for the allocations and the device work
  //!
  //! @throws cuda_error if a device operation fails
  _CCCL_HOST_API void __rehash(::cuda::stream_ref __stream)
  {
    using __slots_ref_type _CCCL_NODEBUG = __open_addressing::__slot_storage_ref<value_type, 1>;

    const auto __new_seed = __random_seed();
    __storage_type __new_storage{
      __stream,
      __mr_,
      __storage_.__base_submaps(),
      __storage_.__submap_capacity(),
      __storage_.__num_buffers(),
      __empty_slot_sentinel()};
    ::cuda::fill_bytes(__stream, __counters_, ::cuda::std::uint8_t{0});
    const auto __container_ref = __insert_and_find_ref(__ref(__new_storage, __new_storage.__num_submaps(), __new_seed));
    for (int __index = 0; __index < __storage_.__num_buffers(); ++__index)
    {
      const auto __slots = __storage_.__buffer_slots(__index);
      __open_addressing::__launch_rehash(
        __stream,
        __slots_ref_type{__slots.data(), __slots.size()},
        __container_ref,
        __open_addressing::__slot_is_filled<true, key_type>{__empty_key_sentinel_, __empty_key_sentinel_});
    }
    if (__open_addressing::__read_counters<2>(__counters_, __stream)[1] == 0)
    {
      __storage_.__replace(__stream, ::cuda::std::move(__new_storage));
      __seed_ = __new_seed;
    }
  }
};
} // namespace cuda::experimental::cuco

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)
#endif // _CUDAX___CUCO_DYNAMIC_MAP_CUH
