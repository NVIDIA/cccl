//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_FIXED_CAPACITY_MAP_REF_CUH
#define _CUDAX___CUCO_FIXED_CAPACITY_MAP_REF_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__cmath/pow2.h>
#include <cuda/__type_traits/is_bitwise_comparable.h>
#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__mdspan/extents.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/pair.h>
#include <cuda/std/span>

#include <cuda/experimental/__cuco/capacity.cuh>
#include <cuda/experimental/__cuco/detail/bitwise_compare.cuh>
#include <cuda/experimental/__cuco/detail/equal_wrapper.cuh>
#include <cuda/experimental/__cuco/detail/open_addressing/open_addressing_ref_impl.cuh>
#include <cuda/experimental/__cuco/detail/open_addressing/slot_storage_ref.cuh>
#include <cuda/experimental/__cuco/detail/utility/atomic.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <cooperative_groups.h>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco
{
//! @brief Device non-owning reference type for `fixed_capacity_map`.
//!
//! This lightweight, trivially-copyable reference is intended to be passed by value to device code
//! for performing insert, lookup, and erase operations on the hash map.
//!
//! @note Concurrent inserts, concurrent lookups, and concurrent erases are supported separately.
//! Operations of different kinds must not overlap: lookups read the slots non-atomically, and an
//! `insert_or_assign` that overlaps an erase of the same key can store its value in the erased slot.
//! The value is then lost, and a later insertion that reuses the slot may never return.
//! @note cuCollections data structures always place the slot keys on the right-hand side when
//! invoking the key comparison predicate, i.e., `__pred(__query_key, __slot_key)`.
//! @note `_ProbingScheme::cg_size` indicates how many threads are used to handle one independent
//! device operation. `cg_size == 1` uses the scalar (or non-CG) code paths.
//! @note `_Capacity` is a span-style `size_t` non-type parameter encoding the *requested* slot
//! count. Pass `cuda::std::dynamic_extent` (the default) for runtime-sized maps; any concrete
//! value encodes the requested slot count at compile time. The actual slot count is the
//! prime/stride-adjusted value exposed as `capacity_v` and matches the owning map's
//! `fixed_capacity_map::capacity_v` for the same parameters.
//!
//! @tparam _Key Type used for keys
//! @tparam _Tp Type used for mapped values. `insert_and_find` requires `cuda::is_bitwise_comparable_v<_Tp>`;
//! use `CUDAX_CUCO_DECLARE_BITWISE_COMPARABLE` to explicitly opt in when safe.
//! @tparam _Scope The scope in which operations will be performed by individual threads
//! @tparam _KeyEqual Binary callable type used to compare two keys for equality
//! @tparam _ProbingScheme Probing scheme type
//! @tparam _BucketSize Number of slots per bucket
//! @tparam _Capacity Requested slot count, or `cuda::std::dynamic_extent` for runtime sizing
template <class _Key,
          class _Tp,
          ::cuda::thread_scope _Scope,
          class _KeyEqual,
          class _ProbingScheme,
          int _BucketSize,
          ::cuda::std::size_t _Capacity = ::cuda::std::dynamic_extent>
class fixed_capacity_map_ref
{
  static_assert(sizeof(_Key) <= 8, "Container does not support key types larger than 8 bytes.");
  static_assert(::cuda::is_power_of_two(sizeof(_Key)), "key_type size must be a power of two");
  static_assert(sizeof(_Tp) <= 8, "sizeof(mapped_type) must be no larger than 8 bytes.");
  static_assert(::cuda::is_power_of_two(sizeof(::cuda::std::pair<_Key, _Tp>)),
                "value_type size must be a power of two");
  static_assert(::cuda::is_bitwise_comparable_v<_Key>,
                "Key type must have unique object representations or have been explicitly declared as safe for "
                "bitwise comparison via specialization of cuda::is_bitwise_comparable_v<Key>.");

  static constexpr bool __allows_duplicates = false;

  static_assert(_Capacity == ::cuda::std::dynamic_extent || is_valid_capacity<_ProbingScheme, _BucketSize>(_Capacity),
                "Capacity must be a valid open-addressing capacity; obtain it via cuco::make_valid_capacity");

public:
  using key_type            = _Key; ///< Key type
  using mapped_type         = _Tp; ///< Payload (mapped value) type
  using value_type          = ::cuda::std::pair<_Key, _Tp>; ///< Key-payload pair type
  using probing_scheme_type = _ProbingScheme; ///< Probing scheme type
  using hasher              = typename probing_scheme_type::hasher; ///< Hash function type
  using size_type           = ::cuda::std::size_t; ///< Size type
  using key_equal           = _KeyEqual; ///< Key equality comparator type
  using iterator            = value_type*; ///< Slot iterator
  using const_iterator      = const value_type*; ///< Const slot iterator

  static constexpr auto cg_size      = probing_scheme_type::cg_size; ///< Cooperative-group size for probing
  static constexpr auto bucket_size  = _BucketSize; ///< Number of slots per bucket
  static constexpr auto thread_scope = _Scope; ///< CUDA thread scope for atomic operations

  //! @brief Compile-time adjusted slot count; `cuda::std::dynamic_extent` when `_Capacity` is dynamic.
  static constexpr size_type capacity_v = _Capacity;

  //! @brief Slot-storage span type. For static `_Capacity`, the span carries the adjusted
  //! `capacity_v` extent at compile time; for dynamic `_Capacity`, the extent is dynamic.
  using storage_span_type = ::cuda::std::span<value_type, capacity_v>;

private:
  // Internal adapter to the open-addressing impl. The storage's `_Capacity` template arg receives
  // the (already valid) `capacity_v`, so when `_Capacity` is static the slot count travels through
  // the storage's extent at compile time and the probing iterator's modular reduction folds to a
  // constant.
  using __storage_ref_type _CCCL_NODEBUG = __open_addressing::__slot_storage_ref<value_type, _BucketSize, capacity_v>;

  //! @brief Returns the slot count of the given span, validating it for the dynamic case.
  //!
  //! @param __slots Span over the slot storage
  //!
  //! @return The total slot count
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr size_type __checked_capacity(storage_span_type __slots) noexcept
  {
    if constexpr (_Capacity == ::cuda::std::dynamic_extent)
    {
      _CCCL_ASSERT((is_valid_capacity<_ProbingScheme, _BucketSize>(__slots.size())),
                   "storage size is not a valid capacity");
    }
    return __slots.size();
  }

  using __impl_type _CCCL_NODEBUG = __open_addressing::
    __open_addressing_ref_impl<_Key, _Scope, _KeyEqual, _ProbingScheme, __storage_ref_type, __allows_duplicates>;

  __impl_type __impl;

public:
  //! @brief Constructs a ref without erasure support.
  //!
  //! @param __empty_key_sentinel Sentinel indicating an empty key slot
  //! @param __empty_value_sentinel Sentinel indicating an empty payload
  //! @param __predicate Key equality binary callable
  //! @param __probing_scheme Probing scheme
  //! @param __slots Span over the slot storage; must contain `capacity()` slots
  _CCCL_HOST_DEVICE_API explicit constexpr fixed_capacity_map_ref(
    empty_key<_Key> __empty_key_sentinel,
    empty_value<_Tp> __empty_value_sentinel,
    const _KeyEqual& __predicate,
    const _ProbingScheme& __probing_scheme,
    storage_span_type __slots)
      : __impl{value_type{key_type(__empty_key_sentinel), mapped_type(__empty_value_sentinel)},
               __predicate,
               __probing_scheme,
               __storage_ref_type{__slots.data(), __checked_capacity(__slots)}}
  {}

  //! @brief Constructs a ref with erasure support.
  //!
  //! @param __empty_key_sentinel Sentinel indicating an empty key slot
  //! @param __empty_value_sentinel Sentinel indicating an empty payload
  //! @param __erased_key_sentinel Sentinel indicating an erased key slot
  //! @param __predicate Key equality binary callable
  //! @param __probing_scheme Probing scheme
  //! @param __slots Span over the slot storage; must contain `capacity()` slots
  _CCCL_HOST_DEVICE_API explicit constexpr fixed_capacity_map_ref(
    empty_key<_Key> __empty_key_sentinel,
    empty_value<_Tp> __empty_value_sentinel,
    erased_key<_Key> __erased_key_sentinel,
    const _KeyEqual& __predicate,
    const _ProbingScheme& __probing_scheme,
    storage_span_type __slots)
      : __impl{value_type{key_type(__empty_key_sentinel), mapped_type(__empty_value_sentinel)},
               key_type(__erased_key_sentinel),
               __predicate,
               __probing_scheme,
               __storage_ref_type{__slots.data(), __checked_capacity(__slots)}}
  {}

  // ===== Accessors =====

  //! @brief Returns the total number of slots.
  //!
  //! @return Total slot count (equal to the owning map's `capacity()`)
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr size_type capacity() const noexcept
  {
    return __impl.capacity();
  }

  //! @brief Returns the sentinel value used to represent an empty key slot.
  //!
  //! @return The sentinel value used to represent an empty key slot
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr key_type empty_key_sentinel() const noexcept
  {
    return __impl.empty_key_sentinel();
  }

  //! @brief Returns the sentinel value used to represent an empty payload slot.
  //!
  //! @return The sentinel value used to represent an empty payload slot
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr mapped_type empty_value_sentinel() const noexcept
  {
    return __impl.empty_value_sentinel();
  }

  //! @brief Returns the sentinel value used to represent an erased key slot.
  //!
  //! @return The sentinel value used to represent an erased key slot
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr key_type erased_key_sentinel() const noexcept
  {
    return __impl.erased_key_sentinel();
  }

  //! @brief Returns the function used to compare keys for equality.
  //!
  //! @return The key equality comparator
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr key_equal key_eq() const
  {
    return __impl.key_eq();
  }

  //! @brief Returns the function(s) used to hash keys.
  //!
  //! @return The hasher used by this ref's probing scheme
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr hasher hash_function() const
  {
    return __impl.hash_function();
  }

  //! @brief Returns the probing scheme used to resolve hash collisions.
  //!
  //! @return The probing scheme object
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr probing_scheme_type probing_scheme() const
  {
    return __impl.probing_scheme();
  }

  // ===== Rebind =====

  //! @brief Makes a copy of this ref with the given key comparator.
  //!
  //! @tparam _NewKeyEqual New key comparator type
  //!
  //! @param __predicate New key comparator
  //!
  //! @return Copy of this ref using the new key comparator
  template <class _NewKeyEqual>
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto rebind_key_eq(const _NewKeyEqual& __predicate) const
  {
    using __rebound_ref _CCCL_NODEBUG =
      fixed_capacity_map_ref<_Key, _Tp, _Scope, _NewKeyEqual, _ProbingScheme, _BucketSize, _Capacity>;

    return ::cuda::experimental::cuco::detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel())
           ? __rebound_ref{empty_key<_Key>{empty_key_sentinel()},
                           empty_value<_Tp>{empty_value_sentinel()},
                           __predicate,
                           probing_scheme(),
                           storage_span()}
           : __rebound_ref{empty_key<_Key>{empty_key_sentinel()},
                           empty_value<_Tp>{empty_value_sentinel()},
                           erased_key<_Key>{erased_key_sentinel()},
                           __predicate,
                           probing_scheme(),
                           storage_span()};
  }

  //! @brief Makes a copy of this ref with the given hash function.
  //!
  //! @tparam _NewHash New hash function type
  //!
  //! @param __hash New hash function
  //!
  //! @return Copy of this ref using the new hash function
  template <class _NewHash>
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto rebind_hash_function(const _NewHash& __hash) const
  {
    const auto __probing_scheme = probing_scheme().rebind_hash_function(__hash);
    using __rebound_ref _CCCL_NODEBUG =
      fixed_capacity_map_ref<_Key,
                             _Tp,
                             _Scope,
                             _KeyEqual,
                             ::cuda::std::decay_t<decltype(__probing_scheme)>,
                             _BucketSize,
                             _Capacity>;

    return ::cuda::experimental::cuco::detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel())
           ? __rebound_ref{empty_key<_Key>{empty_key_sentinel()},
                           empty_value<_Tp>{empty_value_sentinel()},
                           key_eq(),
                           __probing_scheme,
                           storage_span()}
           : __rebound_ref{empty_key<_Key>{empty_key_sentinel()},
                           empty_value<_Tp>{empty_value_sentinel()},
                           erased_key<_Key>{erased_key_sentinel()},
                           key_eq(),
                           __probing_scheme,
                           storage_span()};
  }

  //! @brief Returns a const iterator to one past the last slot (the end sentinel).
  //!
  //! @return Past-the-end const iterator
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const_iterator end() const noexcept
  {
    return __impl.end();
  }

  //! @brief Returns an iterator to one past the last slot (the end sentinel).
  //!
  //! @return Past-the-end iterator
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr iterator end() noexcept
  {
    return __impl.end();
  }

  //! @brief Returns a span over the slot storage backing this ref.
  //!
  //! @return Span of `capacity()` slots
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr storage_span_type storage_span() const noexcept
  {
    return storage_span_type{__impl.storage_ref().data(), __impl.capacity()};
  }

#if _CCCL_CUDA_COMPILATION()
  // ===== Storage operations =====

  //! @brief Cooperatively initializes the map's slot storage with the empty slot sentinel.
  //!
  //! This function turns a ref constructed over raw (uninitialized) memory, e.g. a shared-memory
  //! array, into an empty, ready-to-use map. It can also be used to clear an existing map.
  //!
  //! @note This is a group-collective operation: all threads of `__group` must call it. The group
  //! is synchronized before this function returns.
  //! @note No other operation may access the map concurrently. When clearing a map after earlier
  //! operations, the caller must ensure those operations have completed before calling this function.
  //!
  //! @tparam _Group Cooperative group type
  //!
  //! @param[in] __group The cooperative group used to initialize the storage
  template <class _Group>
  _CCCL_DEVICE_API constexpr void initialize(_Group __group) noexcept
  {
    __impl.initialize(__group);
  }

  //! @brief Cooperatively copies the map's slots to `__slots` and returns a new ref operating on
  //! the copy.
  //!
  //! This function is intended to create shared-memory copies of small maps, although any device
  //! memory can be used as well. The thread scope of the returned ref can be set via `_NewScope`,
  //! e.g. `__ref.make_copy<::cuda::thread_scope_block>(__block, __slots)` for a copy that is only
  //! accessed by threads of a single block.
  //!
  //! @note This is a group-collective operation: all threads of `__group` must call it with the
  //! same `__slots`. The group is synchronized before this function returns. The source map must
  //! not be modified concurrently, and the destination must not be accessed concurrently.
  //! @note The source and destination storage ranges must not overlap.
  //! @note `value_type` must be trivially copyable.
  //!
  //! @tparam _NewScope Thread scope of the returned ref (defaults to this ref's scope)
  //! @tparam _Group Cooperative group type
  //!
  //! @param[in] __group The cooperative group used to perform the copy
  //! @param[out] __slots Span over the target slot storage; must contain exactly `capacity()` slots
  //!
  //! @return A new ref with thread scope `_NewScope` operating on `__slots`
  template <::cuda::thread_scope _NewScope = _Scope, class _Group>
  [[nodiscard]] _CCCL_DEVICE_API constexpr auto make_copy(_Group __group, storage_span_type __slots) const noexcept
    -> fixed_capacity_map_ref<_Key, _Tp, _NewScope, _KeyEqual, _ProbingScheme, _BucketSize, _Capacity>
  {
    if constexpr (_Capacity == ::cuda::std::dynamic_extent)
    {
      _CCCL_ASSERT(__slots.size() == capacity(), "destination storage size must equal the map capacity");
    }
    __impl.make_copy(__group, __slots.data());
    using __copy_ref_type _CCCL_NODEBUG =
      fixed_capacity_map_ref<_Key, _Tp, _NewScope, _KeyEqual, _ProbingScheme, _BucketSize, _Capacity>;
    return detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel())
           ? __copy_ref_type{empty_key<_Key>{empty_key_sentinel()},
                             empty_value<_Tp>{empty_value_sentinel()},
                             key_eq(),
                             probing_scheme(),
                             __slots}
           : __copy_ref_type{
               empty_key<_Key>{empty_key_sentinel()},
               empty_value<_Tp>{empty_value_sentinel()},
               erased_key<_Key>{erased_key_sentinel()},
               key_eq(),
               probing_scheme(),
               __slots};
  }

  // ===== Insert operations =====

  //! @brief Inserts a key-value pair.
  //!
  //! @param __value The key-value pair to insert
  //!
  //! @return `true` if the pair was inserted, `false` if the key already exists
  _CCCL_DEVICE_API bool insert(value_type __value) noexcept
  {
    return detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel())
           ? __impl.template insert<false>(__value)
           : __impl.template insert<true>(__value);
  }

  //! @brief Inserts a key-value pair using a cooperative group.
  //!
  //! @tparam _ParentCG Parent cooperative group type
  //!
  //! @param __group The cooperative group used for this operation
  //! @param __value The key-value pair to insert
  //!
  //! @return `true` if the pair was inserted, `false` if the key already exists
  template <class _ParentCG>
  _CCCL_DEVICE_API bool
  insert(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, value_type __value) noexcept
  {
    return detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel())
           ? __impl.template insert<false>(__group, __value)
           : __impl.template insert<true>(__group, __value);
  }

  //! @brief Inserts a key-value pair and returns its slot.
  //!
  //! If an equivalent key is already present, returns an iterator to the existing pair and `false`.
  //! If insertion succeeds, returns an iterator to the inserted pair and `true`.
  //! If no slot is available, returns `end()` and `false`.
  //!
  //! @note Concurrent calls for the same key return the payload of the insertion that succeeds.
  //! @pre Input and stored mapped values must not equal `empty_value_sentinel()`.
  //! @pre Concurrent operations on this map must also use `insert_and_find`.
  //!
  //! @tparam _Value Input type convertible to `value_type`
  //!
  //! @param[in] __value The key-value pair to insert
  //!
  //! @return The pair's iterator and whether insertion succeeded, or `{end(), false}` if the map is full
  template <class _Value>
  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::pair<iterator, bool> insert_and_find(_Value __value) noexcept
  {
    return detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel())
           ? __impl.template insert_and_find<false>(__value)
           : __impl.template insert_and_find<true>(__value);
  }

  //! @brief Cooperative-group variant of `insert_and_find`.
  //!
  //! If an equivalent key is already present, returns an iterator to the existing pair and `false`.
  //! If insertion succeeds, returns an iterator to the inserted pair and `true`.
  //! If no slot is available, returns `end()` and `false`.
  //!
  //! @note Concurrent calls for the same key return the payload of the insertion that succeeds.
  //! @pre Input and stored mapped values must not equal `empty_value_sentinel()`.
  //! @pre Concurrent operations on this map must also use `insert_and_find`.
  //!
  //! @tparam _Value Input type convertible to `value_type`
  //! @tparam _ParentCG Parent cooperative group type
  //!
  //! @param[in] __group The cooperative group used for this operation
  //! @param[in] __value The key-value pair to insert
  //!
  //! @return The pair's iterator and whether insertion succeeded, or `{end(), false}` if the map is full
  template <class _Value, class _ParentCG>
  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::pair<iterator, bool>
  insert_and_find(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, _Value __value) noexcept
  {
    return detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel())
           ? __impl.template insert_and_find<false>(__group, __value)
           : __impl.template insert_and_find<true>(__group, __value);
  }

  //! @brief Inserts `__value` if its key is absent, otherwise assigns its mapped value.
  //!
  //! @note Requires `cg_size == 1`. Concurrent assignments to the same key leave an
  //! unspecified one of the assigned values. Concurrent lookup and modification are unsupported.
  //!
  //! @param[in] __value The key-value pair to insert or assign
  _CCCL_DEVICE_API void insert_or_assign(value_type __value) noexcept
  {
    if (detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel()))
    {
      __insert_or_assign<false>(__value);
    }
    else
    {
      __insert_or_assign<true>(__value);
    }
  }

  //! @brief Inserts or assigns a key-value pair using a cooperative group.
  //!
  //! @note All threads in `__group` must participate with the same value. Concurrent assignments
  //! to the same key leave an unspecified one of the assigned values.
  //!
  //! @tparam _ParentCG Parent cooperative group type
  //! @param[in] __group The cooperative group used for this operation
  //! @param[in] __value The key-value pair to insert or assign
  template <class _ParentCG>
  _CCCL_DEVICE_API void
  insert_or_assign(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, value_type __value) noexcept
  {
    if (detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel()))
    {
      __insert_or_assign<false>(__group, __value);
    }
    else
    {
      __insert_or_assign<true>(__group, __value);
    }
  }

  // ===== Erase operations =====

  //! @brief Erases the element whose key is equivalent to `__key`.
  //!
  //! @pre `cg_size == 1`, the ref was constructed with an erased key sentinel, and `__key` neither
  //! equals the empty key sentinel nor is equivalent to the erased key sentinel.
  //!
  //! @tparam _ProbeKey Probe key type (defaults to `key_type`)
  //!
  //! @param[in] __key The key to erase
  //!
  //! @return `true` if this call erased the element, `false` if no equivalent key is present
  template <class _ProbeKey = key_type>
  _CCCL_DEVICE_API bool erase(_ProbeKey __key) noexcept
  {
    return __impl.erase(__key);
  }

  //! @brief Cooperative-group variant of `erase`.
  //!
  //! @pre The ref was constructed with an erased key sentinel. All threads in `__group` participate
  //! with the same key, which neither equals the empty key sentinel nor is equivalent to the erased
  //! key sentinel.
  //!
  //! @tparam _ParentCG Parent cooperative group type
  //! @tparam _ProbeKey Probe key type (defaults to `key_type`)
  //!
  //! @param[in] __group The cooperative group used for this operation
  //! @param[in] __key The key to erase
  //!
  //! @return `true` if this call erased the element, `false` if no equivalent key is present
  template <class _ParentCG, class _ProbeKey = key_type>
  _CCCL_DEVICE_API bool
  erase(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, _ProbeKey __key) noexcept
  {
    return __impl.erase(__group, __key);
  }

  // ===== Lookup operations =====

  //! @brief Checks if a key exists in the map.
  //!
  //! @param __key The key to search for
  //!
  //! @return `true` if the key is found
  template <class _ProbeKey = key_type>
  [[nodiscard]] _CCCL_DEVICE_API bool contains(_ProbeKey __key) const noexcept
  {
    return __impl.contains(__key);
  }

  //! @brief Cooperative-group variant of `contains`.
  //!
  //! @tparam _ParentCG Parent cooperative group type
  //! @tparam _ProbeKey Probe key type (defaults to `key_type`)
  //!
  //! @param __group Cooperative group of size `cg_size` performing this lookup
  //! @param __key The key to search for
  //!
  //! @return `true` if the key is found
  template <class _ParentCG, class _ProbeKey = key_type>
  [[nodiscard]] _CCCL_DEVICE_API bool
  contains(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, _ProbeKey __key) const noexcept
  {
    return __impl.contains(__group, __key);
  }

  //! @brief Finds the slot associated with a key.
  //!
  //! @tparam _ProbeKey Probe key type (defaults to `key_type`)
  //!
  //! @param __key The key to search for
  //!
  //! @return An iterator to the slot holding `__key`, or `end()` if the key is not found
  template <class _ProbeKey = key_type>
  [[nodiscard]] _CCCL_DEVICE_API iterator find(_ProbeKey __key) const noexcept
  {
    return __impl.find(__key);
  }

  //! @brief Cooperative-group variant of `find`.
  //!
  //! @tparam _ParentCG Parent cooperative group type
  //! @tparam _ProbeKey Probe key type (defaults to `key_type`)
  //!
  //! @param __group Cooperative group of size `cg_size` performing this lookup
  //! @param __key The key to search for
  //!
  //! @return An iterator to the slot holding `__key`, or `end()` if the key is not found
  template <class _ParentCG, class _ProbeKey = key_type>
  [[nodiscard]] _CCCL_DEVICE_API iterator
  find(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, _ProbeKey __key) const noexcept
  {
    return __impl.find(__group, __key);
  }

  //! @brief Applies `__callback_op` to a copy of every slot whose key is equivalent to `__key`.
  //!
  //! @note The return value of `__callback_op`, if any, is ignored.
  //!
  //! @tparam _ProbeKey Probe key type
  //! @tparam _CallbackOp Unary callable invocable with `value_type`
  //!
  //! @param __key The key to search for
  //! @param __callback_op Function to apply to every matching slot
  template <class _ProbeKey, class _CallbackOp>
  _CCCL_DEVICE_API void for_each(_ProbeKey __key, _CallbackOp&& __callback_op) const noexcept
  {
    __impl.for_each(__key, ::cuda::std::forward<_CallbackOp>(__callback_op));
  }

  //! @brief Cooperative-group variant of `for_each`.
  //!
  //! @note Any thread in `__group` may invoke the callback. If multiple threads find a match, each
  //! of them invokes the callback with its own matching slot.
  //!
  //! @note Synchronizing `__group` inside `__callback_op` is undefined behavior.
  //!
  //! @note The return value of `__callback_op`, if any, is ignored.
  //!
  //! @tparam _ParentCG Parent cooperative group type
  //! @tparam _ProbeKey Probe key type
  //! @tparam _CallbackOp Unary callable invocable with `value_type`
  //!
  //! @param __group Cooperative group of size `cg_size` performing this operation
  //! @param __key The key to search for
  //! @param __callback_op Function to apply to every matching slot
  template <class _ParentCG, class _ProbeKey, class _CallbackOp>
  _CCCL_DEVICE_API void for_each(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group,
                                 _ProbeKey __key,
                                 _CallbackOp&& __callback_op) const noexcept
  {
    __impl.for_each(__group, __key, ::cuda::std::forward<_CallbackOp>(__callback_op));
  }

private:
  template <bool _SupportsErase>
  _CCCL_DEVICE_API void __insert_or_assign(value_type __value) noexcept
  {
    static_assert(cg_size == 1, "Non-CG operation is incompatible with the current probing scheme");
    // An erased slot can precede an existing key in the probe sequence. Find that key before
    // claiming a reusable slot, otherwise assignment could create a duplicate.
    if constexpr (_SupportsErase)
    {
      if (const auto __slot = find(__value.first); __slot != end())
      {
        detail::__atomic_store(&__slot->second, __value.second);
        return;
      }
    }
    const auto __storage = __impl.storage_ref();
    auto __iter = probing_scheme().template make_iterator<bucket_size>(__value.first, __storage.capacity_extent());
    const auto __initial = *__iter;
    do
    {
      const auto __slots = __storage[*__iter];
      for (int __i = 0; __i < bucket_size; ++__i)
      {
        const auto __state = __impl.predicate().template operator()<detail::__is_insert::__yes, _SupportsErase>(
          __value.first, __slots[__i].first);
        if (__state == detail::__equal_result::__equal)
        {
          detail::__atomic_store(&__slots[__i].second, __value.second);
          return;
        }
        if (__state == detail::__equal_result::__available
            && __attempt_insert_or_assign<_SupportsErase>(&__slots[__i], __value))
        {
          return;
        }
      }
      ++__iter;
    } while (*__iter != __initial);
  }

  template <bool _SupportsErase, class _ParentCG>
  _CCCL_DEVICE_API void
  __insert_or_assign(::cooperative_groups::thread_block_tile<cg_size, _ParentCG> __group, value_type __value) noexcept
  {
    // Search past erased slots before reusing one, as in the scalar overload.
    if constexpr (_SupportsErase)
    {
      if (const auto __slot = find(__group, __value.first); __slot != end())
      {
        if (__group.thread_rank() == 0)
        {
          detail::__atomic_store(&__slot->second, __value.second);
        }
        __group.sync();
        return;
      }
    }
    const auto __storage = __impl.storage_ref();
    auto __iter =
      probing_scheme().template make_iterator<bucket_size>(__group, __value.first, __storage.capacity_extent());
    const auto __initial = *__iter;
    while (true)
    {
      const auto [__state, __index] =
        __impl.template __find_insert_slot<_SupportsErase>(__value.first, __storage[*__iter]);
      const auto __equal = __group.ballot(__state == detail::__equal_result::__equal);
      if (__equal)
      {
        const auto __lane = __ffs(__equal) - 1;
        if (__group.thread_rank() == __lane)
        {
          auto* __slot = __impl.__get_slot_ptr(*__iter, __index);
          detail::__atomic_store(&__slot->second, __value.second);
        }
        __group.sync();
        return;
      }
      const auto __available = __group.ballot(__state == detail::__equal_result::__available);
      if (__available)
      {
        const auto __lane = __ffs(__available) - 1;
        bool __success    = false;
        if (__group.thread_rank() == __lane)
        {
          __success = __attempt_insert_or_assign<_SupportsErase>(__impl.__get_slot_ptr(*__iter, __index), __value);
        }
        if (__group.shfl(__success, __lane))
        {
          return;
        }
      }
      else
      {
        ++__iter;
        if (*__iter == __initial)
        {
          return;
        }
      }
    }
  }

  //! @brief Claims an empty or erased slot, or assigns the payload of a competing insertion with the same key.
  template <bool _SupportsErase>
  [[nodiscard]] _CCCL_DEVICE_API bool __attempt_insert_or_assign(value_type* __slot, value_type __value) noexcept
  {
    auto __expected = empty_key_sentinel();
    bool __inserted = detail::__atomic_compare_exchange<_Scope>(&__slot->first, __expected, __value.first);
    if (_SupportsErase && !__inserted && detail::__bitwise_compare(__expected, erased_key_sentinel()))
    {
      __inserted = detail::__atomic_compare_exchange<_Scope>(&__slot->first, __expected, __value.first);
    }
    if (__inserted
        || __impl.predicate().template operator()<detail::__is_insert::__no>(__value.first, __expected)
             == detail::__equal_result::__equal)
    {
      detail::__atomic_store(&__slot->second, __value.second);
      return true;
    }
    return false;
  }

#endif // _CCCL_CUDA_COMPILATION()
};
} // namespace cuda::experimental::cuco

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDAX___CUCO_FIXED_CAPACITY_MAP_REF_CUH
