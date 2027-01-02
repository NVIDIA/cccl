//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_FIXED_CAPACITY_SET_CUH
#define _CUDAX___CUCO_FIXED_CAPACITY_SET_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)

#  include <cuda/__functional/hash.h>
#  include <cuda/__memory_pool/device_memory_pool.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/std/__atomic/scopes.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__functional/operations.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__memory/unique_ptr.h>
#  include <cuda/std/span>

#  include <cuda/experimental/__cuco/capacity.cuh>
#  include <cuda/experimental/__cuco/detail/bitwise_compare.cuh>
#  include <cuda/experimental/__cuco/detail/open_addressing/open_addressing_impl.cuh>
#  include <cuda/experimental/__cuco/fixed_capacity_set_ref.cuh>
#  include <cuda/experimental/__cuco/probing_scheme.cuh>
#  include <cuda/experimental/__cuco/types.cuh>

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco
{
//! @brief A GPU-accelerated, unordered container of unique keys with a fixed capacity.
//!
//! The set owns device slot storage and supports bulk host operations and singular device
//! operations through `ref()`. The empty key sentinel and, if erasure is supported, the erased key
//! sentinel are reserved and must not be inserted, queried, or erased.
//! Capacity does not grow automatically; an insertion into a full set fails without adding a key.
//!
//! @note Concurrent inserts, concurrent lookups, and concurrent erases are supported separately.
//! Operations of different kinds must not overlap. Clearing requires exclusive access.
//! @note Construction enqueues initialization on the supplied stream. Operations on other
//! streams must wait for initialization and any conflicting earlier work to complete.
//! @note A static `_Capacity` is an already valid slot count, obtained with `make_valid_capacity`.
//! Dynamic constructors round the requested count up to a valid capacity.
//!
//! @tparam _Key Trivially copyable, bitwise-comparable key type of size 1, 2, 4, or 8 bytes
//! @tparam _Capacity Valid slot count, or `cuda::std::dynamic_extent` for runtime capacity
//! @tparam _Scope Thread scope for atomic operations
//! @tparam _KeyEqual Key equality predicate
//! @tparam _ProbingScheme Probing scheme, defaults to double hashing with CG size 4 and xxHash32
//! @tparam _BucketSize Number of slots per bucket
//! @tparam _MemoryResource Memory resource for device storage
template <class _Key,
          ::cuda::std::size_t _Capacity = ::cuda::std::dynamic_extent,
          ::cuda::thread_scope _Scope   = ::cuda::thread_scope_device,
          class _KeyEqual               = ::cuda::std::equal_to<_Key>,
          class _ProbingScheme          = double_hashing<4, ::cuda::hash<_Key, ::cuda::hash_algorithm::xxhash_32>>,
          int _BucketSize               = 1,
          class _MemoryResource         = ::cuda::device_memory_pool_ref>
class fixed_capacity_set
{
public:
  using key_type            = _Key; ///< Key type
  using value_type          = _Key; ///< Stored value type
  using size_type           = ::cuda::std::size_t; ///< Size type
  using key_equal           = _KeyEqual; ///< Key equality predicate type
  using probing_scheme_type = _ProbingScheme; ///< Probing scheme type
  using hasher              = typename probing_scheme_type::hasher; ///< Hash function type

  static constexpr auto cg_size         = probing_scheme_type::cg_size; ///< Cooperative-group size
  static constexpr auto bucket_size     = _BucketSize; ///< Number of slots per bucket
  static constexpr auto thread_scope    = _Scope; ///< CUDA thread scope for atomic operations
  static constexpr size_type capacity_v = _Capacity; ///< Static slot count, or dynamic extent

  static_assert(_Capacity == ::cuda::std::dynamic_extent || is_valid_capacity<_ProbingScheme, _BucketSize>(_Capacity),
                "Capacity must be a valid open-addressing capacity; obtain it via cuco::make_valid_capacity");

  using ref_type = fixed_capacity_set_ref<_Key, _Scope, _KeyEqual, _ProbingScheme, _BucketSize, _Capacity>;

private:
  using __impl_type _CCCL_NODEBUG = __open_addressing::
    __open_addressing_impl<_Key, value_type, _Scope, _KeyEqual, _ProbingScheme, _BucketSize, _MemoryResource>;

  ::cuda::std::unique_ptr<__impl_type> __impl_;

public:
  //! @brief Constructs a set with compile-time capacity and enqueues empty-slot initialization.
  //!
  //! @throws cuda_error if allocation or initialization fails
  //! @param[in] __stream Stream for allocation and initialization
  //! @param[in] __mr Memory resource for device slot storage
  //! @param[in] __empty_key_sentinel Reserved key value marking empty slots
  //! @param[in] __pred Key equality predicate
  //! @param[in] __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == _Capacity) _CCCL_AND(_C != ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_set(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    empty_key<_Key> __empty_key_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl_{::cuda::std::make_unique<__impl_type>(
          __stream, __mr, _Capacity, static_cast<key_type>(__empty_key_sentinel), __pred, __probing_scheme)}
  {}

  //! @brief Constructs a dynamically sized set and enqueues empty-slot initialization.
  //!
  //! @throws cuda_error if allocation or initialization fails
  //! @throws std::logic_error if a valid capacity cannot be represented
  //! @param[in] __stream Stream for allocation and initialization
  //! @param[in] __mr Memory resource for device slot storage
  //! @param[in] __capacity Requested minimum number of slots
  //! @param[in] __empty_key_sentinel Reserved key value marking empty slots
  //! @param[in] __pred Key equality predicate
  //! @param[in] __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == _Capacity) _CCCL_AND(_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_set(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    size_type __capacity,
    empty_key<_Key> __empty_key_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl_{::cuda::std::make_unique<__impl_type>(
          __stream, __mr, __capacity, static_cast<key_type>(__empty_key_sentinel), __pred, __probing_scheme)}
  {}

  //! @brief Constructs a dynamic set sized for the expected key count and load factor.
  //!
  //! Initialization is enqueued on the supplied stream.
  //! @throws cuda_error if allocation or initialization fails
  //! @throws std::logic_error if the load factor is not in (0, 1] or a valid capacity cannot be represented
  //! @param[in] __stream Stream for allocation and initialization
  //! @param[in] __mr Memory resource for device slot storage
  //! @param[in] __n Expected number of unique keys
  //! @param[in] __desired_load_factor Target load factor in (0, 1]
  //! @param[in] __empty_key_sentinel Reserved key value marking empty slots
  //! @param[in] __pred Key equality predicate
  //! @param[in] __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == _Capacity) _CCCL_AND(_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_set(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    size_type __n,
    double __desired_load_factor,
    empty_key<_Key> __empty_key_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl_{::cuda::std::make_unique<__impl_type>(
          __stream,
          __mr,
          __n,
          __desired_load_factor,
          static_cast<key_type>(__empty_key_sentinel),
          __pred,
          __probing_scheme)}
  {}

  //! @brief Constructs a set with compile-time capacity and erasure support, and enqueues
  //! empty-slot initialization.
  //!
  //! @throws cuda_error if allocation or initialization fails
  //! @throws std::invalid_argument if the empty and erased key sentinels are equal
  //! @param[in] __stream Stream for allocation and initialization
  //! @param[in] __mr Memory resource for device slot storage
  //! @param[in] __empty_key_sentinel Reserved key value marking empty slots
  //! @param[in] __erased_key_sentinel Reserved key value marking erased slots
  //! @param[in] __pred Key equality predicate
  //! @param[in] __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == _Capacity) _CCCL_AND(_C != ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_set(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    empty_key<_Key> __empty_key_sentinel,
    erased_key<_Key> __erased_key_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl_{::cuda::std::make_unique<__impl_type>(
          __stream,
          __mr,
          _Capacity,
          static_cast<key_type>(__empty_key_sentinel),
          static_cast<key_type>(__erased_key_sentinel),
          __pred,
          __probing_scheme)}
  {}

  //! @brief Constructs a dynamically sized set with erasure support and enqueues empty-slot
  //! initialization.
  //!
  //! @throws cuda_error if allocation or initialization fails
  //! @throws std::logic_error if a valid capacity cannot be represented
  //! @throws std::invalid_argument if the empty and erased key sentinels are equal
  //! @param[in] __stream Stream for allocation and initialization
  //! @param[in] __mr Memory resource for device slot storage
  //! @param[in] __capacity Requested minimum number of slots
  //! @param[in] __empty_key_sentinel Reserved key value marking empty slots
  //! @param[in] __erased_key_sentinel Reserved key value marking erased slots
  //! @param[in] __pred Key equality predicate
  //! @param[in] __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == _Capacity) _CCCL_AND(_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_set(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    size_type __capacity,
    empty_key<_Key> __empty_key_sentinel,
    erased_key<_Key> __erased_key_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl_{::cuda::std::make_unique<__impl_type>(
          __stream,
          __mr,
          __capacity,
          static_cast<key_type>(__empty_key_sentinel),
          static_cast<key_type>(__erased_key_sentinel),
          __pred,
          __probing_scheme)}
  {}

  _CCCL_HIDE_FROM_ABI fixed_capacity_set()                                     = delete;
  _CCCL_HIDE_FROM_ABI fixed_capacity_set(const fixed_capacity_set&)            = delete;
  _CCCL_HIDE_FROM_ABI fixed_capacity_set& operator=(const fixed_capacity_set&) = delete;
  _CCCL_HIDE_FROM_ABI fixed_capacity_set(fixed_capacity_set&&)                 = default;
  _CCCL_HIDE_FROM_ABI fixed_capacity_set& operator=(fixed_capacity_set&&)      = default;

  // A non-defaulted destructor keeps owning storage destruction host-only under NVCC.
  _CCCL_HOST_API ~fixed_capacity_set() {} // NOLINT(modernize-use-equals-default)

  //! @brief Removes every key by restoring the empty sentinel in all slots.
  //!
  //! @note Synchronizes the supplied stream. For asynchronous execution use `clear_async`.
  //! @throws cuda_error if initialization or stream synchronization fails
  //! @param[in] __stream Stream used for clearing
  _CCCL_HOST_API void clear(::cuda::stream_ref __stream)
  {
    __impl_->clear(__stream);
  }

  //! @brief Asynchronously restores every slot to the empty sentinel.
  //!
  //! @throws cuda_error if initialization fails to launch
  //! @param[in] __stream Stream used for clearing
  _CCCL_HOST_API void clear_async(::cuda::stream_ref __stream)
  {
    __impl_->clear_async(__stream);
  }

  //! @brief Reinserts every stored key into new storage of the same capacity.
  //!
  //! @note Synchronizes the supplied stream. For asynchronous execution use `rehash_async`.
  //! @note Requires exclusive access. Refs and storage pointers obtained earlier are invalidated.
  //! @throws cuda_error if allocation, the operation, or stream synchronization fails
  //! @param[in] __stream Stream used for rehashing
  _CCCL_HOST_API void rehash(::cuda::stream_ref __stream)
  {
    rehash_async(__stream);
    __stream.sync();
  }

  //! @brief Reinserts every stored key into new storage of at least `__capacity` slots.
  //!
  //! The new capacity is the smallest valid slot count not less than `__capacity`.
  //! @pre `__capacity` is large enough to hold every stored key.
  //! @note Synchronizes the supplied stream. For asynchronous execution use `rehash_async`.
  //! @note Requires exclusive access. Refs and storage pointers obtained earlier are invalidated.
  //! @note Only available for sets with dynamic capacity.
  //! @throws cuda_error if allocation, the operation, or stream synchronization fails
  //! @throws std::logic_error if a valid capacity cannot be represented
  //! @param[in] __stream Stream used for rehashing
  //! @param[in] __capacity Requested minimum number of slots
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == _Capacity) _CCCL_AND(_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API void rehash(::cuda::stream_ref __stream, size_type __capacity)
  {
    rehash_async(__stream, __capacity);
    __stream.sync();
  }

  //! @brief Asynchronously reinserts every stored key into new storage of the same capacity.
  //!
  //! @note Requires exclusive access. Refs and storage pointers obtained earlier are invalidated.
  //! @throws cuda_error if allocation or the operation fails to launch
  //! @param[in] __stream Stream used for rehashing
  _CCCL_HOST_API void rehash_async(::cuda::stream_ref __stream)
  {
    __impl_->rehash_async(__stream, *this);
  }

  //! @brief Asynchronously reinserts every stored key into new storage of at least `__capacity` slots.
  //!
  //! The new capacity is the smallest valid slot count not less than `__capacity`.
  //! @pre `__capacity` is large enough to hold every stored key.
  //! @note Requires exclusive access. Refs and storage pointers obtained earlier are invalidated.
  //! @note Only available for sets with dynamic capacity.
  //! @throws cuda_error if allocation or the operation fails to launch
  //! @throws std::logic_error if a valid capacity cannot be represented
  //! @param[in] __stream Stream used for rehashing
  //! @param[in] __capacity Requested minimum number of slots
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == _Capacity) _CCCL_AND(_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API void rehash_async(::cuda::stream_ref __stream, size_type __capacity)
  {
    __impl_->rehash_async(__stream, __capacity, *this);
  }

  //! @brief Inserts keys and returns the number of new keys inserted.
  //!
  //! Duplicate keys and keys that cannot fit in the set do not contribute to the count.
  //! @pre No input key equals the empty or erased sentinel.
  //! @note Synchronizes the supplied stream for nonempty input. For asynchronous execution use `insert_async`.
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _InputIt Device-accessible random-access iterator with compatible key values
  //! @param[in] __stream Stream used for insertion
  //! @param[in] __first Beginning of the input range
  //! @param[in] __last End of the input range
  //! @return Number of successfully inserted keys
  template <class _InputIt>
  _CCCL_HOST_API size_type insert(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    return __impl_->insert(__stream, __first, __last, ref());
  }

  //! @brief Asynchronously inserts keys without returning an insertion count.
  //!
  //! Duplicate keys and keys that cannot fit in the set are ignored.
  //! @pre No input key equals the empty or erased sentinel.
  //! @throws cuda_error if insertion fails to launch
  //! @tparam _InputIt Device-accessible random-access iterator with compatible key values
  //! @param[in] __stream Stream used for insertion
  //! @param[in] __first Beginning of the input range
  //! @param[in] __last End of the input range
  template <class _InputIt>
  _CCCL_HOST_API void insert_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    __impl_->insert_async(__stream, __first, __last, ref());
  }

  //! @brief Inserts keys and writes each stored key and whether it was inserted.
  //!
  //! For each input key, writes the stored key and `true` when the key is inserted. If an
  //! equivalent key is already present, writes that stored key, which may differ from the input
  //! key, and `false`. If no slot is available, writes the empty sentinel and `false`.
  //! @pre No input key equals the empty or erased sentinel.
  //! @note If multiple input keys are equivalent, it is unspecified which one is inserted.
  //! @note Synchronizes the supplied stream. For asynchronous execution use `insert_and_find_async`.
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _InputIt Device-accessible random-access iterator with compatible key values
  //! @tparam _FoundIt Device-accessible random-access iterator assignable from `key_type`
  //! @tparam _InsertedIt Device-accessible random-access iterator assignable from `bool`
  //! @param[in] __stream Stream used for insertion
  //! @param[in] __first Beginning of the input range
  //! @param[in] __last End of the input range
  //! @param[out] __found_begin Beginning of the stored-key output range
  //! @param[out] __inserted_begin Beginning of the insertion-status output range
  template <class _InputIt, class _FoundIt, class _InsertedIt>
  _CCCL_HOST_API void insert_and_find(
    ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _FoundIt __found_begin, _InsertedIt __inserted_begin)
  {
    insert_and_find_async(__stream, __first, __last, __found_begin, __inserted_begin);
    __stream.sync();
  }

  //! @brief Asynchronously inserts keys and writes each stored key and whether it was inserted.
  //!
  //! For each input key, writes the stored key and `true` when the key is inserted. If an
  //! equivalent key is already present, writes that stored key, which may differ from the input
  //! key, and `false`. If no slot is available, writes the empty sentinel and `false`.
  //! @pre No input key equals the empty or erased sentinel.
  //! @note If multiple input keys are equivalent, it is unspecified which one is inserted.
  //! @throws cuda_error if insertion fails to launch
  //! @tparam _InputIt Device-accessible random-access iterator with compatible key values
  //! @tparam _FoundIt Device-accessible random-access iterator assignable from `key_type`
  //! @tparam _InsertedIt Device-accessible random-access iterator assignable from `bool`
  //! @param[in] __stream Stream used for insertion
  //! @param[in] __first Beginning of the input range
  //! @param[in] __last End of the input range
  //! @param[out] __found_begin Beginning of the stored-key output range
  //! @param[out] __inserted_begin Beginning of the insertion-status output range
  template <class _InputIt, class _FoundIt, class _InsertedIt>
  _CCCL_HOST_API void insert_and_find_async(
    ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _FoundIt __found_begin, _InsertedIt __inserted_begin)
  {
    __impl_->insert_and_find_async(__stream, __first, __last, __found_begin, __inserted_begin, ref());
  }

  //! @brief Inserts keys whose stencil satisfies `__pred` and returns the number of new keys inserted.
  //!
  //! The key `__first[i]` is inserted when `__pred(__stencil[i])` is true. Duplicate keys and keys
  //! that cannot fit in the set do not contribute to the count.
  //! @pre No selected input key equals the empty or erased sentinel.
  //! @note `__pred` may be invoked more than once for the same stencil element.
  //! @note Synchronizes the supplied stream for nonempty input. For asynchronous execution use `insert_if_async`.
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _InputIt Device-accessible random-access iterator with compatible key values
  //! @tparam _StencilIt Device-accessible random-access iterator whose values are convertible to the
  //! predicate's argument type
  //! @tparam _Predicate Unary callable returning a value convertible to `bool`
  //! @param[in] __stream Stream used for insertion
  //! @param[in] __first Beginning of the input range
  //! @param[in] __last End of the input range
  //! @param[in] __stencil Beginning of the stencil range
  //! @param[in] __pred Predicate applied to each stencil value to select keys for insertion
  //! @return Number of successfully inserted keys
  template <class _InputIt, class _StencilIt, class _Predicate>
  _CCCL_HOST_API size_type
  insert_if(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _StencilIt __stencil, _Predicate __pred)
  {
    return __impl_->insert_if(__stream, __first, __last, __stencil, __pred, ref());
  }

  //! @brief Asynchronously inserts keys whose stencil satisfies `__pred` without returning an insertion count.
  //!
  //! The key `__first[i]` is inserted when `__pred(__stencil[i])` is true. Duplicate keys and keys
  //! that cannot fit in the set are ignored.
  //! @pre No selected input key equals the empty or erased sentinel.
  //! @note `__pred` may be invoked more than once for the same stencil element.
  //! @throws cuda_error if insertion fails to launch
  //! @tparam _InputIt Device-accessible random-access iterator with compatible key values
  //! @tparam _StencilIt Device-accessible random-access iterator whose values are convertible to the
  //! predicate's argument type
  //! @tparam _Predicate Unary callable returning a value convertible to `bool`
  //! @param[in] __stream Stream used for insertion
  //! @param[in] __first Beginning of the input range
  //! @param[in] __last End of the input range
  //! @param[in] __stencil Beginning of the stencil range
  //! @param[in] __pred Predicate applied to each stencil value to select keys for insertion
  template <class _InputIt, class _StencilIt, class _Predicate>
  _CCCL_HOST_API void insert_if_async(
    ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _StencilIt __stencil, _Predicate __pred)
  {
    __impl_->insert_if_async(__stream, __first, __last, __stencil, __pred, ref());
  }

  //! @brief Erases the stored keys equivalent to the input keys.
  //!
  //! Input keys that are not present have no effect. Erased slots are reused by later insertions
  //! and released by `rehash`.
  //! @pre No input key equals the empty or erased sentinel.
  //! @note Synchronizes the supplied stream. For asynchronous execution use `erase_async`.
  //! @throws std::logic_error if the set was constructed without an erased key sentinel
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @param[in] __stream Stream used for erasure
  //! @param[in] __first Beginning of the input range
  //! @param[in] __last End of the input range
  template <class _InputIt>
  _CCCL_HOST_API void erase(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    erase_async(__stream, __first, __last);
    __stream.sync();
  }

  //! @brief Asynchronously erases the stored keys equivalent to the input keys.
  //!
  //! Input keys that are not present have no effect. Erased slots are reused by later insertions
  //! and released by `rehash`.
  //! @pre No input key equals the empty or erased sentinel.
  //! @throws std::logic_error if the set was constructed without an erased key sentinel
  //! @throws cuda_error if erasure fails to launch
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @param[in] __stream Stream used for erasure
  //! @param[in] __first Beginning of the input range
  //! @param[in] __last End of the input range
  template <class _InputIt>
  _CCCL_HOST_API void erase_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    __impl_->erase_async(__stream, __first, __last, ref());
  }

  //! @brief Writes whether each query key is present.
  //!
  //! @pre No query key equals the empty or erased sentinel.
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
  //! @pre No query key equals the empty or erased sentinel.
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
    __impl_->contains_async(__stream, __first, __last, __output_begin, ref());
  }

  //! @brief Writes whether each query key is present, or false for keys not selected by `__pred`.
  //!
  //! For each key `__first[i]`, writes whether the key is present when `__pred(__stencil[i])` is
  //! true; otherwise writes false.
  //! @pre No selected query key equals the empty or erased sentinel.
  //! @note `__pred` may be invoked more than once for the same stencil element.
  //! @note Synchronizes the supplied stream. For asynchronous execution use `contains_if_async`.
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _StencilIt Device-accessible random-access iterator with values convertible to the predicate argument
  //! @tparam _Predicate Unary callable returning a value convertible to `bool`
  //! @tparam _OutputIt Device-accessible random-access iterator assignable from `bool`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[in] __stencil Beginning of the stencil range
  //! @param[in] __pred Predicate applied to the stencil to select the keys to query
  //! @param[out] __output_begin Beginning of the output range
  template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt>
  _CCCL_HOST_API void contains_if(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _OutputIt __output_begin) const
  {
    contains_if_async(__stream, __first, __last, __stencil, __pred, __output_begin);
    __stream.sync();
  }

  //! @brief Asynchronously writes whether each query key is present, or false for keys not selected by `__pred`.
  //!
  //! For each key `__first[i]`, writes whether the key is present when `__pred(__stencil[i])` is
  //! true; otherwise writes false.
  //! @pre No selected query key equals the empty or erased sentinel.
  //! @note `__pred` may be invoked more than once for the same stencil element.
  //! @throws cuda_error if lookup fails to launch
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _StencilIt Device-accessible random-access iterator with values convertible to the predicate argument
  //! @tparam _Predicate Unary callable returning a value convertible to `bool`
  //! @tparam _OutputIt Device-accessible random-access iterator assignable from `bool`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[in] __stencil Beginning of the stencil range
  //! @param[in] __pred Predicate applied to the stencil to select the keys to query
  //! @param[out] __output_begin Beginning of the output range
  template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt>
  _CCCL_HOST_API void contains_if_async(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _OutputIt __output_begin) const
  {
    __impl_->contains_if_async(__stream, __first, __last, __stencil, __pred, __output_begin, ref());
  }

  //! @brief Writes the stored key equivalent to each query key, or the empty sentinel if none is present.
  //!
  //! Unlike `contains`, the output is the stored key, which differs from the query when the key
  //! equality predicate treats distinct values as equivalent.
  //! @pre No query key equals the empty sentinel.
  //! @note Synchronizes the supplied stream. For asynchronous execution use `find_async`.
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _OutputIt Device-accessible random-access iterator assignable from `key_type`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[out] __output_begin Beginning of the output range
  template <class _InputIt, class _OutputIt>
  _CCCL_HOST_API void
  find(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin) const
  {
    find_async(__stream, __first, __last, __output_begin);
    __stream.sync();
  }

  //! @brief Asynchronously writes the stored key equivalent to each query key, or the empty
  //! sentinel if none is present.
  //!
  //! @pre No query key equals the empty sentinel.
  //! @throws cuda_error if lookup fails to launch
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _OutputIt Device-accessible random-access iterator assignable from `key_type`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[out] __output_begin Beginning of the output range
  template <class _InputIt, class _OutputIt>
  _CCCL_HOST_API void
  find_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin) const
  {
    __impl_->find_async(__stream, __first, __last, __output_begin, ref());
  }

  //! @brief For each query key `__first[i]` with `__pred(__stencil[i]) == true`, writes the stored
  //! equivalent key, or the empty sentinel if none is present; writes the empty sentinel otherwise.
  //!
  //! @pre No selected query key equals the empty sentinel.
  //! @pre `__pred` returns the same result for the same stencil value.
  //! @pre The stencil range `[__stencil, __stencil + (__last - __first))` does not overlap the output range.
  //! @note `__pred` may be invoked more than once for the same stencil element.
  //! @note Synchronizes the supplied stream. For asynchronous execution use `find_if_async`.
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _StencilIt Device-accessible random-access iterator whose values are convertible to the
  //! predicate argument
  //! @tparam _Predicate Unary predicate returning a value convertible to `bool`
  //! @tparam _OutputIt Device-accessible random-access iterator assignable from `key_type`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[in] __stencil Beginning of the stencil range
  //! @param[in] __pred Predicate applied to each stencil value to select queries
  //! @param[out] __output_begin Beginning of the output range
  template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt>
  _CCCL_HOST_API void find_if(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _OutputIt __output_begin) const
  {
    find_if_async(__stream, __first, __last, __stencil, __pred, __output_begin);
    __stream.sync();
  }

  //! @brief Asynchronously, for each query key `__first[i]` with `__pred(__stencil[i]) == true`,
  //! writes the stored equivalent key, or the empty sentinel if none is present; writes the empty
  //! sentinel otherwise.
  //!
  //! @pre No selected query key equals the empty sentinel.
  //! @pre `__pred` returns the same result for the same stencil value.
  //! @pre The stencil range `[__stencil, __stencil + (__last - __first))` does not overlap the output range.
  //! @note `__pred` may be invoked more than once for the same stencil element.
  //! @throws cuda_error if lookup fails to launch
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _StencilIt Device-accessible random-access iterator whose values are convertible to the
  //! predicate argument
  //! @tparam _Predicate Unary predicate returning a value convertible to `bool`
  //! @tparam _OutputIt Device-accessible random-access iterator assignable from `key_type`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[in] __stencil Beginning of the stencil range
  //! @param[in] __pred Predicate applied to each stencil value to select queries
  //! @param[out] __output_begin Beginning of the output range
  template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt>
  _CCCL_HOST_API void find_if_async(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _OutputIt __output_begin) const
  {
    __impl_->find_if_async(__stream, __first, __last, __stencil, __pred, __output_begin, ref());
  }

  //! @brief Applies `__callback_op` to a copy of the stored key equivalent to each query key.
  //!
  //! Query keys that are not present in the set contribute no callback invocation. The callback
  //! receives the stored key, which differs from the query when the key equality predicate treats
  //! distinct values as equivalent.
  //! @pre No query key equals the empty or erased sentinel.
  //! @note Synchronizes the supplied stream. For asynchronous execution use `for_each_async`.
  //! @note The return value of `__callback_op`, if any, is ignored.
  //! @note The order in which matches are visited is implementation-defined.
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _CallbackOp Unary callable invocable with `key_type`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[in] __callback_op Function applied to every matching stored key
  template <class _InputIt, class _CallbackOp>
  _CCCL_HOST_API void
  for_each(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _CallbackOp __callback_op) const
  {
    for_each_async(__stream, __first, __last, __callback_op);
    __stream.sync();
  }

  //! @brief Asynchronously applies `__callback_op` to a copy of the stored key equivalent to each
  //! query key.
  //!
  //! Query keys that are not present in the set contribute no callback invocation.
  //! @pre No query key equals the empty or erased sentinel.
  //! @note The return value of `__callback_op`, if any, is ignored.
  //! @note The order in which matches are visited is implementation-defined.
  //! @throws cuda_error if the operation fails to launch
  //! @tparam _InputIt Device-accessible random-access iterator with compatible query keys
  //! @tparam _CallbackOp Unary callable invocable with `key_type`
  //! @param[in] __stream Stream used for lookup
  //! @param[in] __first Beginning of the query range
  //! @param[in] __last End of the query range
  //! @param[in] __callback_op Function applied to every matching stored key
  template <class _InputIt, class _CallbackOp>
  _CCCL_HOST_API void
  for_each_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _CallbackOp __callback_op) const
  {
    __impl_->for_each_async(__stream, __first, __last, __callback_op, ref());
  }

  //! @brief Copies every stored key to the output range.
  //!
  //! @pre The output range can hold every stored key.
  //! @note Synchronizes the supplied stream.
  //! @note The output order is implementation-defined and may differ between calls.
  //! @throws cuda_error if the operation or stream synchronization fails
  //! @tparam _OutputIt Device-accessible random-access iterator assignable from `key_type`
  //! @param[in] __stream Stream used for retrieval
  //! @param[out] __output_begin Beginning of the output range
  //! @return Iterator past the last written key
  template <class _OutputIt>
  [[nodiscard]] _CCCL_HOST_API _OutputIt retrieve_all(::cuda::stream_ref __stream, _OutputIt __output_begin) const
  {
    return __impl_->retrieve_all(__stream, __output_begin);
  }

  //! @brief Returns the total number of slots.
  //! @return The valid, rounded slot count
  [[nodiscard]] _CCCL_HOST_API size_type capacity() const noexcept
  {
    return __impl_->capacity();
  }

  //! @brief Returns the slot-storage device pointer, including empty slots.
  //! @return The storage pointer; stored keys must not be modified directly
  [[nodiscard]] _CCCL_HOST_API value_type* data() const noexcept
  {
    return __impl_->data();
  }

  //! @brief Returns the reserved empty key value.
  //! @return The empty key sentinel
  [[nodiscard]] _CCCL_HOST_API key_type empty_key_sentinel() const
  {
    return __impl_->empty_key_sentinel();
  }

  //! @brief Returns the reserved erased key value.
  //! @return The erased key sentinel, or the empty key sentinel without erasure support
  [[nodiscard]] _CCCL_HOST_API key_type erased_key_sentinel() const
  {
    return __impl_->erased_key_sentinel();
  }

  //! @brief Returns the key equality predicate.
  //! @return The key equality predicate
  [[nodiscard]] _CCCL_HOST_API key_equal key_eq() const
  {
    return __impl_->key_eq();
  }

  //! @brief Returns the hash function.
  //! @return The hash function
  [[nodiscard]] _CCCL_HOST_API hasher hash_function() const
  {
    return __impl_->hash_function();
  }

  //! @brief Returns the probing scheme.
  //! @return The probing scheme
  [[nodiscard]] _CCCL_HOST_API probing_scheme_type probing_scheme() const
  {
    return __impl_->probing_scheme();
  }

  //! @brief Returns a device-usable non-owning reference to the set.
  //!
  //! The ref borrows slot storage, which must outlive every operation using it. Copies of
  //! the sentinels, equality predicate, and probing scheme are retained in the ref.
  //! @return A reference to this set's storage
  [[nodiscard]] _CCCL_HOST_API ref_type ref() const
  {
    const auto __slots = typename ref_type::storage_span_type{data(), capacity()};
    return detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel())
           ? ref_type{empty_key<_Key>{empty_key_sentinel()}, key_eq(), probing_scheme(), __slots}
           : ref_type{empty_key<_Key>{empty_key_sentinel()},
                      erased_key<_Key>{erased_key_sentinel()},
                      key_eq(),
                      probing_scheme(),
                      __slots};
  }
};
} // namespace cuda::experimental::cuco

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)
#endif // _CUDAX___CUCO_FIXED_CAPACITY_SET_CUH
