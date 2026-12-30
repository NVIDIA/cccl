//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_FIXED_CAPACITY_MAP_CUH
#define _CUDAX___CUCO_FIXED_CAPACITY_MAP_CUH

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
#  include <cuda/__iterator/zip_iterator.h>
#  include <cuda/__memory_pool/device_memory_pool.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/std/__atomic/scopes.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__functional/operations.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__memory/unique_ptr.h>
#  include <cuda/std/__utility/pair.h>

#  include <cuda/experimental/__cuco/capacity.cuh>
#  include <cuda/experimental/__cuco/detail/bitwise_compare.cuh>
#  include <cuda/experimental/__cuco/detail/open_addressing/open_addressing_impl.cuh>
#  include <cuda/experimental/__cuco/fixed_capacity_map_ref.cuh>
#  include <cuda/experimental/__cuco/probing_scheme.cuh>
#  include <cuda/experimental/__cuco/types.cuh>

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco
{
//! @brief A GPU-accelerated, unordered, associative container of key-value pairs with unique keys.
//!
//! Allows constant-time inserts, lookups, and erases from device code. Many threads may perform
//! the same kind of operation concurrently (e.g. concurrent inserts, or concurrent lookups).
//! Storage is bulk-allocated ahead of time and requires the user to provide sentinel values
//! for empty and, optionally, erased keys. `_KeyEqual` must not treat any other key as equivalent to
//! the erased key sentinel, otherwise erased slots match that key.
//!
//! @note Concurrent inserts, concurrent lookups, and concurrent erases are supported separately.
//! Operations of different kinds must not overlap: lookups read the slots non-atomically, and an
//! `insert_or_assign` that overlaps an erase of the same key can store its value in the erased slot.
//! The value is then lost, and a later insertion that reuses the slot may never return.
//! @note `_Capacity` is a span-style `size_t` non-type parameter holding the *valid* (post-rounding)
//! slot count, or `cuda::std::dynamic_extent` (the default) for runtime-sized maps. Obtain a valid
//! value with `cuco::make_valid_capacity`.
//!
//! @tparam _Key Key type. Requires `cuda::is_bitwise_comparable_v<_Key>`
//! @tparam _Tp Mapped value type. `insert_and_find` requires `cuda::is_bitwise_comparable_v<_Tp>`;
//! use `CUDAX_CUCO_DECLARE_BITWISE_COMPARABLE` to explicitly opt in when safe.
//! @tparam _Capacity Requested slot count, or `cuda::std::dynamic_extent` for runtime sizing
//! @tparam _Scope Thread scope for atomic operations
//! @tparam _KeyEqual Key equality comparator
//! @tparam _ProbingScheme Probing scheme type
//! @tparam _BucketSize Slots per bucket
//! @tparam _MemoryResource Memory resource for device storage
template <class _Key,
          class _Tp,
          ::cuda::std::size_t _Capacity = ::cuda::std::dynamic_extent,
          ::cuda::thread_scope _Scope   = ::cuda::thread_scope_device,
          class _KeyEqual               = ::cuda::std::equal_to<_Key>,
          class _ProbingScheme          = linear_probing<4, ::cuda::hash<_Key>>,
          int _BucketSize               = 1,
          class _MemoryResource         = ::cuda::device_memory_pool_ref>
class fixed_capacity_map
{
public:
  using key_type            = _Key; ///< Key type
  using mapped_type         = _Tp; ///< Payload (mapped value) type
  using value_type          = ::cuda::std::pair<_Key, _Tp>; ///< Key-payload pair type
  using size_type           = ::cuda::std::size_t; ///< Size type
  using key_equal           = _KeyEqual; ///< Key equality comparator type
  using probing_scheme_type = _ProbingScheme; ///< Probing scheme type
  using hasher              = typename probing_scheme_type::hasher; ///< Hash function type

  static constexpr auto cg_size      = _ProbingScheme::cg_size; ///< Cooperative-group size used for probing
  static constexpr auto bucket_size  = _BucketSize; ///< Number of slots per bucket
  static constexpr auto thread_scope = _Scope; ///< CUDA thread scope for atomic operations

  static_assert(_Capacity == ::cuda::std::dynamic_extent || is_valid_capacity<_ProbingScheme, _BucketSize>(_Capacity),
                "Capacity must be a valid open-addressing capacity; obtain it via cuco::make_valid_capacity");

  //! @brief Valid (post-rounding) slot count; `cuda::std::dynamic_extent` for dynamic maps.
  static constexpr size_type capacity_v = _Capacity;

  using ref_type =
    fixed_capacity_map_ref<_Key, _Tp, _Scope, _KeyEqual, _ProbingScheme, _BucketSize, _Capacity>; ///< Device
                                                                                                  ///< non-owning
                                                                                                  ///< ref type

private:
  using __impl_type _CCCL_NODEBUG = __open_addressing::
    __open_addressing_impl<_Key, value_type, _Scope, _KeyEqual, _ProbingScheme, _BucketSize, _MemoryResource>;

  ::cuda::std::unique_ptr<__impl_type> __impl;
  mapped_type __empty_value_sentinel;

  //! @brief Synchronizes the CUDA stream.
  _CCCL_HOST_API static void __sync(::cuda::stream_ref __stream)
  {
    __stream.sync();
  }

public:
  //! @brief Constructs a map with static capacity (encoded in `_Capacity`) and no erasure.
  //!
  //! @param __stream Stream used for allocation and initialization
  //! @param __mr Memory resource for device storage
  //! @param __empty_key_sentinel Sentinel indicating an empty key slot
  //! @param __empty_value_sentinel Sentinel indicating an empty payload
  //! @param __pred Key equality binary callable
  //! @param __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C != ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_map(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    empty_key<_Key> __empty_key_sentinel,
    empty_value<_Tp> __empty_value_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl{::cuda::std::make_unique<__impl_type>(
          __stream,
          __mr,
          _Capacity,
          value_type{key_type(__empty_key_sentinel), mapped_type(__empty_value_sentinel)},
          __pred,
          __probing_scheme)}
      , __empty_value_sentinel{mapped_type(__empty_value_sentinel)}
  {}

  //! @brief Constructs a map with dynamic capacity and no erasure.
  //!
  //! @param __stream Stream used for allocation and initialization
  //! @param __mr Memory resource for device storage
  //! @param __capacity Requested slot count (prime/stride-adjusted internally)
  //! @param __empty_key_sentinel Sentinel indicating an empty key slot
  //! @param __empty_value_sentinel Sentinel indicating an empty payload
  //! @param __pred Key equality binary callable
  //! @param __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_map(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    size_type __capacity,
    empty_key<_Key> __empty_key_sentinel,
    empty_value<_Tp> __empty_value_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl{::cuda::std::make_unique<__impl_type>(
          __stream,
          __mr,
          __capacity,
          value_type{key_type(__empty_key_sentinel), mapped_type(__empty_value_sentinel)},
          __pred,
          __probing_scheme)}
      , __empty_value_sentinel{mapped_type(__empty_value_sentinel)}
  {}

  //! @brief Constructs a map sized by a target load factor (dynamic capacity only).
  //!
  //! @param __stream Stream used for allocation and initialization
  //! @param __mr Memory resource for device storage
  //! @param __n Expected number of keys
  //! @param __desired_load_factor Target load factor in (0, 1]
  //! @param __empty_key_sentinel Sentinel indicating an empty key slot
  //! @param __empty_value_sentinel Sentinel indicating an empty payload
  //! @param __pred Key equality binary callable
  //! @param __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_map(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    size_type __n,
    double __desired_load_factor,
    empty_key<_Key> __empty_key_sentinel,
    empty_value<_Tp> __empty_value_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl{::cuda::std::make_unique<__impl_type>(
          __stream,
          __mr,
          __n,
          __desired_load_factor,
          value_type{key_type(__empty_key_sentinel), mapped_type(__empty_value_sentinel)},
          __pred,
          __probing_scheme)}
      , __empty_value_sentinel{mapped_type(__empty_value_sentinel)}
  {}

  //! @brief Constructs a map with static capacity and erasure support.
  //!
  //! @param __stream Stream used for allocation and initialization
  //! @param __mr Memory resource for device storage
  //! @param __empty_key_sentinel Sentinel indicating an empty key slot
  //! @param __empty_value_sentinel Sentinel indicating an empty payload
  //! @param __erased_key_sentinel Sentinel indicating an erased key slot
  //! @param __pred Key equality binary callable
  //! @param __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C != ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_map(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    empty_key<_Key> __empty_key_sentinel,
    empty_value<_Tp> __empty_value_sentinel,
    erased_key<_Key> __erased_key_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl{::cuda::std::make_unique<__impl_type>(
          __stream,
          __mr,
          _Capacity,
          value_type{key_type(__empty_key_sentinel), mapped_type(__empty_value_sentinel)},
          key_type(__erased_key_sentinel),
          __pred,
          __probing_scheme)}
      , __empty_value_sentinel{mapped_type(__empty_value_sentinel)}
  {}

  //! @brief Constructs a map with dynamic capacity and erasure support.
  //!
  //! @param __stream Stream used for allocation and initialization
  //! @param __mr Memory resource for device storage
  //! @param __capacity Requested slot count (prime/stride-adjusted internally)
  //! @param __empty_key_sentinel Sentinel indicating an empty key slot
  //! @param __empty_value_sentinel Sentinel indicating an empty payload
  //! @param __erased_key_sentinel Sentinel indicating an erased key slot
  //! @param __pred Key equality binary callable
  //! @param __probing_scheme Probing scheme
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API fixed_capacity_map(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    size_type __capacity,
    empty_key<_Key> __empty_key_sentinel,
    empty_value<_Tp> __empty_value_sentinel,
    erased_key<_Key> __erased_key_sentinel,
    const _KeyEqual& __pred                = {},
    const _ProbingScheme& __probing_scheme = {})
      : __impl{::cuda::std::make_unique<__impl_type>(
          __stream,
          __mr,
          __capacity,
          value_type{key_type(__empty_key_sentinel), mapped_type(__empty_value_sentinel)},
          key_type(__erased_key_sentinel),
          __pred,
          __probing_scheme)}
      , __empty_value_sentinel{mapped_type(__empty_value_sentinel)}
  {}

  // ===== Clear =====

  //! @brief Erases all elements from the container. After this call, `size()` returns zero.
  //!
  //! @param __stream CUDA stream this operation is executed in
  void clear(::cuda::stream_ref __stream)
  {
    __impl->clear(__stream);
  }

  //! @brief Asynchronously erases all elements from the container. After this call, `size()`
  //! returns zero.
  //!
  //! @param __stream CUDA stream this operation is executed in
  void clear_async(::cuda::stream_ref __stream)
  {
    __impl->clear_async(__stream);
  }

  // ===== Insert =====

  //! @brief Inserts all keys in the range `[__first, __last)` and returns the number of successful
  //! insertions.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `insert_async`.
  //!
  //! @tparam _InputIt Device accessible random access input iterator whose `value_type` is
  //! convertible to the map's `value_type`
  //!
  //! @param __stream CUDA stream used for insert
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //!
  //! @return Number of successful insertions
  template <class _InputIt>
  size_type insert(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    return __impl->insert(__stream, __first, __last, ref());
  }

  //! @brief Asynchronously inserts all keys in the range `[__first, __last)`.
  //!
  //! @tparam _InputIt Device accessible random access input iterator whose `value_type` is
  //! convertible to the map's `value_type`
  //!
  //! @param __stream CUDA stream used for insert
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  template <class _InputIt>
  void insert_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    __impl->insert_async(__stream, __first, __last, ref());
  }

  //! @brief Inserts each key-value pair and returns its stored mapped value and insertion status.
  //!
  //! For each input pair, writes the stored mapped value and `true` when the pair is inserted. If
  //! an equivalent key is already present, leaves the existing pair unchanged, writes its mapped
  //! value, and writes `false`. If no slot is available, writes `empty_value_sentinel()` and
  //! `false`.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `insert_and_find_async`.
  //! @note If multiple input pairs have equivalent keys, it is unspecified which pair is inserted.
  //! @pre Input and stored mapped values must not equal `empty_value_sentinel()`.
  //! @pre Concurrent operations on this map must also use `insert_and_find` or `insert_and_find_async`.
  //! @throws cuda_error if the operation fails to launch or stream synchronization fails
  //!
  //! @tparam _InputIt Device accessible random access input iterator whose value type is
  //! convertible to the map's `value_type`
  //! @tparam _FoundIt Device accessible random access output iterator assignable from `mapped_type`
  //! @tparam _InsertedIt Device accessible random access output iterator assignable from `bool`
  //!
  //! @param[in] __stream CUDA stream used for insert
  //! @param[in] __first Beginning of the sequence of key-value pairs
  //! @param[in] __last End of the sequence of key-value pairs
  //! @param[out] __found_begin Beginning of the mapped-value output sequence
  //! @param[out] __inserted_begin Beginning of the insertion-status output sequence
  template <class _InputIt, class _FoundIt, class _InsertedIt>
  _CCCL_HOST_API void insert_and_find(
    ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _FoundIt __found_begin, _InsertedIt __inserted_begin)
  {
    insert_and_find_async(__stream, __first, __last, __found_begin, __inserted_begin);
    __sync(__stream);
  }

  //! @brief Asynchronously inserts each key-value pair and returns its stored mapped value and
  //! insertion status.
  //!
  //! For each input pair, writes the stored mapped value and `true` when the pair is inserted. If
  //! an equivalent key is already present, leaves the existing pair unchanged, writes its mapped
  //! value, and writes `false`. If no slot is available, writes `empty_value_sentinel()` and
  //! `false`.
  //!
  //! @note If multiple input pairs have equivalent keys, it is unspecified which pair is inserted.
  //! @pre Input and stored mapped values must not equal `empty_value_sentinel()`.
  //! @pre Concurrent operations on this map must also use `insert_and_find` or `insert_and_find_async`.
  //! @throws cuda_error if the operation fails to launch
  //!
  //! @tparam _InputIt Device accessible random access input iterator whose value type is
  //! convertible to the map's `value_type`
  //! @tparam _FoundIt Device accessible random access output iterator assignable from `mapped_type`
  //! @tparam _InsertedIt Device accessible random access output iterator assignable from `bool`
  //!
  //! @param[in] __stream CUDA stream used for insert
  //! @param[in] __first Beginning of the sequence of key-value pairs
  //! @param[in] __last End of the sequence of key-value pairs
  //! @param[out] __found_begin Beginning of the mapped-value output sequence
  //! @param[out] __inserted_begin Beginning of the insertion-status output sequence
  template <class _InputIt, class _FoundIt, class _InsertedIt>
  _CCCL_HOST_API void insert_and_find_async(
    ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _FoundIt __found_begin, _InsertedIt __inserted_begin)
  {
    __impl->insert_and_find_async(__stream, __first, __last, __found_begin, __inserted_begin, ref());
  }

  //! @brief Inserts keys in `[__first, __last)` whose stencil satisfies `__pred`.
  //!
  //! The key-value pair `__first[i]` is inserted when `__pred(__stencil[i])` is true.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `insert_if_async`.
  //!
  //! @tparam _InputIt Device accessible random access input iterator whose value type is
  //! convertible to the map's `value_type`
  //! @tparam _StencilIt Device accessible random access iterator whose value type is convertible to
  //! `_Predicate`'s argument type
  //! @tparam _Predicate Unary callable returning a value convertible to `bool`
  //!
  //! @param __stream CUDA stream used for insert
  //! @param __first Beginning of the sequence of key-value pairs
  //! @param __last End of the sequence of key-value pairs
  //! @param __stencil Beginning of the stencil sequence
  //! @param __pred Predicate applied to the stencil to determine which elements to insert
  //!
  //! @return Number of successful insertions
  template <class _InputIt, class _StencilIt, class _Predicate>
  _CCCL_HOST_API size_type
  insert_if(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _StencilIt __stencil, _Predicate __pred)
  {
    return __impl->insert_if(__stream, __first, __last, __stencil, __pred, ref());
  }

  //! @brief Asynchronously inserts keys in `[__first, __last)` whose stencil satisfies `__pred`.
  //!
  //! The key-value pair `__first[i]` is inserted when `__pred(__stencil[i])` is true.
  //!
  //! @tparam _InputIt Device accessible random access input iterator whose value type is
  //! convertible to the map's `value_type`
  //! @tparam _StencilIt Device accessible random access iterator whose value type is convertible to
  //! `_Predicate`'s argument type
  //! @tparam _Predicate Unary callable returning a value convertible to `bool`
  //!
  //! @param __stream CUDA stream used for insert
  //! @param __first Beginning of the sequence of key-value pairs
  //! @param __last End of the sequence of key-value pairs
  //! @param __stencil Beginning of the stencil sequence
  //! @param __pred Predicate applied to the stencil to determine which elements to insert
  template <class _InputIt, class _StencilIt, class _Predicate>
  _CCCL_HOST_API void insert_if_async(
    ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _StencilIt __stencil, _Predicate __pred)
  {
    __impl->insert_if_async(__stream, __first, __last, __stencil, __pred, ref());
  }

  //! @brief Inserts pairs in `[__first, __last)` or assigns their mapped values if the keys exist.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use `insert_or_assign_async`.
  //! @note If multiple input pairs have equivalent keys, the final mapped value is unspecified.
  //!
  //! @tparam _InputIt Device accessible random access iterator with values convertible to `value_type`
  //! @param[in] __stream CUDA stream used for insert or assign
  //! @param[in] __first Beginning of the sequence of key-value pairs
  //! @param[in] __last End of the sequence of key-value pairs
  //!
  //! @throws cuda_error if the operation fails
  template <class _InputIt>
  _CCCL_HOST_API void insert_or_assign(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    insert_or_assign_async(__stream, __first, __last);
    __stream.sync();
  }

  //! @brief Asynchronously inserts pairs or assigns their mapped values if the keys exist.
  //!
  //! @note If multiple input pairs have equivalent keys, the final mapped value is unspecified.
  //!
  //! @tparam _InputIt Device accessible random access iterator with values convertible to `value_type`
  //! @param[in] __stream CUDA stream used for insert or assign
  //! @param[in] __first Beginning of the sequence of key-value pairs
  //! @param[in] __last End of the sequence of key-value pairs
  //!
  //! @throws cuda_error if the operation fails
  template <class _InputIt>
  _CCCL_HOST_API void insert_or_assign_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    __impl->insert_or_assign_async(__stream, __first, __last, ref());
  }

  // ===== Erase =====

  //! @brief Erases the elements whose keys are equivalent to the keys in `[__first, __last)`.
  //!
  //! Keys that are not present have no effect. Erased slots are reused by later insertions and
  //! released by `rehash`.
  //!
  //! @pre No input key equals the empty key sentinel or is equivalent to the erased key sentinel.
  //! @note This function synchronizes the given stream. For asynchronous execution use `erase_async`.
  //!
  //! @tparam _InputIt Device accessible random access input iterator with compatible query keys
  //!
  //! @param[in] __stream CUDA stream used for erase
  //! @param[in] __first Beginning of the sequence of keys
  //! @param[in] __last End of the sequence of keys
  //!
  //! @throws std::logic_error if the map was constructed without an erased key sentinel
  //! @throws cuda_error if the operation or stream synchronization fails
  template <class _InputIt>
  _CCCL_HOST_API void erase(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    erase_async(__stream, __first, __last);
    __sync(__stream);
  }

  //! @brief Asynchronously erases the elements whose keys are equivalent to the keys in
  //! `[__first, __last)`.
  //!
  //! Keys that are not present have no effect. Erased slots are reused by later insertions and
  //! released by `rehash`.
  //!
  //! @pre No input key equals the empty key sentinel or is equivalent to the erased key sentinel.
  //!
  //! @tparam _InputIt Device accessible random access input iterator with compatible query keys
  //!
  //! @param[in] __stream CUDA stream used for erase
  //! @param[in] __first Beginning of the sequence of keys
  //! @param[in] __last End of the sequence of keys
  //!
  //! @throws std::logic_error if the map was constructed without an erased key sentinel
  //! @throws cuda_error if the operation fails to launch
  template <class _InputIt>
  _CCCL_HOST_API void erase_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    __impl->erase_async(__stream, __first, __last, ref());
  }

  // ===== Contains =====

  //! @brief Indicates whether each key in `[__first, __last)` is contained in the map.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `contains_async`.
  //!
  //! @tparam _InputIt Device accessible input iterator
  //! @tparam _OutputIt Device accessible output iterator assignable from `bool`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __output_begin Beginning of the output sequence of booleans
  template <class _InputIt, class _OutputIt>
  void contains(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin) const
  {
    contains_async(__stream, __first, __last, __output_begin);
    __sync(__stream);
  }

  //! @brief Asynchronously indicates whether each key in `[__first, __last)` is contained in the map.
  //!
  //! @tparam _InputIt Device accessible input iterator
  //! @tparam _OutputIt Device accessible output iterator assignable from `bool`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __output_begin Beginning of the output sequence of booleans
  template <class _InputIt, class _OutputIt>
  void contains_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin) const
  {
    __impl->contains_async(__stream, __first, __last, __output_begin, ref());
  }

  //! @brief Indicates whether each selected key in `[__first, __last)` is contained in the map.
  //!
  //! For each key `__first[i]`, writes whether the key is present when `__pred(__stencil[i])` is
  //! true; otherwise writes false.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `contains_if_async`.
  //!
  //! @tparam _InputIt Device accessible random access input iterator
  //! @tparam _StencilIt Device accessible random access iterator whose value type is convertible to
  //! `_Predicate`'s argument type
  //! @tparam _Predicate Unary callable returning a value convertible to `bool`
  //! @tparam _OutputIt Device accessible random access output iterator assignable from `bool`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __stencil Beginning of the stencil sequence
  //! @param __pred Predicate applied to the stencil to determine which keys to query
  //! @param __output_begin Beginning of the output sequence of booleans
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
    __sync(__stream);
  }

  //! @brief Asynchronously indicates whether each selected key in `[__first, __last)` is contained
  //! in the map.
  //!
  //! For each key `__first[i]`, writes whether the key is present when `__pred(__stencil[i])` is
  //! true; otherwise writes false.
  //!
  //! @tparam _InputIt Device accessible random access input iterator
  //! @tparam _StencilIt Device accessible random access iterator whose value type is convertible to
  //! `_Predicate`'s argument type
  //! @tparam _Predicate Unary callable returning a value convertible to `bool`
  //! @tparam _OutputIt Device accessible random access output iterator assignable from `bool`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __stencil Beginning of the stencil sequence
  //! @param __pred Predicate applied to the stencil to determine which keys to query
  //! @param __output_begin Beginning of the output sequence of booleans
  template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt>
  _CCCL_HOST_API void contains_if_async(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _OutputIt __output_begin) const
  {
    __impl->contains_if_async(__stream, __first, __last, __stencil, __pred, __output_begin, ref());
  }

  // ===== Find =====

  //! @brief For each key in `[__first, __last)` writes the associated payload, or `empty_value_sentinel()`
  //! if the key is not present.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use `find_async`.
  //!
  //! @tparam _InputIt Device accessible input iterator
  //! @tparam _OutputIt Device accessible output iterator assignable from `mapped_type`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __output_begin Beginning of the output sequence of payloads
  template <class _InputIt, class _OutputIt>
  void find(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin) const
  {
    find_async(__stream, __first, __last, __output_begin);
    __sync(__stream);
  }

  //! @brief Asynchronously, for each key in `[__first, __last)` writes the associated payload, or
  //! `empty_value_sentinel()` if the key is not present.
  //!
  //! @tparam _InputIt Device accessible input iterator
  //! @tparam _OutputIt Device accessible output iterator assignable from `mapped_type`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __output_begin Beginning of the output sequence of payloads
  template <class _InputIt, class _OutputIt>
  void find_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin) const
  {
    __impl->find_async(__stream, __first, __last, __output_begin, ref());
  }

  //! @brief For each key `__first[i]` with `__pred(__stencil[i]) == true` writes the associated payload,
  //! or `empty_value_sentinel()` if the key is not present; writes `empty_value_sentinel()` for the rest.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use `find_if_async`.
  //!
  //! @tparam _InputIt Device accessible input iterator
  //! @tparam _StencilIt Device accessible random access iterator whose value type is convertible to
  //!         `_Predicate`'s argument type
  //! @tparam _Predicate Unary callable returning `bool`
  //! @tparam _OutputIt Device accessible output iterator assignable from `mapped_type`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __stencil Beginning of the stencil sequence
  //! @param __pred Predicate applied to the stencil to determine which keys to query
  //! @param __output_begin Beginning of the output sequence of payloads
  template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt>
  void find_if(::cuda::stream_ref __stream,
               _InputIt __first,
               _InputIt __last,
               _StencilIt __stencil,
               _Predicate __pred,
               _OutputIt __output_begin) const
  {
    find_if_async(__stream, __first, __last, __stencil, __pred, __output_begin);
    __sync(__stream);
  }

  //! @brief Asynchronous version of `find_if`.
  //!
  //! @tparam _InputIt Device accessible input iterator
  //! @tparam _StencilIt Device accessible random access iterator whose value type is convertible to
  //!         `_Predicate`'s argument type
  //! @tparam _Predicate Unary callable returning `bool`
  //! @tparam _OutputIt Device accessible output iterator assignable from `mapped_type`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __stencil Beginning of the stencil sequence
  //! @param __pred Predicate applied to the stencil to determine which keys to query
  //! @param __output_begin Beginning of the output sequence of payloads
  template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt>
  void find_if_async(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _OutputIt __output_begin) const
  {
    __impl->find_if_async(__stream, __first, __last, __stencil, __pred, __output_begin, ref());
  }

  // ===== For Each =====

  //! @brief Applies `__callback_op` to a copy of every element whose key is equivalent to a key in
  //! `[__first, __last)`.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use `for_each_async`.
  //! @note Keys in `[__first, __last)` that are not present in the map contribute no callback invocation.
  //! @note The callback is invoked with a copy of the matching slot, so mutating its argument does
  //! not modify the map.
  //! @note The return value of `__callback_op`, if any, is ignored.
  //! @note The order in which matches are visited is implementation-defined.
  //!
  //! @tparam _InputIt Device accessible input iterator
  //! @tparam _CallbackOp Unary callable invocable with `value_type`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __callback_op Function to apply to every matching element
  template <class _InputIt, class _CallbackOp>
  _CCCL_HOST_API void
  for_each(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _CallbackOp __callback_op) const
  {
    for_each_async(__stream, __first, __last, __callback_op);
    __sync(__stream);
  }

  //! @brief Asynchronous version of `for_each`.
  //!
  //! @note Keys in `[__first, __last)` that are not present in the map contribute no callback invocation.
  //! @note The callback is invoked with a copy of the matching slot, so mutating its argument does
  //! not modify the map.
  //! @note The return value of `__callback_op`, if any, is ignored.
  //! @note The order in which matches are visited is implementation-defined.
  //!
  //! @tparam _InputIt Device accessible input iterator
  //! @tparam _CallbackOp Unary callable invocable with `value_type`
  //!
  //! @param __stream CUDA stream used for executing the kernels
  //! @param __first Beginning of the sequence of keys
  //! @param __last End of the sequence of keys
  //! @param __callback_op Function to apply to every matching element
  template <class _InputIt, class _CallbackOp>
  _CCCL_HOST_API void
  for_each_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _CallbackOp __callback_op) const
  {
    __impl->for_each_async(__stream, __first, __last, __callback_op, ref());
  }

  // ===== Retrieve All =====

  //! @brief Retrieves all keys and their associated mapped values.
  //!
  //! @note This function synchronizes the given stream.
  //! @note The output order is implementation-defined and may differ between calls.
  //! @note Behavior is undefined if either output range is smaller than the number of elements in
  //! the map.
  //!
  //! @tparam _KeyOutputIt Device-accessible random access output iterator assignable from
  //! `key_type`
  //! @tparam _ValueOutputIt Device-accessible random access output iterator assignable from
  //! `mapped_type`
  //!
  //! @param __stream CUDA stream used for this operation
  //! @param __keys_out Beginning of the key output range
  //! @param __values_out Beginning of the mapped-value output range
  //!
  //! @return Pair of iterators indicating the ends of the output ranges
  template <class _KeyOutputIt, class _ValueOutputIt>
  [[nodiscard]] _CCCL_HOST_API ::cuda::std::pair<_KeyOutputIt, _ValueOutputIt>
  retrieve_all(::cuda::stream_ref __stream, _KeyOutputIt __keys_out, _ValueOutputIt __values_out) const
  {
    const auto __zipped_out_begin = ::cuda::make_zip_iterator(__keys_out, __values_out);
    const auto __zipped_out_end   = __impl->retrieve_all(__stream, __zipped_out_begin);
    const auto __num_out          = __zipped_out_end - __zipped_out_begin;

    return {__keys_out + __num_out, __values_out + __num_out};
  }

  // ===== Rehash =====

  //! @brief Rebuilds the map in new storage without changing its capacity.
  //!
  //! Only occupied slots are reinserted, removing erased-key sentinels from the storage.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `rehash_async`.
  //!
  //! @param __stream CUDA stream used for this operation
  _CCCL_HOST_API void rehash(::cuda::stream_ref __stream)
  {
    rehash_async(__stream);
    __sync(__stream);
  }

  //! @brief Changes the map's capacity and rebuilds it in new storage.
  //!
  //! Changes the capacity to the smallest valid value that is not less than `__capacity`. Only
  //! occupied slots are reinserted, removing erased-key sentinels from the storage.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `rehash_async`.
  //! @note Behavior is undefined if `__capacity` is insufficient to store all contained elements.
  //! @note This overload is only available for dynamically sized containers.
  //!
  //! @param __stream CUDA stream used for this operation
  //! @param __capacity Requested new capacity
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == _Capacity) _CCCL_AND(_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API void rehash(::cuda::stream_ref __stream, size_type __capacity)
  {
    rehash_async(__stream, __capacity);
    __sync(__stream);
  }

  //! @brief Asynchronously rebuilds the map in new storage without changing its capacity.
  //!
  //! Only occupied slots are reinserted, removing erased-key sentinels from the storage.
  //!
  //! @param __stream CUDA stream used for this operation
  _CCCL_HOST_API void rehash_async(::cuda::stream_ref __stream)
  {
    __impl->rehash_async(__stream, *this);
  }

  //! @brief Asynchronously changes the map's capacity and rebuilds it in new storage.
  //!
  //! Changes the capacity to the smallest valid value that is not less than `__capacity`. Only
  //! occupied slots are reinserted, removing erased-key sentinels from the storage.
  //!
  //! @note Behavior is undefined if `__capacity` is insufficient to store all contained elements.
  //! @note This overload is only available for dynamically sized containers.
  //!
  //! @param __stream CUDA stream used for this operation
  //! @param __capacity Requested new capacity
  _CCCL_TEMPLATE(::cuda::std::size_t _C = _Capacity)
  _CCCL_REQUIRES((_C == _Capacity) _CCCL_AND(_C == ::cuda::std::dynamic_extent))
  _CCCL_HOST_API void rehash_async(::cuda::stream_ref __stream, size_type __capacity)
  {
    __impl->rehash_async(__stream, __capacity, *this);
  }

  // ===== Accessors =====

  //! @brief Gets the number of elements in the map.
  //!
  //! @note This function synchronizes the given stream.
  //!
  //! @param __stream CUDA stream used to get the number of elements
  //!
  //! @return The number of elements in the map
  [[nodiscard]] _CCCL_HOST_API size_type size(::cuda::stream_ref __stream) const
  {
    return __impl->size(__stream);
  }

  //! @brief Returns the total number of slots the map can hold (the prime/stride-adjusted capacity).
  //!
  //! @return Total slot count
  [[nodiscard]] constexpr size_type capacity() const noexcept
  {
    return __impl->capacity();
  }

  //! @brief Gets a device pointer to the underlying slot storage.
  //!
  //! @return Pointer to the underlying slot storage
  [[nodiscard]] _CCCL_HOST_API value_type* data() const
  {
    return __impl->data();
  }

  //! @brief Gets the sentinel value used to represent an empty key slot.
  //!
  //! @return The sentinel value used to represent an empty key slot
  [[nodiscard]] constexpr key_type empty_key_sentinel() const noexcept
  {
    return __impl->empty_key_sentinel();
  }

  //! @brief Gets the sentinel value used to represent an empty payload slot.
  //!
  //! @return The sentinel value used to represent an empty payload slot
  [[nodiscard]] constexpr mapped_type empty_value_sentinel() const noexcept
  {
    return __empty_value_sentinel;
  }

  //! @brief Gets the sentinel value used to represent an erased key slot.
  //!
  //! @return The sentinel value used to represent an erased key slot
  [[nodiscard]] constexpr key_type erased_key_sentinel() const noexcept
  {
    return __impl->erased_key_sentinel();
  }

  //! @brief Gets the function used to compare keys for equality.
  //!
  //! @return The function used to compare keys for equality
  [[nodiscard]] constexpr key_equal key_eq() const
  {
    return __impl->key_eq();
  }

  //! @brief Gets the function(s) used to hash keys.
  //!
  //! @return The function(s) used to hash keys
  [[nodiscard]] constexpr hasher hash_function() const
  {
    return __impl->hash_function();
  }

  //! @brief Gets a device-usable non-owning reference to this map.
  //!
  //! The returned ref borrows the map's slot storage and sentinel values and is trivially copyable
  //! — safe to pass by value to kernels. The ref's lifetime must not exceed the map's lifetime.
  //!
  //! @return A `ref_type` referring to this map
  [[nodiscard]] auto ref() const -> ref_type
  {
    auto __slots = typename ref_type::storage_span_type{__impl->storage_ref().data(), __impl->capacity()};
    return detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel())
           ? ref_type{empty_key{empty_key_sentinel()},
                      empty_value{empty_value_sentinel()},
                      __impl->key_eq(),
                      __impl->probing_scheme(),
                      __slots}
           : ref_type{empty_key{empty_key_sentinel()},
                      empty_value{empty_value_sentinel()},
                      erased_key{erased_key_sentinel()},
                      __impl->key_eq(),
                      __impl->probing_scheme(),
                      __slots};
  }
};
} // namespace cuda::experimental::cuco

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)
#endif // _CUDAX___CUCO_FIXED_CAPACITY_MAP_CUH
