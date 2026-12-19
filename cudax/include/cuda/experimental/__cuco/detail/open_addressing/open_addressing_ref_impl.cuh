//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_OPEN_ADDRESSING_REF_IMPL_CUH
#define _CUDAX___CUCO_DETAIL_OPEN_ADDRESSING_REF_IMPL_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/detail/raw_reference_cast.h>

#include <cuda/__barrier/barrier.h>
#include <cuda/__barrier/barrier_block_scope.h>
#include <cuda/__bit/bit_ffs.h>
#include <cuda/__cmath/pow2.h>
#include <cuda/__memcpy_async/memcpy_async.h>
#include <cuda/__type_traits/is_bitwise_comparable.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/__utility/static_for.h>
#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__bit/bit_cast.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__numeric/reduce.h>
#include <cuda/std/__type_traits/aligned_storage.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/is_base_of.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__type_traits/make_nbit_int.h>
#include <cuda/std/__utility/pair.h>
#include <cuda/std/cstdint>

#include <cuda/experimental/__cuco/detail/bitwise_compare.cuh>
#include <cuda/experimental/__cuco/detail/equal_wrapper.cuh>
#include <cuda/experimental/__cuco/detail/probing_scheme_base.cuh>
#include <cuda/experimental/__cuco/detail/utility/atomic.cuh>
#include <cuda/experimental/__cuco/detail/utility/traits.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>

#include <cooperative_groups.h>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco::__open_addressing
{
//! @brief Three-way insert result enum.
enum class __insert_result : ::cuda::std::int8_t
{
  __continue  = 0,
  __success   = 1,
  __duplicate = 2
};

//!
//! @brief Helper struct to store intermediate bucket probing results.
struct __bucket_probing_results
{
  detail::__equal_result __state; ///< Equal result
  ::cuda::std::int32_t __intra_bucket_index; ///< Intra-bucket index

#if _CCCL_CUDA_COMPILATION()
  //!
  //! @brief Constructs __bucket_probing_results.
  //!
  //! @param __state The three way equality __result
  //! @param __index Intra-bucket index
  _CCCL_DEVICE_API explicit constexpr __bucket_probing_results(
    detail::__equal_result __state, ::cuda::std::int32_t __index) noexcept
      : __state{__state}
      , __intra_bucket_index{__index}
  {}
#endif // _CCCL_CUDA_COMPILATION()
};

//!
//! @brief Common device non-owning "ref" implementation class.
//!
//! @note This class should NOT be used directly.
//!
//! @throw If the size of the given __key type is larger than 8 bytes
//! @throw If the given __key type doesn't have unique object representations, i.e.,
//! `bitwise_comparable_v<Key> == false`
//! @throw If the probing scheme type is not inherited from
//! `detail::__probing_scheme_base`
//!
//! @tparam Key Type used for keys. Requires `::cuda::is_bitwise_comparable_v<Key>` returning true
//! @tparam Scope The scope in which operations will be performed by individual threads.
//! @tparam KeyEqual Binary callable type used to compare two keys for equality
//! @tparam ProbingScheme Probing scheme (see `cuda/experimental/__cuco/probing_scheme.cuh` for options)
//! @tparam StorageRef Storage ref type
//! @tparam AllowsDuplicates Flag indicating whether duplicate keys are allowed or not
template <class _Key,
          ::cuda::thread_scope _Scope,
          class _KeyEqual,
          class _ProbingScheme,
          class _StorageRef,
          bool _AllowsDuplicates>
class __open_addressing_ref_impl
{
  static_assert(sizeof(_Key) <= 8, "Container does not support __key types larger than 8 bytes.");

  static_assert(::cuda::is_bitwise_comparable_v<_Key>,
                "Key type must have unique object representations or have been explicitly declared as safe for "
                "bitwise comparison via specialization of ::cuda::is_bitwise_comparable_v<_Key>.");

  static_assert(::cuda::std::is_base_of_v<detail::__probing_scheme_base<_ProbingScheme::cg_size>, _ProbingScheme>,
                "ProbingScheme must inherit from ::cuda::experimental::cuco::detail::__probing_scheme_base");

public:
  using __key_type _CCCL_NODEBUG            = _Key; ///< Key type
  using __probing_scheme_type _CCCL_NODEBUG = _ProbingScheme; ///< Type of probing scheme
  using __hasher _CCCL_NODEBUG              = typename __probing_scheme_type::hasher; ///< Hash function type
  using __storage_ref_type _CCCL_NODEBUG    = _StorageRef; ///< Type of storage ref
  using __bucket_type _CCCL_NODEBUG         = typename __storage_ref_type::__bucket_type; ///< Bucket type
  using __value_type _CCCL_NODEBUG          = typename __storage_ref_type::__value_type; ///< Storage element type
  using __size_type _CCCL_NODEBUG           = typename __storage_ref_type::__size_type; ///< Probing scheme size type
  using __key_equal _CCCL_NODEBUG           = _KeyEqual; ///< Type of key equality binary callable
  using __iterator _CCCL_NODEBUG            = typename __storage_ref_type::__iterator; ///< Slot iterator type
  using __const_iterator _CCCL_NODEBUG = typename __storage_ref_type::__const_iterator; ///< Const slot iterator type

  static constexpr auto __cg_size      = __probing_scheme_type::cg_size; ///< Cooperative group size
  static constexpr auto __bucket_size  = __storage_ref_type::__bucket_size; ///< Bucket size
  static constexpr auto __thread_scope = _Scope; ///< CUDA thread scope

private:
  /// Determines if the container is a key/value or key-only store
  static constexpr auto __has_payload = !::cuda::std::is_same_v<_Key, typename _StorageRef::__value_type>;

  static constexpr auto __has_packable_representation =
    sizeof(__value_type) <= 8 && ::cuda::is_power_of_two(sizeof(__value_type))
    && ::cuda::std::is_trivially_copyable_v<__value_type>;

  /// Flag indicating whether duplicate keys are allowed or not
  static constexpr auto __allows_duplicates = _AllowsDuplicates;

  __value_type __empty_slot_sentinel; ///< Sentinel value indicating an empty slot
  detail::__equal_wrapper<__key_type, __key_equal, __allows_duplicates> __predicate; ///< Key equality
  __probing_scheme_type __probing_scheme; ///< Probing scheme
  __storage_ref_type __storage_ref; ///< Slot storage ref

public:
  //! @brief Constructs `__open_addressing_ref_impl`.
  //!
  //! @param __empty_slot_sentinel Sentinel indicating an empty slot
  //! @param __predicate Key equality binary callable
  //! @param __probing_scheme Probing scheme
  //! @param __storage_ref Non-owning ref of slot storage
  _CCCL_HOST_DEVICE_API explicit constexpr __open_addressing_ref_impl(
    __value_type __empty_slot_sentinel,
    const __key_equal& __predicate,
    const __probing_scheme_type& __probing_scheme,
    __storage_ref_type __storage_ref)
      : __empty_slot_sentinel{__empty_slot_sentinel}
      , __predicate{__extract_key(__empty_slot_sentinel), __extract_key(__empty_slot_sentinel), __predicate}
      , __probing_scheme{__probing_scheme}
      , __storage_ref{__storage_ref}
  {}

  //! @brief Constructs `__open_addressing_ref_impl`.
  //!
  //! @param __empty_slot_sentinel Sentinel indicating an empty slot
  //! @param __erased_key_sentinel Sentinel indicating an erased __key
  //! @param __predicate Key equality binary callable
  //! @param __probing_scheme Probing scheme
  //! @param __storage_ref Non-owning ref of slot storage
  _CCCL_HOST_DEVICE_API explicit constexpr __open_addressing_ref_impl(
    __value_type __empty_slot_sentinel,
    __key_type __erased_key_sentinel,
    const __key_equal& __predicate,
    const __probing_scheme_type& __probing_scheme,
    __storage_ref_type __storage_ref)
      : __empty_slot_sentinel{__empty_slot_sentinel}
      , __predicate{__extract_key(__empty_slot_sentinel), __erased_key_sentinel, __predicate}
      , __probing_scheme{__probing_scheme}
      , __storage_ref{__storage_ref}
  {}

  //! @brief Gets the sentinel value used to represent an empty __key slot.
  //!
  //! @return The sentinel value used to represent an empty __key slot
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __key_type empty_key_sentinel() const noexcept
  {
    return __predicate.__empty_sentinel;
  }

  //! @brief Gets the sentinel value used to represent an empty payload slot.
  //!
  //! @return The sentinel value used to represent an empty payload slot
  _CCCL_TEMPLATE(bool _Dummy = true)
  _CCCL_REQUIRES(__has_payload _CCCL_AND _Dummy)
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto empty_value_sentinel() const noexcept
  {
    return __extract_payload(empty_slot_sentinel());
  }

  //! @brief Gets the sentinel value used to represent an erased __key slot.
  //!
  //! @return The sentinel value used to represent an erased __key slot
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __key_type erased_key_sentinel() const noexcept
  {
    return __predicate.__erased_sentinel;
  }

  //! @brief Gets the sentinel used to represent an empty slot.
  //!
  //! @return The sentinel value used to represent an empty slot
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __value_type empty_slot_sentinel() const noexcept
  {
    return __empty_slot_sentinel;
  }

  //! @brief Returns the function that compares keys for equality.
  //!
  //! @return The key equality predicate
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr detail::__equal_wrapper<__key_type, __key_equal, __allows_duplicates>
  predicate() const
  {
    return __predicate;
  }

  //! @brief Gets the key comparator.
  //!
  //! @return The comparator used to compare keys
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __key_equal key_eq() const
  {
    return predicate().__equal;
  }

  //! @brief Gets the probing scheme.
  //!
  //! @return The probing scheme used for the container
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __probing_scheme_type probing_scheme() const
  {
    return __probing_scheme;
  }

  //! @brief Gets the function(s) used to hash keys
  //!
  //! @return The function(s) used to hash keys
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __hasher hash_function() const
  {
    return probing_scheme().hash_function();
  }

  //! @brief Gets the non-owning storage ref.
  //!
  //! @return The non-owning storage ref of the container
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __storage_ref_type storage_ref() const noexcept
  {
    return __storage_ref;
  }

  //!
  //! @brief Gets the maximum number of elements the container can hold.
  //!
  //! @return The maximum number of elements the container can hold
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto capacity() const noexcept
  {
    return __storage_ref.capacity();
  }

  //!
  //! @brief Returns an iterator to one past the last slot.
  //!
  //! @return An iterator to one past the last slot
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __iterator end() const noexcept
  {
    return __storage_ref.end();
  }

  //!
  //! @brief Returns an iterator to one past the last slot.
  //!
  //! @return An iterator to one past the last slot
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __iterator end() noexcept
  {
    return __storage_ref.end();
  }

#if _CCCL_CUDA_COMPILATION()
  //!
  //! @brief Cooperatively initializes the slot storage with the empty slot sentinel.
  //!
  //! @note This function synchronizes the group `__group`.
  //!
  //! @tparam _Group Cooperative group type
  //!
  //! @param[in] __group The cooperative group used to initialize the storage
  template <class _Group>
  _CCCL_DEVICE_API constexpr void initialize(_Group __group) noexcept
  {
    auto* const __slots    = __storage_ref.data();
    const auto __num_slots = capacity();
    for (auto __idx = static_cast<__size_type>(__group.thread_rank()); __idx < __num_slots;
         __idx += static_cast<__size_type>(__group.size()))
    {
      __slots[__idx] = __empty_slot_sentinel;
    }
    __group.sync();
  }

  //!
  //! @brief Cooperatively copies the slot storage to the given memory region.
  //!
  //! @note This function synchronizes the group `__group`.
  //!
  //! @tparam _Group Cooperative group type
  //!
  //! @param[in] __group The cooperative group used to perform the copy
  //! @param[out] __dst Pointer to the target memory region; must hold at least `capacity()` slots
  template <class _Group>
  _CCCL_DEVICE_API void make_copy(_Group __group, __value_type* __dst) const noexcept
  {
    static_assert(::cuda::is_trivially_copyable_v<__value_type>, "slot type must be trivially copyable");
    const auto __num_slots = capacity();

    // Use raw aligned storage because Clang rejects a directly declared __shared__ barrier
    using __barrier_type _CCCL_NODEBUG = ::cuda::barrier<::cuda::thread_scope_block>;
    __shared__ ::cuda::std::aligned_storage_t<sizeof(__barrier_type), alignof(__barrier_type)> __barrier_storage;
    auto* const __barrier = reinterpret_cast<__barrier_type*>(&__barrier_storage);

    if (__group.thread_rank() == 0)
    {
      init(__barrier, __group.size());
    }
    __group.sync();

    ::cuda::memcpy_async(__group, __dst, __storage_ref.data(), sizeof(__value_type) * __num_slots, *__barrier);

    __barrier->arrive_and_wait();
    __group.sync();
    if (__group.thread_rank() == 0)
    {
      __barrier->~__barrier_type();
    }
  }

  //!
  //! @brief Inserts an element.
  //!
  //! @tparam _SupportsErase Whether insertion must recognize a distinct erased sentinel
  //! @tparam Value Input type which is convertible to '__value_type'
  //!
  //! @param __value The element to insert
  //!
  //! @return True if the given element is successfully inserted
  template <bool _SupportsErase, class _Value>
  _CCCL_DEVICE_API bool insert(_Value __value) noexcept
  {
    static_assert(__cg_size == 1, "Non-CG operation is incompatible with the current probing scheme");

    const auto __val = __heterogeneous_value(__value);
    const auto __key = __extract_key(__val);

    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    [[maybe_unused]] bool __searched = false;
    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      for (::cuda::std::int32_t __i = 0; __i < __bucket_size; ++__i)
      {
        // The claim expects the slot content the comparison read, not a later read of the slot.
        const auto __slot = __bucket_slots[__i];
        const auto __eq_res =
          __predicate.template operator()<detail::__is_insert::__yes, _SupportsErase>(__key, __extract_key(__slot));

        if constexpr (!__allows_duplicates)
        {
          // If the __key is already in the container, return false
          if (__eq_res == detail::__equal_result::__equal)
          {
            return false;
          }
        }
        if (__eq_res == detail::__equal_result::__available)
        {
          if constexpr (_SupportsErase && !__allows_duplicates)
          {
            // An erased slot can precede an existing key in the probe sequence, an empty slot cannot.
            // Find that key before reusing the erased slot, otherwise insertion could create a
            // duplicate. One search is enough: concurrent insertions do not move existing keys.
            if (!__searched && detail::__bitwise_compare(__extract_key(__slot), erased_key_sentinel()))
            {
              if (contains(__key))
              {
                return false;
              }
              __searched = true;
            }
          }
          switch (__attempt_insert(__get_slot_ptr(*__probing_iter, __i), __slot, __val))
          {
            case __insert_result::__duplicate: {
              if constexpr (!__allows_duplicates)
              {
                return false;
              }
              [[fallthrough]];
            }
            case __insert_result::__continue:
              continue;
            case __insert_result::__success:
              return true;
          }
        }
      }
      ++__probing_iter;
      if (*__probing_iter == __init_idx)
      {
        return false;
      }
    }
  }

  //!
  //! @brief Inserts an element.
  //!
  //! @tparam _SupportsErase Whether insertion must recognize a distinct erased sentinel
  //! @tparam Value Input type which is convertible to '__value_type'
  //! @tparam ParentCG Type of parent Cooperative Group
  //!
  //! @param __group The Cooperative Group used to perform group insert
  //! @param __value The element to insert
  //!
  //! @return True if the given element is successfully inserted
  template <bool _SupportsErase, class _Value, class _ParentCG>
  _CCCL_DEVICE_API bool
  insert(::cooperative_groups::thread_block_tile<__cg_size, _ParentCG> __group, _Value __value) noexcept
  {
    const auto __val = __heterogeneous_value(__value);
    const auto __key = __extract_key(__val);
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__group, __key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    [[maybe_unused]] bool __searched = false;
    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      const auto [__state, __intra_bucket_index] = __find_insert_slot<_SupportsErase>(__key, __bucket_slots);

      if constexpr (!__allows_duplicates)
      {
        // If the __key is already in the container, return false
        if (__group.any(__state == detail::__equal_result::__equal))
        {
          return false;
        }
      }

      const auto __group_contains_available = __group.ballot(__state == detail::__equal_result::__available);
      if (__group_contains_available)
      {
        const auto __src_lane = __ffs(__group_contains_available) - 1;
        auto __status         = __insert_result::__continue;
        auto __expected_slot  = empty_slot_sentinel();
        if constexpr (_SupportsErase)
        {
          // The available slot may hold the erased sentinel instead of the empty one.
          const auto __is_erased =
            __state == detail::__equal_result::__available
            && detail::__bitwise_compare(__extract_key(__bucket_slots[__intra_bucket_index]), erased_key_sentinel());
          if (__group.shfl(__is_erased, __src_lane))
          {
            if constexpr (!__allows_duplicates)
            {
              // Search past the erased slot before reusing it, as in the scalar overload.
              if (!__searched)
              {
                if (contains(__group, __key))
                {
                  return false;
                }
                __searched = true;
              }
            }
            __expected_slot = __erased_slot_sentinel();
          }
        }
        if (__group.thread_rank() == __src_lane)
        {
          __status = __attempt_insert(__get_slot_ptr(*__probing_iter, __intra_bucket_index), __expected_slot, __val);
        }

        switch (__group.shfl(__status, __src_lane))
        {
          case __insert_result::__success:
            return true;
          case __insert_result::__duplicate: {
            if constexpr (__allows_duplicates)
            {
              [[fallthrough]];
            }
            else
            {
              return false;
            }
          }
          default:
            continue;
        }
      }
      else
      {
        ++__probing_iter;
        if (*__probing_iter == __init_idx)
        {
          return false;
        }
      }
    }
  }

  //! @brief Inserts an element and returns its slot.
  //!
  //! If an equivalent key is already present, returns an iterator to the existing element and
  //! `false`. Otherwise, returns an iterator to the inserted element and `true`.
  //!
  //! @tparam _SupportsErase Whether insertion must recognize a distinct erased sentinel
  //! @tparam _Value Input type convertible to `__value_type`
  //!
  //! @param[in] __value The element to insert
  //!
  //! @return The element's iterator and whether insertion succeeded
  template <bool _SupportsErase, class _Value>
  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::pair<__iterator, bool> insert_and_find(_Value __value) noexcept
  {
    static_assert(__cg_size == 1, "Non-CG operation is incompatible with the current probing scheme");

    const auto __val = __heterogeneous_value(__value);
    const auto __key = __extract_key(__val);
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    [[maybe_unused]] bool __searched = false;
    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      for (::cuda::std::int32_t __i = 0; __i < __bucket_size; ++__i)
      {
        const auto __slot = __bucket_slots[__i];
        const auto __state =
          __predicate.template operator()<detail::__is_insert::__yes, _SupportsErase>(__key, __extract_key(__slot));
        auto* const __slot_ptr = __get_slot_ptr(*__probing_iter, __i);

        if (__state == detail::__equal_result::__equal)
        {
          __maybe_wait_for_payload(__slot_ptr);
          return {__iterator{__slot_ptr}, false};
        }
        if (__state == detail::__equal_result::__available)
        {
          if constexpr (_SupportsErase && !__allows_duplicates)
          {
            // Search past the erased slot before reusing it, as in `insert`.
            if (!__searched && detail::__bitwise_compare(__extract_key(__slot), erased_key_sentinel()))
            {
              if (const auto __found = find(__key); __found != end())
              {
                __maybe_wait_for_payload(__found);
                return {__found, false};
              }
              __searched = true;
            }
          }
          switch (__attempt_insert_stable(__slot_ptr, __slot, __val))
          {
            case __insert_result::__success:
              __maybe_wait_for_payload(__slot_ptr);
              return {__iterator{__slot_ptr}, true};
            case __insert_result::__duplicate:
              __maybe_wait_for_payload(__slot_ptr);
              return {__iterator{__slot_ptr}, false};
            case __insert_result::__continue:
              continue;
          }
        }
      }

      ++__probing_iter;
      if (_CCCL_BUILTIN_EXPECT(*__probing_iter == __init_idx, 0))
      {
        return {end(), false};
      }
    }
  }

  //! @brief Cooperative-group variant of `insert_and_find`.
  //!
  //! @tparam _SupportsErase Whether insertion must recognize a distinct erased sentinel
  //! @tparam _Value Input type convertible to `__value_type`
  //! @tparam _ParentCG Parent cooperative group type
  //!
  //! @param[in] __group The cooperative group used for this operation
  //! @param[in] __value The element to insert
  //!
  //! @return The element's iterator and whether insertion succeeded
  template <bool _SupportsErase, class _Value, class _ParentCG>
  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::pair<__iterator, bool>
  insert_and_find(::cooperative_groups::thread_block_tile<__cg_size, _ParentCG> __group, _Value __value) noexcept
  {
    const auto __val = __heterogeneous_value(__value);
    const auto __key = __extract_key(__val);
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__group, __key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    [[maybe_unused]] bool __searched = false;
    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];
      // Only read when a slot is available, which overwrites it; starting from the first slot lets
      // single-slot buckets use the loaded value directly.
      auto __expected_slot = __bucket_slots[0];
      // Zero, not -1, so every lane forms an in-bounds slot index below.
      auto __probing_result = __bucket_probing_results{detail::__equal_result::__unequal, 0};

      // Scan without `break` so the bucket loop compiles to straight-line code.
      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::int32_t __i = 0; __i < __bucket_size; ++__i)
      {
        if (__probing_result.__state == detail::__equal_result::__unequal)
        {
          const auto __slot = __bucket_slots[__i];
          const auto __state =
            __predicate.template operator()<detail::__is_insert::__yes, _SupportsErase>(__key, __extract_key(__slot));
          if (__state == detail::__equal_result::__available
              || (!__allows_duplicates && __state == detail::__equal_result::__equal))
          {
            __expected_slot  = __slot;
            __probing_result = __bucket_probing_results{__state, __i};
          }
        }
      }

      const auto [__state, __intra_bucket_index] = __probing_result;
      // Broadcasting one slot index takes one shuffle instead of two, and forming the pointer from
      // the storage base after the shuffle keeps it known to address global memory.
      const auto __slot_index = *__probing_iter + __intra_bucket_index;

      const auto __group_finds_equal = __group.ballot(__state == detail::__equal_result::__equal);
      if (__group_finds_equal != 0)
      {
        const auto __src_lane  = __ffs(__group_finds_equal) - 1;
        auto* const __slot_ptr = __storage_ref.data() + __group.shfl(__slot_index, __src_lane);

        if (__group.thread_rank() == __src_lane)
        {
          __maybe_wait_for_payload(__slot_ptr);
        }
        __group.sync();
        return {__iterator{__slot_ptr}, false};
      }

      const auto __group_contains_available = __group.ballot(__state == detail::__equal_result::__available);
      if (__group_contains_available != 0)
      {
        const auto __src_lane  = __ffs(__group_contains_available) - 1;
        auto* const __slot_ptr = __storage_ref.data() + __group.shfl(__slot_index, __src_lane);
        auto __status          = __insert_result::__continue;

        if constexpr (_SupportsErase && !__allows_duplicates)
        {
          // Search past the erased slot before reusing it, as in `insert`.
          const auto __is_erased = detail::__bitwise_compare(__extract_key(__expected_slot), erased_key_sentinel());
          if (!__searched && __group.shfl(__is_erased, __src_lane))
          {
            if (const auto __found = find(__group, __key); __found != end())
            {
              if (__group.thread_rank() == 0)
              {
                __maybe_wait_for_payload(__found);
              }
              __group.sync();
              return {__found, false};
            }
            __searched = true;
          }
        }

        if (__group.thread_rank() == __src_lane)
        {
          __status = __attempt_insert_stable(__slot_ptr, __expected_slot, __val);
        }

        switch (__group.shfl(__status, __src_lane))
        {
          case __insert_result::__success:
            if (__group.thread_rank() == __src_lane)
            {
              __maybe_wait_for_payload(__slot_ptr);
            }
            __group.sync();
            return {__iterator{__slot_ptr}, true};
          case __insert_result::__duplicate:
            if (__group.thread_rank() == __src_lane)
            {
              __maybe_wait_for_payload(__slot_ptr);
            }
            __group.sync();
            return {__iterator{__slot_ptr}, false};
          case __insert_result::__continue:
            continue;
        }
      }

      ++__probing_iter;
      if (_CCCL_BUILTIN_EXPECT(*__probing_iter == __init_idx, 0))
      {
        return {end(), false};
      }
    }
  }

  //!
  //! @brief Erases the element whose key is equivalent to `__key`.
  //!
  //! @tparam _ProbeKey Probe key type
  //!
  //! @param __key The key to erase
  //!
  //! @return True if the element is successfully erased
  template <class _ProbeKey>
  _CCCL_DEVICE_API bool erase(_ProbeKey __key) noexcept
  {
    static_assert(__cg_size == 1, "Non-CG operation is incompatible with the current probing scheme");
    _CCCL_ASSERT(!detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel()),
                 "erase requires a distinct erased key sentinel");
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      for (::cuda::std::int32_t __i = 0; __i < __bucket_size; ++__i)
      {
        const auto __slot  = __bucket_slots[__i];
        const auto __state = __predicate.template operator()<detail::__is_insert::__no>(__key, __extract_key(__slot));

        if (__state == detail::__equal_result::__empty)
        {
          return false;
        }
        if (__state == detail::__equal_result::__equal)
        {
          switch (__attempt_insert_stable(__get_slot_ptr(*__probing_iter, __i), __slot, __erased_slot_sentinel()))
          {
            case __insert_result::__success:
              return true;
            // Another thread erased the element first.
            case __insert_result::__duplicate:
              return false;
            case __insert_result::__continue:
              continue;
          }
        }
      }
      ++__probing_iter;
      if (_CCCL_BUILTIN_EXPECT(*__probing_iter == __init_idx, 0))
      {
        return false;
      }
    }
  }

  //!
  //! @brief Cooperative-group variant of `erase`.
  //!
  //! @tparam _ProbeKey Probe key type
  //! @tparam _ParentCG Type of parent Cooperative Group
  //!
  //! @param __group The Cooperative Group used to perform the group erase
  //! @param __key The key to erase
  //!
  //! @return True if the element is successfully erased
  template <class _ProbeKey, class _ParentCG>
  _CCCL_DEVICE_API bool
  erase(::cooperative_groups::thread_block_tile<__cg_size, _ParentCG> __group, _ProbeKey __key) noexcept
  {
    _CCCL_ASSERT(!detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel()),
                 "erase requires a distinct erased key sentinel");
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__group, __key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      // The erasure expects the slot content the scan compared, not a later read of the slot.
      auto __expected_slot  = __bucket_slots[0];
      auto __probing_result = __bucket_probing_results{detail::__equal_result::__unequal, 0};

      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::int32_t __i = 0; __i < __bucket_size; ++__i)
      {
        if (__probing_result.__state == detail::__equal_result::__unequal)
        {
          const auto __slot = __bucket_slots[__i];
          const auto __res  = __predicate.template operator()<detail::__is_insert::__no>(__key, __extract_key(__slot));
          if (__res != detail::__equal_result::__unequal)
          {
            __expected_slot  = __slot;
            __probing_result = __bucket_probing_results{__res, __i};
          }
        }
      }

      const auto [__state, __intra_bucket_index] = __probing_result;

      const auto __group_finds_equal = __group.ballot(__state == detail::__equal_result::__equal);
      if (__group_finds_equal != 0)
      {
        const auto __src_lane = ::cuda::bit_ffs(__group_finds_equal) - 1;
        auto __status         = __insert_result::__continue;
        if (__group.thread_rank() == __src_lane)
        {
          __status = __attempt_insert_stable(
            __get_slot_ptr(*__probing_iter, __intra_bucket_index), __expected_slot, __erased_slot_sentinel());
        }

        switch (__group.shfl(__status, __src_lane))
        {
          case __insert_result::__success:
            return true;
          // Another thread erased the element first.
          case __insert_result::__duplicate:
            return false;
          case __insert_result::__continue:
            continue;
        }
      }

      if (__group.any(__state == detail::__equal_result::__empty))
      {
        return false;
      }

      ++__probing_iter;
      if (_CCCL_BUILTIN_EXPECT(*__probing_iter == __init_idx, 0))
      {
        return false;
      }
    }
  }

  //!
  //! @brief Indicates whether the probe __key `__key` was inserted into the container.
  //!
  //! @note If the probe __key `__key` was inserted into the container, returns true. Otherwise, returns
  //! false.
  //!
  //! @tparam ProbeKey Probe __key type
  //!
  //! @param __key The __key to search for
  //!
  //! @return A boolean indicating whether the probe __key is present
  template <class _ProbeKey>
  [[nodiscard]] _CCCL_DEVICE_API bool contains(_ProbeKey __key) const noexcept
  {
    static_assert(__cg_size == 1, "Non-CG operation is incompatible with the current probing scheme");
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    while (true)
    {
      // TODO atomic_ref::load if insert operator is present
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      for (auto i = 0; i < __bucket_size; ++i)
      {
        switch (__predicate.template operator()<detail::__is_insert::__no>(__key, __extract_key(__bucket_slots[i])))
        {
          case detail::__equal_result::__unequal:
            continue;
          case detail::__equal_result::__empty:
            return false;
          case detail::__equal_result::__equal:
            return true;
        }
      }
      ++__probing_iter;
      if (*__probing_iter == __init_idx)
      {
        return false;
      }
    }
  }

  //!
  //! @brief Indicates whether the probe __key `__key` was inserted into the container.
  //!
  //! @note If the probe __key `__key` was inserted into the container, returns true. Otherwise, returns
  //! false.
  //!
  //! @tparam ProbeKey Probe __key type
  //! @tparam ParentCG Type of parent Cooperative Group
  //!
  //! @param __group The Cooperative Group used to perform group contains
  //! @param __key The __key to search for
  //!
  //! @return A boolean indicating whether the probe __key is present
  template <class _ProbeKey, class _ParentCG>
  [[nodiscard]] _CCCL_DEVICE_API bool
  contains(::cooperative_groups::thread_block_tile<__cg_size, _ParentCG> __group, _ProbeKey __key) const noexcept
  {
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__group, __key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      const auto __state = __probe_bucket(__key, __bucket_slots);

      if (__group.any(__state == detail::__equal_result::__equal))
      {
        return true;
      }
      if (__group.any(__state == detail::__equal_result::__empty))
      {
        return false;
      }

      ++__probing_iter;
      if (*__probing_iter == __init_idx)
      {
        return false;
      }
    }
  }

  //!
  //! @brief Finds the slot holding the probe key `__key`.
  //!
  //! @tparam _ProbeKey Probe key type
  //!
  //! @param __key The key to search for
  //!
  //! @return An iterator to the slot holding `__key`, or `end()` if `__key` is not present
  template <class _ProbeKey>
  [[nodiscard]] _CCCL_DEVICE_API __iterator find(_ProbeKey __key) const noexcept
  {
    static_assert(__cg_size == 1, "Non-CG operation is incompatible with the current probing scheme");
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      for (::cuda::std::int32_t __i = 0; __i < __bucket_size; ++__i)
      {
        switch (__predicate.template operator()<detail::__is_insert::__no>(__key, __extract_key(__bucket_slots[__i])))
        {
          case detail::__equal_result::__empty:
            return end();
          case detail::__equal_result::__equal:
            return __iterator{__get_slot_ptr(*__probing_iter, __i)};
          default:
            continue;
        }
      }
      ++__probing_iter;
      if (_CCCL_BUILTIN_EXPECT(*__probing_iter == __init_idx, 0))
      {
        return end();
      }
    }
  }

  //!
  //! @brief Cooperative-group variant of `find`.
  //!
  //! @tparam _ProbeKey Probe key type
  //! @tparam _ParentCG Type of parent Cooperative Group
  //!
  //! @param __group The Cooperative Group used to perform the group find
  //! @param __key The key to search for
  //!
  //! @return An iterator to the slot holding `__key`, or `end()` if `__key` is not present
  template <class _ProbeKey, class _ParentCG>
  [[nodiscard]] _CCCL_DEVICE_API __iterator
  find(::cooperative_groups::thread_block_tile<__cg_size, _ParentCG> __group, _ProbeKey __key) const noexcept
  {
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__group, __key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      auto __state              = detail::__equal_result::__unequal;
      auto __intra_bucket_index = ::cuda::std::int32_t{-1};
      for (::cuda::std::int32_t __i = 0; __i < __bucket_size; ++__i)
      {
        const auto __res =
          __predicate.template operator()<detail::__is_insert::__no>(__key, __extract_key(__bucket_slots[__i]));
        if (__res != detail::__equal_result::__unequal)
        {
          __state              = __res;
          __intra_bucket_index = __i;
          break;
        }
      }

      const auto __group_finds_match = __group.ballot(__state == detail::__equal_result::__equal);
      if (__group_finds_match != 0)
      {
        const auto __src_lane      = __ffs(__group_finds_match) - 1;
        const auto __probing_index = __group.shfl(*__probing_iter, __src_lane);
        const auto __slot_index    = __group.shfl(__intra_bucket_index, __src_lane);
        return __iterator{__get_slot_ptr(__probing_index, __slot_index)};
      }
      if (__group.any(__state == detail::__equal_result::__empty))
      {
        return end();
      }
      ++__probing_iter;
      if (_CCCL_BUILTIN_EXPECT(*__probing_iter == __init_idx, 0))
      {
        return end();
      }
    }
  }

  //!
  //! @brief Counts the occurrence of a given key contained in the container
  //!
  //! @tparam _ProbeKey Probe key type
  //!
  //! @param __key The key to count for
  //!
  //! @return Number of occurrences found by the current thread
  template <class _ProbeKey>
  [[nodiscard]] _CCCL_DEVICE_API __size_type count(_ProbeKey __key) const noexcept
  {
    if constexpr (!__allows_duplicates)
    {
      return static_cast<__size_type>(contains(__key));
    }
    else
    {
      auto __probing_iter =
        __probing_scheme.template make_iterator<__bucket_size>(__key, __storage_ref.capacity_extent());
      const auto __init_idx = *__probing_iter;
      __size_type __count   = 0;

      while (true)
      {
        const auto __bucket_slots                    = __storage_ref[*__probing_iter];
        ::cuda::std::int32_t __equals[__bucket_size] = {0};
        bool __empty_found                           = false;

        ::cuda::static_for<__bucket_size>(__check_bucket_fn{}, *this, __key, __bucket_slots, __equals, __empty_found);

        __count += ::cuda::std::reduce(__equals, __equals + __bucket_size);

        if (__empty_found)
        {
          return __count;
        }

        ++__probing_iter;
        if (*__probing_iter == __init_idx)
        {
          return __count;
        }
      }
    }
  }

  //!
  //! @brief Counts the occurrence of a given key contained in the container
  //!
  //! @tparam _ProbeKey Probe key type
  //! @tparam _ParentCG Type of parent Cooperative Group
  //!
  //! @param __group The Cooperative Group used to perform group count
  //! @param __key The key to count for
  //!
  //! @return Number of occurrences found by the current thread
  template <class _ProbeKey, class _ParentCG>
  [[nodiscard]] _CCCL_DEVICE_API __size_type
  count(::cooperative_groups::thread_block_tile<__cg_size, _ParentCG> __group, _ProbeKey __key) const noexcept
  {
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__group, __key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;
    __size_type __count   = 0;

    while (true)
    {
      const auto __bucket_slots                    = __storage_ref[*__probing_iter];
      ::cuda::std::int32_t __equals[__bucket_size] = {0};
      bool __should_return                         = false;

      ::cuda::static_for<__bucket_size>(__check_bucket_fn{}, *this, __key, __bucket_slots, __equals, __should_return);

      __count += ::cuda::std::reduce(__equals, __equals + __bucket_size);
      if constexpr (!__allows_duplicates)
      {
        __should_return |= (__count != 0);
      }

      if (__group.any(__should_return))
      {
        return __count;
      }

      ++__probing_iter;
      if (*__probing_iter == __init_idx)
      {
        return __count;
      }
    }
  }

  struct __check_bucket_fn
  {
    template <class _Index, class _ProbeKey, class _Equals>
    _CCCL_DEVICE_API void operator()(
      _Index __i,
      const __open_addressing_ref_impl& __self,
      const _ProbeKey& __key,
      const __bucket_type& __bucket_slots,
      _Equals& __equals,
      bool& __empty_found) const noexcept
    {
      const auto __result = __self.__predicate.template operator()<detail::__is_insert::__no>(
        __key, __self.__extract_key(__bucket_slots[__i()]));

      __equals[__i()] = (__result == detail::__equal_result::__equal);

      if (__result == detail::__equal_result::__empty)
      {
        __empty_found = true;
      }
    }
  };

  //!
  //! @brief Applies `__callback_op` to a copy of every slot whose key is equivalent to `__key`.
  //!
  //! @note The return value of `__callback_op`, if any, is ignored.
  //!
  //! @tparam _ProbeKey Probe key type
  //! @tparam _CallbackOp Type of unary callback function object
  //!
  //! @param __key The key to search for
  //! @param __callback_op Function to apply to every matching slot
  template <class _ProbeKey, class _CallbackOp>
  _CCCL_DEVICE_API void for_each(_ProbeKey __key, _CallbackOp&& __callback_op) const noexcept
  {
    static_assert(__cg_size == 1, "Non-CG operation is incompatible with the current probing scheme");
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      for (::cuda::std::int32_t __i = 0; __i < __bucket_size; ++__i)
      {
        switch (__predicate.template operator()<detail::__is_insert::__no>(__key, __extract_key(__bucket_slots[__i])))
        {
          case detail::__equal_result::__empty:
            return;
          case detail::__equal_result::__equal:
            __callback_op(__bucket_slots[__i]);
            if constexpr (!__allows_duplicates)
            {
              return;
            }
            break;
          default:
            break;
        }
      }
      ++__probing_iter;
      if (_CCCL_BUILTIN_EXPECT(*__probing_iter == __init_idx, 0))
      {
        return;
      }
    }
  }

  //!
  //! @brief Cooperative-group variant of `for_each`.
  //!
  //! @note Any thread in `__group` may invoke the callback. If multiple threads find a match, each
  //! of them invokes the callback with its own matching slot.
  //!
  //! @note Synchronizing `__group` inside `__callback_op` is undefined behavior.
  //!
  //! @note The return value of `__callback_op`, if any, is ignored.
  //!
  //! @tparam _ProbeKey Probe key type
  //! @tparam _CallbackOp Type of unary callback function object
  //! @tparam _ParentCG Type of parent Cooperative Group
  //!
  //! @param __group The Cooperative Group used to perform this operation
  //! @param __key The key to search for
  //! @param __callback_op Function to apply to every matching slot
  template <class _ProbeKey, class _CallbackOp, class _ParentCG>
  _CCCL_DEVICE_API void for_each(::cooperative_groups::thread_block_tile<__cg_size, _ParentCG> __group,
                                 _ProbeKey __key,
                                 _CallbackOp&& __callback_op) const noexcept
  {
    auto __probing_iter =
      __probing_scheme.template make_iterator<__bucket_size>(__group, __key, __storage_ref.capacity_extent());
    const auto __init_idx = *__probing_iter;

    while (true)
    {
      const auto __bucket_slots = __storage_ref[*__probing_iter];

      bool __should_return = false;
      for (::cuda::std::int32_t __i = 0; __i < __bucket_size && !__should_return; ++__i)
      {
        switch (__predicate.template operator()<detail::__is_insert::__no>(__key, __extract_key(__bucket_slots[__i])))
        {
          case detail::__equal_result::__empty:
            __should_return = true;
            break;
          case detail::__equal_result::__equal:
            __callback_op(__bucket_slots[__i]);
            if constexpr (!__allows_duplicates)
            {
              __should_return = true;
            }
            break;
          default:
            break;
        }
      }
      if (__group.any(__should_return))
      {
        return;
      }
      ++__probing_iter;
      if (_CCCL_BUILTIN_EXPECT(*__probing_iter == __init_idx, 0))
      {
        return;
      }
    }
  }

  template <bool _SupportsErase>
  struct __find_insert_slot_fn
  {
    template <class _Index, class _ProbeKey>
    _CCCL_DEVICE_API void operator()(
      _Index __i,
      const __open_addressing_ref_impl& __self,
      const _ProbeKey& __key,
      const __bucket_type& __bucket_slots,
      __bucket_probing_results& __result) const noexcept
    {
      if (__result.__state == detail::__equal_result::__unequal)
      {
        const auto __state = __self.__predicate.template operator()<detail::__is_insert::__yes, _SupportsErase>(
          __key, __self.__extract_key(__bucket_slots[__i()]));
        // The insertion predicate handles duplicate policy and never returns __empty.
        __result.__state = __state;
        if (__state != detail::__equal_result::__unequal)
        {
          __result.__intra_bucket_index = __i();
        }
      }
    }
  };

  //!
  //! @brief Scans a bucket for the first slot available for inserting @p __key.
  //!
  //! Returns the intra-bucket index of the first empty or supported erased slot, or of a slot
  //! already holding an equal key when duplicates are disallowed; otherwise skips the bucket.
  //!
  //! @tparam _SupportsErase Whether insertion must recognize a distinct erased sentinel
  //! @tparam _ProbeKey Type of the probe key
  //!
  //! @param __key The key being inserted
  //! @param __bucket_slots The bucket to scan
  //!
  //! @return The probing result for @p __bucket_slots
  template <bool _SupportsErase, class _ProbeKey>
  [[nodiscard]] _CCCL_DEVICE_API __bucket_probing_results
  __find_insert_slot(const _ProbeKey& __key, __bucket_type __bucket_slots) const noexcept
  {
    auto __result = __bucket_probing_results{detail::__equal_result::__unequal, -1};
    ::cuda::static_for<__bucket_size>(__find_insert_slot_fn<_SupportsErase>{}, *this, __key, __bucket_slots, __result);
    return __result;
  }

  //!
  //! @brief Scans a bucket for @p __key during a probe.
  //!
  //! @tparam _ProbeKey Type of the probe key
  //!
  //! @param __key The key being queried
  //! @param __bucket_slots The bucket to scan
  //!
  //! @return The first non-`__unequal` result in the bucket, or `__unequal` if every slot differs
  //!
  template <class _ProbeKey>
  [[nodiscard]] _CCCL_DEVICE_API detail::__equal_result
  __probe_bucket(const _ProbeKey& __key, __bucket_type __bucket_slots) const noexcept
  {
    auto __res = detail::__equal_result::__unequal;
    for (::cuda::std::int32_t __i = 0; __i < __bucket_size; ++__i)
    {
      __res = __predicate.template operator()<detail::__is_insert::__no>(__key, __extract_key(__bucket_slots[__i]));
      if (__res != detail::__equal_result::__unequal)
      {
        return __res;
      }
    }
    return __res;
  }

  //!
  //! @brief Gets a pointer to the slot at the given probing index and intra-bucket index.
  //!
  //! @param __probing_idx The current probing index
  //! @param __intra_bucket_idx The index within the bucket (0 for flat storage)
  //! @return Pointer to the slot
  [[nodiscard]] _CCCL_DEVICE_API __value_type*
  __get_slot_ptr(__size_type __probing_idx, ::cuda::std::int32_t __intra_bucket_idx) const noexcept
  {
    return __storage_ref.data() + __probing_idx + __intra_bucket_idx;
  }
#endif // _CCCL_CUDA_COMPILATION()

  //!
  //! @brief Extracts the __key from a given value type.
  //!
  //! @tparam Value Input type which is convertible to '__value_type'
  //!
  //! @param __value The input value
  //!
  //! @return The __key
  template <class _Value>
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto __extract_key(_Value __value) const noexcept
  {
    if constexpr (__has_payload)
    {
      return ::thrust::raw_reference_cast(__value).first;
    }
    else
    {
      return ::thrust::raw_reference_cast(__value);
    }
  }

  //!
  //! @brief Extracts the payload from a given value type.
  //!
  //! @note This function is only available if `__has_payload == true`
  //!
  //! @tparam Value Input type which is convertible to '__value_type'
  //!
  //! @param __value The input value
  //!
  //! @return The payload
  _CCCL_TEMPLATE(class _Value)
  _CCCL_REQUIRES(__has_payload _CCCL_AND(sizeof(_Value) > 0))
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto __extract_payload(_Value __value) const noexcept
  {
    return ::thrust::raw_reference_cast(__value).second;
  }

#if _CCCL_CUDA_COMPILATION()
  //!
  //! @brief Converts the given type to the container's native `__value_type`.
  //!
  //! @tparam T Input type which is convertible to '__value_type'
  //!
  //! @param __value The input value
  //!
  //! @return The converted object
  template <class _Value>
  [[nodiscard]] _CCCL_DEVICE_API constexpr __value_type __native_value(_Value __value) const noexcept
  {
    if constexpr (__has_payload)
    {
      return {__key_type{__extract_key(__value)}, __extract_payload(__value)};
    }
    else
    {
      return __value_type{__value};
    }
  }

  //!
  //! @brief Converts the given type to the container's native `__value_type` while maintaining the
  //! heterogeneous __key type.
  //!
  //! @tparam T Input type which is convertible to '__value_type'
  //!
  //! @param __value The input value
  //!
  //! @return The converted object
  template <class _Value>
  [[nodiscard]] _CCCL_DEVICE_API constexpr auto __heterogeneous_value(_Value __value) const noexcept
  {
    if constexpr (__has_payload && !::cuda::std::is_same_v<_Value, __value_type>)
    {
      using mapped_type = decltype(empty_value_sentinel());
      if constexpr (detail::__is_pair_like_v<_Value>)
      {
        return ::cuda::std::pair{::cuda::std::get<0>(__value), mapped_type{::cuda::std::get<1>(__value)}};
      }
      else
      {
        // hail mary (convert using .first/.second members)
        return ::cuda::std::pair{::thrust::raw_reference_cast(__value.first), mapped_type{__value.second}};
      }
    }
    else
    {
      return ::thrust::raw_reference_cast(__value);
    }
  }

  //!
  //! @brief Gets the sentinel used to represent an erased slot.
  //!
  //! @return The sentinel value used to represent an erased slot
  [[nodiscard]] _CCCL_DEVICE_API constexpr __value_type __erased_slot_sentinel() const noexcept
  {
    if constexpr (__has_payload)
    {
      return ::cuda::std::pair{erased_key_sentinel(), empty_value_sentinel()};
    }
    else
    {
      return erased_key_sentinel();
    }
  }

  //!
  //! @brief Inserts the specified element with one single CAS operation.
  //!
  //! @tparam Value Input type which is convertible to '__value_type'
  //!
  //! @param ____address Pointer to the slot in memory
  //! @param ____expected Element to compare against
  //! @param ____desired Element to insert
  //!
  //! @return Result of this operation, i.e., success/continue/duplicate
  template <class _Value>
  [[nodiscard]] _CCCL_DEVICE_API constexpr __insert_result
  packed_cas(__value_type* __address, __value_type __expected, _Value __desired) noexcept
  {
    using packed_type =
      ::cuda::std::__make_nbit_uint_t<sizeof(__value_type) * ::cuda::std::numeric_limits<unsigned char>::digits>;

    auto* const __slot_ptr      = reinterpret_cast<packed_type*>(__address);
    auto __expected_packed      = ::cuda::std::bit_cast<packed_type>(__expected);
    const auto __desired_packed = ::cuda::std::bit_cast<packed_type>(__native_value(__desired));

    const auto success = detail::__atomic_compare_exchange<_Scope>(__slot_ptr, __expected_packed, __desired_packed);

    if (success)
    {
      return __insert_result::__success;
    }
    else
    {
      return __predicate.__equal_to(__extract_key(__desired),
                                    __extract_key(::cuda::std::bit_cast<__value_type>(__expected_packed)))
              == detail::__equal_result::__equal
             ? __insert_result::__duplicate
             : __insert_result::__continue;
    }
  }

  //!
  //! @brief Inserts the specified element with two back-to-back CAS operations.
  //!
  //! @note This CAS is used exclusively to implement the insert operation.
  //!
  //! @tparam Value Input type which is convertible to '__value_type'
  //!
  //! @param ____address Pointer to the slot in memory
  //! @param ____expected Element to compare against
  //! @param ____desired Element to insert
  //!
  //! @return Result of this operation, i.e., success/continue/duplicate
  template <class _Value>
  [[nodiscard]] _CCCL_DEVICE_API constexpr __insert_result
  back_to_back_cas(__value_type* __address, __value_type __expected, _Value __desired) noexcept
  {
    using mapped_type = ::cuda::std::decay_t<decltype(empty_value_sentinel())>;

    auto __expected_key     = __expected.first;
    auto __expected_payload = empty_value_sentinel();

    const auto key_cas_success =
      detail::__atomic_compare_exchange<_Scope>(&__address->first, __expected_key, __key_type{__desired.first});
    auto payload_cas_success =
      detail::__atomic_compare_exchange<_Scope>(&__address->second, __expected_payload, mapped_type{__desired.second});

    // if __key success
    if (key_cas_success)
    {
      while (!payload_cas_success)
      {
        __expected_payload  = empty_value_sentinel();
        payload_cas_success = detail::__atomic_compare_exchange<_Scope>(
          &__address->second, __expected_payload, mapped_type{__desired.second});
      }
      return __insert_result::__success;
    }
    else if (payload_cas_success)
    {
      // This is insert-specific, cannot for `erase` operations
      detail::__atomic_store(&__address->second, empty_value_sentinel());
    }

    // Our __key was already present in the slot, so our __key is a duplicate
    // Shouldn't use `predicate` operator directly since it includes a redundant bitwise compare
    if (__predicate.__equal_to(__desired.first, __expected_key) == detail::__equal_result::__equal)
    {
      return __insert_result::__duplicate;
    }

    return __insert_result::__continue;
  }

  //!
  //! @brief Inserts the specified element with CAS-dependent write operations.
  //!
  //! @tparam Value Input type which is convertible to '__value_type'
  //!
  //! @param ____address Pointer to the slot in memory
  //! @param ____expected Element to compare against
  //! @param ____desired Element to insert
  //!
  //! @return Result of this operation, i.e., success/continue/duplicate
  template <class _Value>
  [[nodiscard]] _CCCL_DEVICE_API constexpr __insert_result
  cas_dependent_write(__value_type* __address, __value_type __expected, _Value __desired) noexcept
  {
    using mapped_type = ::cuda::std::decay_t<decltype(empty_value_sentinel())>;

    auto __expected_key = __expected.first;
    const auto success =
      detail::__atomic_compare_exchange<_Scope>(&__address->first, __expected_key, __key_type{__desired.first});

    // if __key success
    if (success)
    {
      detail::__atomic_store(&__address->second, mapped_type{__desired.second});
      return __insert_result::__success;
    }

    // Our __key was already present in the slot, so our __key is a duplicate
    // Shouldn't use `predicate` operator directly since it includes a redundant bitwise compare
    if (__predicate.__equal_to(__desired.first, __expected_key) == detail::__equal_result::__equal)
    {
      return __insert_result::__duplicate;
    }

    return __insert_result::__continue;
  }

  //!
  //! @brief Attempts to insert an element into a slot.
  //!
  //! @note Dispatches the correct implementation depending on the container
  //! type and presence of other operator mixins.
  //!
  //! @tparam Value Input type which is convertible to '__value_type'
  //!
  //! @param ____address Pointer to the slot in memory
  //! @param ____expected Element to compare against
  //! @param ____desired Element to insert
  //!
  //! @return Result of this operation, i.e., success/continue/duplicate
  template <class _Value>
  [[nodiscard]] _CCCL_DEVICE_API __insert_result
  __attempt_insert(__value_type* __address, __value_type __expected, _Value __desired) noexcept
  {
    if constexpr (__has_payload)
    {
      if constexpr (__has_packable_representation)
      {
        if (__storage_ref.__is_packed_cas_aligned())
        {
          return packed_cas(__address, __expected, __desired);
        }
      }
#  if (__CUDA_ARCH__ < 700)
      return cas_dependent_write(__address, __expected, __desired);
#  else
      return back_to_back_cas(__address, __expected, __desired);
#  endif
    }
    else
    {
      return packed_cas(__address, __expected, __desired);
    }
  }

  //!
  //! @brief Attempts to insert an element into a slot.
  //!
  //! @note Dispatches the correct implementation depending on the container
  //! type and presence of other operator mixins.
  //!
  //! @note `stable` indicates that the payload will only be updated once from the sentinel value to the desired value,
  //! meaning there can be no ABA situations.
  //!
  //! @tparam Value Input type which is convertible to '__value_type'
  //!
  //! @param ____address Pointer to the slot in memory
  //! @param ____expected Element to compare against
  //! @param ____desired Element to insert
  //!
  //! @return Result of this operation, i.e., success/continue/duplicate
  template <class _Value>
  [[nodiscard]] _CCCL_DEVICE_API __insert_result
  __attempt_insert_stable(__value_type* __address, __value_type __expected, _Value __desired) noexcept
  {
    if constexpr (__has_payload)
    {
      if constexpr (__has_packable_representation)
      {
        if (__storage_ref.__is_packed_cas_aligned())
        {
          return packed_cas(__address, __expected, __desired);
        }
      }
      return cas_dependent_write(__address, __expected, __desired);
    }
    else
    {
      return packed_cas(__address, __expected, __desired);
    }
  }

  //!
  //! @brief Waits until the slot payload has been updated
  //!
  //! @note The function will return once the slot payload is no longer equal to the sentinel
  //! Value.
  //!
  //! @tparam T Map slot type
  //!
  //! @param __slot The target slot to check payload with
  //! @param __sentinel The slot sentinel value
  template <class _Value>
  _CCCL_DEVICE_API void __wait_for_payload(_Value& __slot, _Value __sentinel) const noexcept
  {
    _Value __current;
    // TODO exponential backoff strategy
    do
    {
      __current = detail::__atomic_load(&__slot);
    } while (detail::__bitwise_compare(__current, __sentinel));
  }

  //! @brief Waits for a separately written payload when the slot cannot be inserted atomically.
  //!
  //! @tparam _SlotPtr Pointer-like type referring to a slot
  //!
  //! @param[in] __slot_ptr Pointer to the slot whose payload may still be pending
  template <class _SlotPtr>
  _CCCL_DEVICE_API void __maybe_wait_for_payload(_SlotPtr __slot_ptr) const noexcept
  {
    if constexpr (__has_payload)
    {
      if constexpr (__has_packable_representation)
      {
        if (__storage_ref.__is_packed_cas_aligned())
        {
          return;
        }
      }
      __wait_for_payload(__slot_ptr->second, empty_value_sentinel());
    }
  }
#endif // _CCCL_CUDA_COMPILATION()

  // TODO: Clean up the sentinel handling since it's duplicated in ref and equal wrapper
};
} // namespace cuda::experimental::cuco::__open_addressing

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDAX___CUCO_DETAIL_OPEN_ADDRESSING_REF_IMPL_CUH
