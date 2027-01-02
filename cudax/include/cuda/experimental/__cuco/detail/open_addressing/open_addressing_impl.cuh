//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_OPEN_ADDRESSING_IMPL_CUH
#define _CUDAX___CUCO_DETAIL_OPEN_ADDRESSING_IMPL_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/device/device_for.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/device_transform.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__algorithm/copy.h>
#include <cuda/__cmath/pow2.h>
#include <cuda/__container/buffer.h>
#include <cuda/__driver/driver_api.h>
#include <cuda/__hierarchy/level_dimensions.h>
#include <cuda/__iterator/constant_iterator.h>
#include <cuda/__iterator/counting_iterator.h>
#include <cuda/__iterator/transform_iterator.h>
#include <cuda/__launch/configuration.h>
#include <cuda/__launch/launch.h>
#include <cuda/__memory_resource/allocation_alignment.h>
#include <cuda/__runtime/api_wrapper.h>
#include <cuda/__stream/stream_ref.h>
#include <cuda/__type_traits/is_bitwise_comparable.h>
#include <cuda/__utility/no_init.h>
#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__exception/throw_error.h>
#include <cuda/std/__execution/env.h>
#include <cuda/std/__functional/identity.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__type_traits/is_base_of.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/span>

#include <cuda/experimental/__cuco/capacity.cuh>
#include <cuda/experimental/__cuco/detail/bitwise_compare.cuh>
#include <cuda/experimental/__cuco/detail/open_addressing/functors.cuh>
#include <cuda/experimental/__cuco/detail/open_addressing/kernels.cuh>
#include <cuda/experimental/__cuco/detail/open_addressing/slot_storage_ref.cuh>
#include <cuda/experimental/__cuco/detail/probing_scheme_base.cuh>
#include <cuda/experimental/__cuco/detail/utility/cuda.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>

#include <cuda/std/__cccl/prologue.h>

#if !_CCCL_CUDA_COMPILER(NVRTC)

namespace cuda::experimental::cuco::__open_addressing
{
//! @brief Open addressing implementation class.
//!
//! @note This class should NOT be used directly.
//!
//! @throw If the size of the given key type is larger than 8 bytes
//! @throw If the size of the given slot type is larger than 16 bytes
//! @throw If the given key type doesn't have unique object representations, i.e.,
//! `cuda::is_bitwise_comparable_v<_Key> == false`
//! @throw If the probing scheme type is not inherited from
//! `cuda::experimental::cuco::detail::__probing_scheme_base`
//!
//! @tparam _Key Type used for keys. Requires `cuda::is_bitwise_comparable_v<_Key>`
//! @tparam _Value Type used for storage values
//! @tparam _Scope The scope in which operations will be performed by individual threads
//! @tparam _KeyEqual Binary callable type used to compare two keys for equality
//! @tparam _ProbingScheme Probing scheme type
//! @tparam _BucketSize Number of slots per bucket
//! @tparam _MemoryResource Type of memory resource used for device storage
template <class _Key,
          class _Value,
          ::cuda::thread_scope _Scope,
          class _KeyEqual,
          class _ProbingScheme,
          int _BucketSize,
          class _MemoryResource>
class __open_addressing_impl
{
public:
  using __key_type _CCCL_NODEBUG            = _Key;
  using __value_type _CCCL_NODEBUG          = _Value;
  using __probing_scheme_type _CCCL_NODEBUG = _ProbingScheme;
  using __hasher _CCCL_NODEBUG              = typename __probing_scheme_type::hasher;
  using __size_type _CCCL_NODEBUG           = ::cuda::std::size_t;
  using __key_equal _CCCL_NODEBUG           = _KeyEqual;
  using __storage_ref_type _CCCL_NODEBUG    = __slot_storage_ref<__value_type, _BucketSize>;

  static constexpr auto __has_payload  = !::cuda::std::is_same_v<_Key, _Value>;
  static constexpr auto __cg_size      = _ProbingScheme::cg_size;
  static constexpr auto __bucket_size  = _BucketSize;
  static constexpr auto __thread_scope = _Scope;

  static_assert(sizeof(_Key) <= 8, "Container does not support key types larger than 8 bytes.");
  static_assert(sizeof(_Value) <= 16, "Container does not support slot types larger than 16 bytes.");
  static_assert(::cuda::is_bitwise_comparable_v<_Key>,
                "Key type must have unique object representations or have been explicitly declared as safe for "
                "bitwise comparison via specialization of cuda::is_bitwise_comparable_v<Key>.");
  static_assert(::cuda::std::is_base_of_v<detail::__probing_scheme_base<_ProbingScheme::cg_size>, _ProbingScheme>,
                "ProbingScheme must inherit from cuda::experimental::cuco::detail::__probing_scheme_base");

private:
  static constexpr auto __has_packable_representation =
    sizeof(__value_type) <= 8 && ::cuda::is_power_of_two(sizeof(__value_type))
    && ::cuda::std::is_trivially_copyable_v<__value_type>;

  // Align packable slots for whole-slot CAS. Non-packable payload slots retain their natural
  // alignment; key-only subword slots also need allocation padding for complete 32-bit accesses.
  static constexpr __size_type __storage_alignment =
    __has_payload ? (__has_packable_representation ? sizeof(__value_type) : alignof(__value_type))
                  : (sizeof(__value_type) < 4 ? 4 : sizeof(__value_type));

  __value_type __empty_slot_sentinel;
  __key_type __erased_key_sentinel;
  __key_equal __predicate;
  __probing_scheme_type __probing_scheme;
  mutable _MemoryResource __memory_resource;
  ::cuda::device_buffer<__value_type> __slots;

  //! @brief Computes the number of buckets for a requested capacity.
  [[nodiscard]] _CCCL_HOST_API static __size_type __compute_num_buckets(__size_type __requested_capacity)
  {
    return make_valid_capacity<_ProbingScheme, _BucketSize>(__requested_capacity) / _BucketSize;
  }

  //! @brief Computes the number of buckets for a given number of keys and load factor.
  [[nodiscard]] _CCCL_HOST_API static __size_type __compute_num_buckets(__size_type __n, double __load_factor)
  {
    return make_valid_capacity<_ProbingScheme, _BucketSize>(__n, __load_factor) / _BucketSize;
  }

  //! @brief Extracts the key from a slot.
  [[nodiscard]] _CCCL_HOST_API constexpr const __key_type& __extract_key(const __value_type& __slot) const noexcept
  {
    if constexpr (__has_payload)
    {
      return __slot.first;
    }
    else
    {
      return __slot;
    }
  }

  //! @brief Allocates and zero-initializes an RAII device counter.
  [[nodiscard]] _CCCL_HOST_API ::cuda::device_buffer<__size_type> __make_counter(::cuda::stream_ref __stream) const
  {
    return ::cuda::device_buffer<__size_type>{__stream, __memory_resource, {__size_type{0}}};
  }

  //! @brief Reads a device counter to host.
  [[nodiscard]] _CCCL_HOST_API __size_type
  __read_counter(const ::cuda::device_buffer<__size_type>& __counter, ::cuda::stream_ref __stream) const
  {
    __size_type __result;

#  if _CCCL_CTK_AT_LEAST(13, 0)
    ::cuda::copy_configuration __config{};
    __config.src_access_order = ::cuda::source_access_order::stream;

    const ::cuda::std::span<__size_type> __result_span{&__result, 1};
    ::cuda::copy_bytes(__stream, __counter, __result_span, __config);
#  else // ^^^ _CCCL_CTK_AT_LEAST(13, 0) ^^^ / vvv _CCCL_CTK_BELOW(13, 0) vvv
    ::cuda::__driver::__memcpyAsync(&__result, __counter.data(), sizeof(__size_type), __stream.get());
#  endif // _CCCL_CTK_BELOW(13, 0)
    __stream.sync();
    return __result;
  }

public:
  //! @brief Constructs an open addressing implementation with the given capacity.
  _CCCL_HOST_API __open_addressing_impl(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    __size_type __capacity,
    __value_type __empty_slot_sentinel,
    const _KeyEqual& __pred,
    const _ProbingScheme& __probing_scheme)
      : __empty_slot_sentinel{__empty_slot_sentinel}
      , __erased_key_sentinel{__extract_key(__empty_slot_sentinel)}
      , __predicate{__pred}
      , __probing_scheme{__probing_scheme}
      , __memory_resource{__mr}
      , __slots{__stream,
                __mr,
                __compute_num_buckets(__capacity) * _BucketSize,
                ::cuda::no_init,
                ::cuda::std::execution::prop{::cuda::allocation_alignment, __storage_alignment}}
  {
    clear_async(__stream);
  }

  //! @brief Constructs an open addressing implementation with capacity derived from desired load
  //! factor.
  _CCCL_HOST_API __open_addressing_impl(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    __size_type __n,
    double __desired_load_factor,
    __value_type __empty_slot_sentinel,
    const _KeyEqual& __pred,
    const _ProbingScheme& __probing_scheme)
      : __empty_slot_sentinel{__empty_slot_sentinel}
      , __erased_key_sentinel{__extract_key(__empty_slot_sentinel)}
      , __predicate{__pred}
      , __probing_scheme{__probing_scheme}
      , __memory_resource{__mr}
      , __slots{__stream,
                __mr,
                __compute_num_buckets(__n, __desired_load_factor) * _BucketSize,
                ::cuda::no_init,
                ::cuda::std::execution::prop{::cuda::allocation_alignment, __storage_alignment}}
  {
    clear_async(__stream);
  }

  //! @brief Constructs an open addressing implementation with erasure support.
  _CCCL_HOST_API __open_addressing_impl(
    ::cuda::stream_ref __stream,
    _MemoryResource __mr,
    __size_type __capacity,
    __value_type __empty_slot_sentinel,
    __key_type __erased_key_sentinel,
    const _KeyEqual& __pred,
    const _ProbingScheme& __probing_scheme)
      : __empty_slot_sentinel{__empty_slot_sentinel}
      , __erased_key_sentinel{__erased_key_sentinel}
      , __predicate{__pred}
      , __probing_scheme{__probing_scheme}
      , __memory_resource{__mr}
      , __slots{__stream,
                __mr,
                __compute_num_buckets(__capacity) * _BucketSize,
                ::cuda::no_init,
                ::cuda::std::execution::prop{::cuda::allocation_alignment, __storage_alignment}}
  {
    if (detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel()))
    {
      _CCCL_THROW_STD(invalid_argument, "The empty key sentinel and erased key sentinel cannot be the same value.");
    }
    clear_async(__stream);
  }

  //! @brief Copy-constructs an open addressing implementation.
  _CCCL_HIDE_FROM_ABI __open_addressing_impl(const __open_addressing_impl&) = default;

  //! @brief Move-constructs an open addressing implementation.
  _CCCL_HIDE_FROM_ABI __open_addressing_impl(__open_addressing_impl&&) = default;

  __open_addressing_impl& operator=(const __open_addressing_impl&) = delete;

  //! @brief Move-assigns an open addressing implementation.
  _CCCL_HIDE_FROM_ABI __open_addressing_impl& operator=(__open_addressing_impl&&) = default;

  // NVCC requires a non-defaulted destructor to honor the host annotation. The slot buffer must
  // be destroyed on the host. Explicitly default the other special members to preserve their behavior.
  _CCCL_HOST_API ~__open_addressing_impl() {} // NOLINT(modernize-use-equals-default)

  //! @brief Fills all slots with the empty sentinel.
  _CCCL_HOST_API void clear(::cuda::stream_ref __stream)
  {
    clear_async(__stream);
    __stream.sync();
  }

  //! @brief Asynchronously fills all slots with the empty sentinel.
  //!
  //! @throws cuda_error if the clear operation fails to launch
  _CCCL_HOST_API void clear_async(::cuda::stream_ref __stream)
  {
    const auto __n = capacity();
    if (__n == 0)
    {
      return;
    }
    _CCCL_TRY_RUNTIME_API(
      CUB_NS_QUALIFIER::DeviceTransform::Fill,
      "cuco: failed to clear slot storage",
      __slots.data(),
      __n,
      __empty_slot_sentinel,
      __stream);
  }

  //! @brief Inserts keys in `[first, last)` and returns the number of successful insertions.
  template <class _InputIt, class _Ref>
  _CCCL_HOST_API __size_type insert(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _Ref __container_ref)
  {
    return insert_if(
      __stream, __first, __last, ::cuda::constant_iterator<bool>{true}, ::cuda::std::identity{}, __container_ref);
  }

  //! @brief Inserts keys in `[first, last)` whose stencil satisfies `pred`.
  //!
  //! @return Number of successful insertions
  template <class _InputIt, class _StencilIt, class _Predicate, class _Ref>
  _CCCL_HOST_API __size_type insert_if(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _Ref __container_ref)
  {
    const auto __num_keys = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    if (__num_keys == 0)
    {
      return 0;
    }

    auto __counter = __make_counter(__stream);

    const auto __grid_size = detail::__grid_size(__num_keys, __cg_size);
    const auto __config    = ::cuda::make_config(
      ::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<detail::__default_block_size>());
    using __kernel_type _CCCL_NODEBUG =
      void (*)(_InputIt, __size_type, _StencilIt, _Predicate, typename _Ref::size_type*, _Ref);
    const __kernel_type __kernel = __open_addressing::__insert_if_n<__cg_size, detail::__default_block_size>;
    ::cuda::launch(
      __stream, __config, __kernel, __first, __num_keys, __stencil, __pred, __counter.data(), __container_ref);

    return __read_counter(__counter, __stream);
  }

  //! @brief Asynchronously inserts keys in `[first, last)`.
  //!
  //! @throws cuda_error if the insert operation fails to launch
  template <class _InputIt, class _Ref>
  _CCCL_HOST_API void insert_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _Ref __container_ref)
  {
    insert_if_async(
      __stream, __first, __last, ::cuda::constant_iterator<bool>{true}, ::cuda::std::identity{}, __container_ref);
  }

  //! @brief Asynchronously inserts keys in `[first, last)` whose stencil satisfies `pred`.
  //!
  //! @throws cuda_error if the insert operation fails to launch
  template <class _InputIt, class _StencilIt, class _Predicate, class _Ref>
  _CCCL_HOST_API void insert_if_async(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _Ref __container_ref)
  {
    const auto __num_keys = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    if (__num_keys == 0)
    {
      return;
    }

    if constexpr (__cg_size == 1)
    {
      __open_addressing::__insert_if_fn __op{__first, __stencil, __pred, __container_ref};
      _CCCL_TRY_RUNTIME_API(
        CUB_NS_QUALIFIER::DeviceFor::Bulk, "cuco: failed to insert keys", __num_keys, __op, __stream);
    }
    else
    {
      const auto __grid_size = detail::__grid_size(__num_keys, __cg_size);
      const auto __config    = ::cuda::make_config(
        ::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<detail::__default_block_size>());
      using __kernel_type _CCCL_NODEBUG = void (*)(_InputIt, __size_type, _StencilIt, _Predicate, _Ref);
      const __kernel_type __kernel      = __open_addressing::__insert_if_n<__cg_size, detail::__default_block_size>;
      ::cuda::launch(__stream, __config, __kernel, __first, __num_keys, __stencil, __pred, __container_ref);
    }
  }

  //! @brief Asynchronously inserts each element and returns its mapped value or key and insertion status.
  //!
  //! @throws cuda_error if the insert operation fails to launch
  //!
  //! @tparam _InputIt Device accessible random access input iterator
  //! @tparam _FoundIt Device accessible output iterator assignable from the mapped or key type
  //! @tparam _InsertedIt Device accessible output iterator assignable from bool
  //! @tparam _Ref Device reference to the container
  //!
  //! @param[in] __stream CUDA stream used for insertion
  //! @param[in] __first Beginning of the input sequence
  //! @param[in] __last End of the input sequence
  //! @param[out] __found_begin Beginning of the mapped-value or key output sequence
  //! @param[out] __inserted_begin Beginning of the insertion-status output sequence
  //! @param[in,out] __container_ref Container in which to insert the input elements
  template <class _InputIt, class _FoundIt, class _InsertedIt, class _Ref>
  _CCCL_HOST_API void insert_and_find_async(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _FoundIt __found_begin,
    _InsertedIt __inserted_begin,
    _Ref __container_ref)
  {
    const auto __num_keys = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    if (__num_keys == 0)
    {
      return;
    }

    const auto __grid_size = detail::__grid_size(__num_keys, __cg_size);
    const auto __config    = ::cuda::make_config(
      ::cuda::block_dims<detail::__default_block_size>(), ::cuda::grid_dims(static_cast<unsigned>(__grid_size)));
    ::cuda::launch(
      __stream,
      __config,
      __open_addressing::
        __insert_and_find_n<__cg_size, detail::__default_block_size, _InputIt, _FoundIt, _InsertedIt, _Ref>,
      __first,
      __num_keys,
      __found_begin,
      __inserted_begin,
      __container_ref);
  }

  //! @brief Asynchronously inserts or assigns pairs in `[__first, __last)`.
  //!
  //! @throws cuda_error if the operation fails to launch
  template <class _InputIt, class _Ref>
  _CCCL_HOST_API void
  insert_or_assign_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _Ref __container_ref)
  {
    const auto __num_keys = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    if (__num_keys == 0)
    {
      return;
    }
    const auto __grid_size = detail::__grid_size(__num_keys, __cg_size);
    const auto __config    = ::cuda::make_config(
      ::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<detail::__default_block_size>());
    const auto& __kernel =
      __open_addressing::__insert_or_assign_n<__cg_size, detail::__default_block_size, _InputIt, _Ref>;
    ::cuda::launch(__stream, __config, __kernel, __first, __num_keys, __container_ref);
  }

  //! @brief Asynchronously erases keys in `[__first, __last)`.
  //!
  //! @throws std::logic_error if no distinct erased key sentinel was given at construction
  //! @throws cuda_error if the erase operation fails to launch
  template <class _InputIt, class _Ref>
  _CCCL_HOST_API void erase_async(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _Ref __container_ref)
  {
    if (detail::__bitwise_compare(empty_key_sentinel(), erased_key_sentinel()))
    {
      _CCCL_THROW_STD(invalid_argument, "The empty key sentinel and erased key sentinel cannot be the same value.");
    }

    const auto __num_keys = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    if (__num_keys == 0)
    {
      return;
    }
    const auto __grid_size = detail::__grid_size(__num_keys, __cg_size);
    const auto __config    = ::cuda::make_config(
      ::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<detail::__default_block_size>());
    const auto& __kernel = __open_addressing::__erase_n<__cg_size, detail::__default_block_size, _InputIt, _Ref>;
    ::cuda::launch(__stream, __config, __kernel, __first, __num_keys, __container_ref);
  }

  //! @brief Asynchronously checks if keys in `[first, last)` exist in the container.
  //!
  //! @throws cuda_error if the query operation fails to launch
  template <class _InputIt, class _OutputIt, class _Ref>
  _CCCL_HOST_API void contains_async(
    ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin, _Ref __container_ref) const
  {
    contains_if_async(
      __stream,
      __first,
      __last,
      ::cuda::constant_iterator<bool>{true},
      ::cuda::std::identity{},
      __output_begin,
      __container_ref);
  }

  //! @brief Asynchronously checks if keys in `[first, last)` whose stencil satisfies `pred` exist.
  //!
  //! For each key `first[i]`, writes whether the key is present when `pred(stencil[i])` is true;
  //! otherwise writes false.
  //!
  //! @throws cuda_error if the query operation fails to launch
  template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt, class _Ref>
  _CCCL_HOST_API void contains_if_async(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _OutputIt __output_begin,
    _Ref __container_ref) const
  {
    const auto __num_keys = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    if (__num_keys == 0)
    {
      return;
    }

    if constexpr (__cg_size == 1)
    {
      __open_addressing::__contains_if_fn __op{__first, __stencil, __pred, __output_begin, __container_ref};
      _CCCL_TRY_RUNTIME_API(CUB_NS_QUALIFIER::DeviceFor::Bulk, "cuco: failed to query keys", __num_keys, __op, __stream);
    }
    else
    {
      const auto __grid_size = detail::__grid_size(__num_keys, __cg_size);
      const auto __config    = ::cuda::make_config(
        ::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<detail::__default_block_size>());
      const auto& __kernel = __open_addressing::
        __contains_if_n<__cg_size, detail::__default_block_size, _InputIt, _StencilIt, _Predicate, _OutputIt, _Ref>;
      ::cuda::launch(
        __stream, __config, __kernel, __first, __num_keys, __stencil, __pred, __output_begin, __container_ref);
    }
  }

  //! @brief Asynchronously finds payloads for keys in `[first, last)` whose stencil satisfies `pred`.
  //!
  //! For each key `first[i]` with `pred(stencil[i]) == true` that is present, the associated payload is
  //! written to the corresponding output position; otherwise the empty value sentinel is written.
  //!
  //! @throws cuda_error if the query operation fails to launch
  template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt, class _Ref>
  _CCCL_HOST_API void find_if_async(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _OutputIt __output_begin,
    _Ref __container_ref) const
  {
    const auto __num_keys = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    if (__num_keys == 0)
    {
      return;
    }

    const auto __grid_size = detail::__grid_size(__num_keys, __cg_size);
    const auto __config    = ::cuda::make_config(
      ::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<detail::__default_block_size>());
    const auto& __kernel = __open_addressing::
      __find_if_n<__cg_size, detail::__default_block_size, _InputIt, _StencilIt, _Predicate, _OutputIt, _Ref>;
    ::cuda::launch(
      __stream, __config, __kernel, __first, __num_keys, __stencil, __pred, __output_begin, __container_ref);
  }

  //! @brief Asynchronously finds the payloads for keys in `[first, last)`.
  //!
  //! For each key that is present, the associated payload is written to the corresponding output
  //! position; for each key that is absent, the empty value sentinel is written instead.
  //!
  //! @throws cuda_error if the query operation fails to launch
  template <class _InputIt, class _OutputIt, class _Ref>
  _CCCL_HOST_API void find_async(
    ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _OutputIt __output_begin, _Ref __container_ref) const
  {
    find_if_async(
      __stream,
      __first,
      __last,
      ::cuda::constant_iterator<bool>{true},
      ::cuda::std::identity{},
      __output_begin,
      __container_ref);
  }

  //!
  //! @brief Counts the occurrences of keys in `[__first, __last)` contained in the container
  //!
  //! @return The sum of total occurrences of all keys in `[__first, __last)`
  template <class _InputIt, class _Ref>
  _CCCL_HOST_API __size_type
  count(::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _Ref __container_ref) const
  {
    return count_if(
      __stream, __first, __last, ::cuda::constant_iterator<bool>{true}, ::cuda::std::identity{}, __container_ref);
  }

  //! @brief Counts the occurrences of keys in `[__first, __last)` contained in the container
  //! if `pred` of the corresponding stencil returns true.
  //!
  //! @return The sum of total occurrences of all keys in `[__first, __last)`
  template <class _InputIt, class _StencilIt, class _Predicate, class _Ref>
  _CCCL_HOST_API __size_type count_if(
    ::cuda::stream_ref __stream,
    _InputIt __first,
    _InputIt __last,
    _StencilIt __stencil,
    _Predicate __pred,
    _Ref __container_ref) const
  {
    const auto __num_keys = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    if (__num_keys == 0)
    {
      __stream.sync();
      return 0;
    }

    auto __counter = __make_counter(__stream);

    const auto __grid_size = detail::__grid_size(__num_keys, __cg_size, 4);
    const auto __config    = ::cuda::make_config(
      ::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<detail::__default_block_size>());

    using __kernel_type _CCCL_NODEBUG =
      void (*)(_InputIt, ::cuda::std::size_t, _StencilIt, _Predicate, typename _Ref::size_type*, _Ref);

    const __kernel_type __kernel = __open_addressing::__count_if_n<__cg_size, detail::__default_block_size>;
    ::cuda::launch(
      __stream, __config, __kernel, __first, __num_keys, __stencil, __pred, __counter.data(), __container_ref);

    return __read_counter(__counter, __stream);
  }

  //! @brief Asynchronously applies `__callback_op` to a copy of every slot matching each key in
  //! `[__first, __last)`.
  //!
  //! @note The return value of `__callback_op`, if any, is ignored.
  //!
  //! @throws cuda_error if the query operation fails to launch
  template <class _InputIt, class _CallbackOp, class _Ref>
  _CCCL_HOST_API void for_each_async(
    ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last, _CallbackOp __callback_op, _Ref __container_ref)
    const
  {
    const auto __num_keys = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    if (__num_keys == 0)
    {
      return;
    }

    if constexpr (__cg_size == 1)
    {
      __open_addressing::__for_each_fn __op{__first, __callback_op, __container_ref};
      _CCCL_TRY_RUNTIME_API(CUB_NS_QUALIFIER::DeviceFor::Bulk, "cuco: failed to query keys", __num_keys, __op, __stream);
    }
    else
    {
      const auto __grid_size = detail::__grid_size(__num_keys, __cg_size);
      const auto __config    = ::cuda::make_config(
        ::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<detail::__default_block_size>());
      const auto& __kernel =
        __open_addressing::__for_each_n<__cg_size, detail::__default_block_size, _InputIt, _CallbackOp, _Ref>;
      ::cuda::launch(__stream, __config, __kernel, __first, __num_keys, __callback_op, __container_ref);
    }
  }

  //! @brief Asynchronously regenerates the container without changing its capacity.
  //!
  //! @tparam _Container Owning container type
  //!
  //! @param[in] __stream CUDA stream used for this operation
  //! @param[in] __container Owning container whose reference is rebuilt after storage replacement
  template <class _Container>
  _CCCL_HOST_API void rehash_async(::cuda::stream_ref __stream, const _Container& __container)
  {
    rehash_async(__stream, capacity(), __container);
  }

  //! @brief Asynchronously replaces the slot storage and reinserts all filled slots.
  //!
  //! @tparam _Container Owning container type
  //!
  //! @param[in] __stream CUDA stream used for this operation
  //! @param[in] __capacity Requested new capacity
  //! @param[in] __container Owning container whose reference is rebuilt after storage replacement
  template <class _Container>
  _CCCL_HOST_API void rehash_async(::cuda::stream_ref __stream, __size_type __capacity, const _Container& __container)
  {
    const auto __new_capacity = __compute_num_buckets(__capacity) * _BucketSize;
    ::cuda::device_buffer<__value_type> __new_slots{
      __stream,
      __memory_resource,
      __new_capacity,
      ::cuda::no_init,
      ::cuda::std::execution::prop{::cuda::allocation_alignment, __storage_alignment}};

    _CCCL_TRY_RUNTIME_API(
      CUB_NS_QUALIFIER::DeviceTransform::Fill,
      "cuco: failed to initialize rehashed slot storage",
      __new_slots.data(),
      __new_capacity,
      __empty_slot_sentinel,
      __stream);

    __slots.swap(__new_slots);

    if (!__new_slots.empty())
    {
      constexpr auto __block_size = detail::__default_block_size;
      const auto __grid_size      = detail::__grid_size(__new_slots.size());
      const auto __old_storage = __storage_ref_type{__new_slots.data(), static_cast<__size_type>(__new_slots.size())};
      const auto __new_ref     = __container.ref();
      const auto __is_filled = __slot_is_filled<__has_payload, __key_type>{empty_key_sentinel(), erased_key_sentinel()};

      using __new_ref_type _CCCL_NODEBUG   = decltype(__container.ref());
      using __predicate_type _CCCL_NODEBUG = __slot_is_filled<__has_payload, __key_type>;
      const auto __config =
        ::cuda::make_config(::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<__block_size>());
      const auto& __kernel =
        __open_addressing::__rehash<__block_size, __storage_ref_type, __new_ref_type, __predicate_type>;
      ::cuda::launch(__stream, __config, __kernel, __old_storage, __new_ref, __is_filled);
    }

    __new_slots.destroy(__stream);
  }

  //! @brief Retrieves all elements in the container.
  //!
  //! @note This function synchronizes the given stream.
  //!
  //! @tparam _OutputIt Device-accessible random access output iterator
  //!
  //! @param __stream CUDA stream used for this operation
  //! @param __output_begin Beginning of the output range
  //!
  //! @return Iterator indicating the end of the output
  template <class _OutputIt>
  [[nodiscard]] _CCCL_HOST_API _OutputIt retrieve_all(::cuda::stream_ref __stream, _OutputIt __output_begin) const
  {
    auto __counter = __make_counter(__stream);

    const auto __input_begin = ::cuda::make_transform_iterator(
      ::cuda::counting_iterator<__size_type>{0}, __get_slot<__has_payload, __storage_ref_type>{storage_ref()});
    const auto __is_filled = __slot_is_filled<__has_payload, __key_type>{empty_key_sentinel(), erased_key_sentinel()};
    const auto __env       = ::cuda::std::execution::env{__stream, __memory_resource};

    _CCCL_TRY_RUNTIME_API(
      CUB_NS_QUALIFIER::DeviceSelect::If,
      "cuco: failed to retrieve all elements",
      __input_begin,
      __output_begin,
      __counter.data(),
      capacity(),
      __is_filled,
      __env);

    return __output_begin + __read_counter(__counter, __stream);
  }

  //! @brief Gets the number of elements in the container.
  //!
  //! @note This function synchronizes the given stream.
  //!
  //! @param __stream CUDA stream used to get the number of elements
  //!
  //! @return The number of elements in the container
  [[nodiscard]] _CCCL_HOST_API __size_type size(::cuda::stream_ref __stream) const
  {
    auto __counter = __make_counter(__stream);

    const auto __input_begin = ::cuda::make_transform_iterator(
      ::cuda::counting_iterator<__size_type>{0}, __get_slot<__has_payload, __storage_ref_type>{storage_ref()});
    const auto __is_filled = __slot_is_filled<__has_payload, __key_type>{empty_key_sentinel(), erased_key_sentinel()};
    const auto __env       = ::cuda::std::execution::env{__stream, __memory_resource};

    _CCCL_TRY_RUNTIME_API(
      CUB_NS_QUALIFIER::DeviceReduce::TransformReduce,
      "cuco: failed to get the number of elements",
      __input_begin,
      __counter.data(),
      capacity(),
      ::cuda::std::plus<__size_type>{},
      __is_filled,
      __size_type{0},
      __env);

    return __read_counter(__counter, __stream);
  }

  //! @brief Returns the total number of slots.
  [[nodiscard]] _CCCL_HOST_API constexpr __size_type capacity() const noexcept
  {
    return static_cast<__size_type>(__slots.size());
  }

  //! @brief Returns a pointer to the underlying slot array.
  [[nodiscard]] _CCCL_HOST_API __value_type* data() const noexcept
  {
    return const_cast<__value_type*>(__slots.data());
  }

  //! @brief Returns the empty key sentinel.
  [[nodiscard]] _CCCL_HOST_API constexpr __key_type empty_key_sentinel() const noexcept
  {
    return __extract_key(__empty_slot_sentinel);
  }

  //! @brief Returns the erased key sentinel.
  [[nodiscard]] _CCCL_HOST_API constexpr __key_type erased_key_sentinel() const noexcept
  {
    return __erased_key_sentinel;
  }

  //! @brief Returns the key comparison function.
  [[nodiscard]] _CCCL_HOST_API constexpr __key_equal key_eq() const
  {
    return __predicate;
  }

  //! @brief Returns the probing scheme.
  [[nodiscard]] _CCCL_HOST_API constexpr __probing_scheme_type probing_scheme() const
  {
    return __probing_scheme;
  }

  //! @brief Returns the hash function.
  [[nodiscard]] _CCCL_HOST_API constexpr __hasher hash_function() const
  {
    return probing_scheme().hash_function();
  }

  //! @brief Returns a non-owning reference to the stored slots.
  [[nodiscard]] _CCCL_HOST_API __storage_ref_type storage_ref() const noexcept
  {
    return __storage_ref_type{const_cast<__value_type*>(__slots.data()), capacity()};
  }
};
} // namespace cuda::experimental::cuco::__open_addressing

#endif // !_CCCL_CUDA_COMPILER(NVRTC)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDAX___CUCO_DETAIL_OPEN_ADDRESSING_IMPL_CUH
