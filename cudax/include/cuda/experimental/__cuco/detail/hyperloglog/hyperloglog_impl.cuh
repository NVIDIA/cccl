//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_HYPERLOGLOG_IMPL_CUH
#define _CUDAX___CUCO_DETAIL_HYPERLOGLOG_IMPL_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__algorithm/copy.h>
#include <cuda/__atomic_counter/atomic_counter.h>
#include <cuda/__container/buffer.h>
#include <cuda/__device/attributes.h>
#include <cuda/__driver/driver_api.h>
#include <cuda/__hierarchy/hierarchy_levels.h>
#include <cuda/__hierarchy/level_dimensions.h>
#include <cuda/__launch/configuration.h>
#include <cuda/__launch/launch.h>
#include <cuda/__memory/is_aligned.h>
#include <cuda/__memory_resource/legacy_pinned_memory_resource.h>
#include <cuda/__runtime/api_wrapper.h>
#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/__stream/stream_ref.h>
#include <cuda/__utility/in_range.h>
#include <cuda/__utility/no_init.h>
#include <cuda/atomic>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__atomic/order.h>
#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__bit/countr.h>
#include <cuda/std/__bit/integral.h>
#include <cuda/std/__cmath/logarithms.h>
#include <cuda/std/__cmath/rounding_functions.h>
#include <cuda/std/__cstddef/byte.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__exception/throw_error.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__memory/pointer_traits.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>
#include <cuda/std/span>

#include <cuda/experimental/__cuco/detail/hyperloglog/finalizer.cuh>
#include <cuda/experimental/__cuco/detail/hyperloglog/kernels.cuh>
#include <cuda/experimental/__cuco/detail/utility/strong_type.cuh>

#include <cooperative_groups.h>
#include <cuda.h>

#include <cooperative_groups/reduce.h>
#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco
{
CUDAX_CUCO_DEFINE_STRONG_TYPE(__sketch_size_kb_t, double);

CUDAX_CUCO_DEFINE_STRONG_TYPE(__standard_deviation_t, double);

CUDAX_CUCO_DEFINE_STRONG_TYPE(__precision_t, ::cuda::std::int32_t);

//! @brief A GPU-accelerated utility for approximating the number of distinct items in a multiset.
//!
//! @note This class implements the HyperLogLog/HyperLogLog++ algorithm:
//! https://static.googleusercontent.com/media/research.google.com/de//pubs/archive/40671.pdf.
//!
//! @tparam _Tp Type of items to count
//! @tparam _Scope The scope in which operations will be performed by individual threads
//! @tparam _Policy Policy bundling hash function, bit-slicing rule, and finalizer
template <class _Tp, ::cuda::thread_scope _Scope, class _Policy>
class __hyperloglog_impl
{
  using __fp_type _CCCL_NODEBUG = double; ///< Floating point type used for reduction

public:
  using __value_type _CCCL_NODEBUG    = _Tp; ///< Type of items to count
  using __policy_type _CCCL_NODEBUG   = _Policy; ///< Policy type
  using __hasher _CCCL_NODEBUG        = typename _Policy::hasher; ///< Hash function type
  using __register_type _CCCL_NODEBUG = typename _Policy::register_type; ///< HLL register type

private:
  _Policy __policy; ///< Policy used to hash items, slice the hash, and finalize the estimate
  ::cuda::std::int32_t __precision; ///< HLL precision parameter
  ::cuda::std::span<__register_type> __sketch; ///< HLL sketch storage

  template <class _Tp_, ::cuda::thread_scope _Scope_, class _Policy_>
  friend struct __hyperloglog_impl;

public:
  static constexpr auto __thread_scope = _Scope; ///< CUDA thread scope

  template <::cuda::thread_scope _NewScope>
  using __rebind_scope _CCCL_NODEBUG = __hyperloglog_impl<_Tp, _NewScope, _Policy>; ///< Ref type with new thread scope

  //! @brief Constructs a non-owning `__hyperloglog_impl` object.
  //!
  //! @throw If sketch size < 0.0625KB or 64B or standard deviation > 0.2765. Throws if called from
  //! host; __trap() if called from device.
  //! @throw If sketch size implies precision outside [4, 18]. Throws if called from host; __trap() if
  //! called from device.
  //! @throw If sketch storage has insufficient alignment. Throws if called from host; __trap() if called from device.
  //!
  //! @param __sketch_span Reference to sketch storage
  //! @param __policy The policy used to hash items and finalize the estimate
  _CCCL_HOST_DEVICE_API constexpr __hyperloglog_impl(::cuda::std::span<::cuda::std::byte> __sketch_span,
                                                     const _Policy& __policy)
      : __policy{__policy}
      , __precision{::cuda::std::countr_zero(
          __sketch_bytes(static_cast<::cuda::experimental::cuco::__sketch_size_kb_t>(__sketch_span.size() / 1024.0))
          / sizeof(__register_type))}
      , __sketch{reinterpret_cast<int*>(__sketch_span.data()), __sketch_bytes() / sizeof(__register_type)}
  // MSVC fails with __register_type*, use int* instead
  {
    constexpr ::cuda::std::size_t __minimum_sketch_bytes = sizeof(__register_type) * (1ull << 4);
    if (__sketch_span.size() < __minimum_sketch_bytes)
    {
      _CCCL_THROW_STD(invalid_argument, "Minimum required sketch size is 0.0625KB or 64B");
    }

    if (!::cuda::is_aligned(__sketch_span.data(), __sketch_alignment()))
    {
      _CCCL_THROW_STD(invalid_argument, "Sketch storage has insufficient alignment");
    }

    if (!::cuda::in_range(__precision, 4, 18))
    {
      _CCCL_THROW_STD(invalid_argument, "Minimum required sketch size is 0.0625KB or 64B");
    }
  }

  //! @brief Resets the estimator, i.e., clears the current count estimate.
  //!
  //! @tparam _CG CUDA Cooperative Group type
  //!
  //! @param __group CUDA Cooperative group this operation is executed in
  template <class _CG>
  _CCCL_DEVICE_API constexpr void __clear(_CG __group) noexcept
  {
    for (int __i = __group.thread_rank(); __i < __sketch.size(); __i += __group.size())
    {
      __sketch[__i] = 0;
    }
  }

  //! @brief Resets the estimator, i.e., clears the current count estimate.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `__clear_async`.
  //!
  //! @param __stream CUDA stream this operation is executed in
  _CCCL_HOST_API constexpr void __clear(::cuda::stream_ref __stream)
  {
    __clear_async(__stream);
    __stream.sync();
  }

  //! @brief Asynchronously resets the estimator, i.e., clears the current count estimate.
  //!
  //! @param __stream CUDA stream this operation is executed in
  _CCCL_HOST_API constexpr void __clear_async(::cuda::stream_ref __stream)
  {
    ::cuda::launch(__stream,
                   ::cuda::make_config(::cuda::grid_dims<1>(), ::cuda::block_dims<1024>()),
                   ::cuda::experimental::cuco::__hyperloglog_ns::__clear<__hyperloglog_impl>,
                   *this);
  }

  //! @brief Adds an item to the estimator.
  //!
  //! @note Hash, register index, and rho are determined by the active policy.
  //!
  //! @param __item The item to be counted
  _CCCL_DEVICE_API constexpr void __add(const _Tp& __item) noexcept
  {
    const auto __h = __policy.hash(__item);
    __update_max(__policy.register_index(__h, __precision), __policy.register_value(__h, __precision));
  }

  //! @brief Asynchronously adds to be counted items to the estimator.
  //!
  //! @tparam _InputIt Device accessible random access input iterator where
  //! <tt>std::is_convertible<std::iterator_traits<_InputIt>::value_type,
  //! _Tp></tt> is `true`
  //!
  //! @param __first Beginning of the sequence of items
  //! @param __last End of the sequence of items
  //! @param __stream CUDA stream this operation is executed in
  template <class _InputIt>
  _CCCL_HOST_API void __add_async(_InputIt __first, _InputIt __last, ::cuda::stream_ref __stream)
  {
    const auto __num_items = ::cuda::std::distance(__first, __last);
    if (__num_items == 0)
    {
      return;
    }

    // Shared-memory configuration and occupancy queries must use the stream's context.
    const ::cuda::__ensure_current_context __ctx_guard{__stream};

    using __vector_kernel_type _CCCL_NODEBUG = void (*)(const __value_type*, ::cuda::std::int64_t, __hyperloglog_impl);
    int __grid_size                          = 0;
    int __block_size                         = 0;
    const int __shmem_bytes                  = __sketch_bytes();
    __vector_kernel_type __vector_kernel     = nullptr;

    // Vectorized loads require contiguous input with no element conversion.
    constexpr bool __can_vectorize = [] {
      if constexpr (::cuda::std::contiguous_iterator<_InputIt>)
      {
        using __input_reference _CCCL_NODEBUG = ::cuda::std::iter_reference_t<_InputIt>;
        return ::cuda::std::is_same_v<__input_reference, __value_type&>
            || ::cuda::std::is_same_v<__input_reference, const __value_type&>;
      }
      else
      {
        return false;
      }
    }();
    if constexpr (__can_vectorize)
    {
      const auto __ptr                  = ::cuda::std::to_address(__first);
      constexpr auto __max_vector_bytes = 32;
      const auto __alignment =
        1u << ::cuda::std::countr_zero(reinterpret_cast<::cuda::std::uintptr_t>(__ptr) | __max_vector_bytes);
      const auto __vector_size = __alignment / sizeof(__value_type);

      switch (__vector_size)
      {
        using ::cuda::experimental::cuco::__hyperloglog_ns::__add_shmem_vectorized;
        case 2:
          __vector_kernel = __add_shmem_vectorized<2, __hyperloglog_impl>;
          break;
        case 4:
          __vector_kernel = __add_shmem_vectorized<4, __hyperloglog_impl>;
          break;
        case 8:
          __vector_kernel = __add_shmem_vectorized<8, __hyperloglog_impl>;
          break;
        case 16:
          __vector_kernel = __add_shmem_vectorized<16, __hyperloglog_impl>;
          break;
      };
    }

    if (__vector_kernel != nullptr && __try_reserve_shmem(__vector_kernel, __shmem_bytes, __stream))
    {
      if constexpr (__can_vectorize)
      {
        // We make use of the occupancy calculator to get the minimum number of blocks which still
        // saturates the GPU. This reduces the shmem initialization overhead and atomic contention
        // on the final register array during the merge phase.
        _CCCL_TRY_RUNTIME_API(
          ::cudaOccupancyMaxPotentialBlockSize,
          "cudaOccupancyMaxPotentialBlockSize failed",
          &__grid_size,
          &__block_size,
          __vector_kernel,
          __shmem_bytes);

        ::cuda::launch(
          __stream,
          ::cuda::make_config(::cuda::grid_dims(__grid_size),
                              ::cuda::block_dims(__block_size),
                              ::cuda::dynamic_shared_memory<::cuda::std::byte[]>(__shmem_bytes, ::cuda::non_portable)),
          __vector_kernel,
          ::cuda::std::to_address(__first),
          __num_items,
          *this);
      }
    }
    else
    {
      auto __kernel = ::cuda::experimental::cuco::__hyperloglog_ns::__add_shmem<_InputIt, __hyperloglog_impl>;
      if (__try_reserve_shmem(__kernel, __shmem_bytes, __stream))
      {
        _CCCL_TRY_RUNTIME_API(
          ::cudaOccupancyMaxPotentialBlockSize,
          "cudaOccupancyMaxPotentialBlockSize failed",
          &__grid_size,
          &__block_size,
          __kernel,
          __shmem_bytes);

        ::cuda::launch(
          __stream,
          ::cuda::make_config(::cuda::grid_dims(__grid_size),
                              ::cuda::block_dims(__block_size),
                              ::cuda::dynamic_shared_memory<::cuda::std::byte[]>(__shmem_bytes, ::cuda::non_portable)),
          __kernel,
          __first,
          __num_items,
          *this);
      }
      else
      {
        // Computes sketch directly in global memory. (Fallback path in case there is not enough
        // shared memory available)
        __kernel = ::cuda::experimental::cuco::__hyperloglog_ns::__add_gmem<_InputIt, __hyperloglog_impl>;

        _CCCL_TRY_RUNTIME_API(
          ::cudaOccupancyMaxPotentialBlockSize,
          "cudaOccupancyMaxPotentialBlockSize failed",
          &__grid_size,
          &__block_size,
          __kernel,
          0);

        ::cuda::launch(
          __stream,
          ::cuda::make_config(::cuda::grid_dims(__grid_size), ::cuda::block_dims(__block_size)),
          __kernel,
          __first,
          __num_items,
          *this);
      }
    }
  }

  //! @brief Adds to be counted items to the estimator.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `__add_async`.
  //!
  //! @tparam _InputIt Device accessible random access input iterator where
  //! <tt>std::is_convertible<std::iterator_traits<_InputIt>::value_type,
  //! _Tp></tt> is `true`
  //!
  //! @param __first Beginning of the sequence of items
  //! @param __last End of the sequence of items
  //! @param __stream CUDA stream this operation is executed in
  template <class _InputIt>
  _CCCL_HOST_API constexpr void __add(_InputIt __first, _InputIt __last, ::cuda::stream_ref __stream)
  {
    __add_async(__first, __last, __stream);
    __stream.sync();
  }

  //! @brief Merges the result of `other` estimator reference into `*this` estimator reference.
  //!
  //! @throw If __sketch_bytes() != other.__sketch_bytes(), then terminates execution with a device __trap()
  //!
  //! @tparam _CG CUDA Cooperative Group type
  //! @tparam _OtherScope Thread scope of `other` estimator
  //!
  //! @param __group CUDA Cooperative group this operation is executed in
  //! @param __other Other estimator reference to be merged into `*this`
  template <class _CG, ::cuda::thread_scope _OtherScope>
  _CCCL_DEVICE_API constexpr void __merge(_CG __group, const __hyperloglog_impl<_Tp, _OtherScope, _Policy>& __other)
  {
    if (__other.__precision != __precision)
    {
      _CCCL_THROW_STD(invalid_argument, "Cannot merge estimators with different sketch sizes");
    }

    for (int __i = __group.thread_rank(); __i < __sketch.size(); __i += __group.size())
    {
      __update_max(__i, __other.__sketch[__i]);
    }
  }

  //! @brief Asynchronously merges the result of `other` estimator reference into `*this`
  //! estimator.
  //!
  //! @throw If __sketch_bytes() != __other.__sketch_bytes(), then terminates execution with a device __trap()
  //!
  //! @tparam _OtherScope Thread scope of `other` estimator
  //!
  //! @param __other Other estimator reference to be merged into `*this`
  //! @param __stream CUDA stream this operation is executed in
  template <::cuda::thread_scope _OtherScope>
  _CCCL_HOST_API constexpr void
  __merge_async(const __hyperloglog_impl<_Tp, _OtherScope, _Policy>& __other, ::cuda::stream_ref __stream)
  {
    if (__other.__precision != __precision)
    {
      _CCCL_THROW_STD(invalid_argument, "Cannot merge estimators with different sketch sizes");
    }

    ::cuda::launch(
      __stream,
      ::cuda::make_config(::cuda::grid_dims<1>(), ::cuda::block_dims<1024>()),
      ::cuda::experimental::cuco::__hyperloglog_ns::__merge<__hyperloglog_impl<_Tp, _OtherScope, _Policy>,
                                                            __hyperloglog_impl>,
      __other,
      *this);
  }

  //! @brief Merges the result of `other` estimator reference into `*this` estimator.
  //!
  //! @note This function synchronizes the given stream. For asynchronous execution use
  //! `__merge_async`.
  //!
  //! @throw If __sketch_bytes() != __other.__sketch_bytes(), then terminates execution with a device __trap()
  //!
  //! @tparam _OtherScope Thread scope of `other` estimator
  //!
  //! @param __other Other estimator reference to be merged into `*this`
  //! @param __stream CUDA stream this operation is executed in
  template <::cuda::thread_scope _OtherScope>
  _CCCL_HOST_API constexpr void
  __merge(const __hyperloglog_impl<_Tp, _OtherScope, _Policy>& __other, ::cuda::stream_ref __stream)
  {
    __merge_async(__other, __stream);
    __stream.sync();
  }

  //! @brief Compute the estimated distinct items count.
  //!
  //! @param __group CUDA thread block group this operation is executed in
  //!
  //! @return Approximate distinct items count
  [[nodiscard]] _CCCL_DEVICE_API double __estimate(const ::cooperative_groups::thread_block& __group) const noexcept
  {
    __shared__ ::cuda::atomic<__fp_type, ::cuda::std::thread_scope_block> __block_sum;
    __shared__ ::cuda::atomic<::cuda::std::int32_t, ::cuda::std::thread_scope_block> __block_zeroes;
    __shared__ __fp_type __estimate;

    if (__group.thread_rank() == 0)
    {
      __block_sum.store(0);
      __block_zeroes.store(0);
    }
    __group.sync();

    __fp_type __thread_sum               = 0;
    ::cuda::std::int32_t __thread_zeroes = 0;
    for (int __i = __group.thread_rank(); __i < __sketch.size(); __i += __group.size())
    {
      const auto __reg = __sketch[__i];
      __thread_sum += __fp_type{1} / static_cast<__fp_type>(1ull << __reg);
      __thread_zeroes += __reg == 0;
    }

    // warp reduce Z and V
    const auto __warp = ::cooperative_groups::tiled_partition<32, ::cooperative_groups::thread_block>(__group);
    ::cooperative_groups::reduce_update_async(
      __warp, __block_sum, __thread_sum, ::cooperative_groups::plus<__fp_type>());
    ::cooperative_groups::reduce_update_async(
      __warp, __block_zeroes, __thread_zeroes, ::cooperative_groups::plus<::cuda::std::int32_t>());
    __group.sync();

    if (__group.thread_rank() == 0)
    {
      const auto __z = __block_sum.load(::cuda::std::memory_order_relaxed);
      const auto __v = __block_zeroes.load(::cuda::std::memory_order_relaxed);
      __estimate     = _Policy::finalize(__z, __v, __precision);
    }
    __group.sync();

    return __estimate;
  }

  //! @brief Compute the estimated distinct items count.
  //!
  //! @note This function synchronizes the given stream.
  //!
  //! @tparam _HostMemoryResource Host memory resource used for allocating the host buffer required to
  //! compute the final estimate by copying the sketch from device to host
  //!
  //! @param __host_mr Host memory resource used for copying the sketch
  //! @param __stream CUDA stream this operation is executed in
  //!
  //! @return Approximate distinct items count
  template <typename _HostMemoryResource>
  [[nodiscard]] _CCCL_HOST_API double __estimate(_HostMemoryResource __host_mr, ::cuda::stream_ref __stream) const
  {
    const auto __num_regs = __sketch.size();

    ::cuda::host_buffer<__register_type> __host_sketch_buf{__stream, __host_mr, __num_regs, ::cuda::no_init};

#if _CCCL_CTK_AT_LEAST(13, 0)
    ::cuda::copy_configuration __config{};
    __config.src_access_order = ::cuda::source_access_order::stream;

    ::cuda::copy_bytes(__stream, __sketch, __host_sketch_buf, __config);
#else // ^^^ _CCCL_CTK_AT_LEAST(13, 0) ^^^ / vvv _CCCL_CTK_BELOW(13, 0) vvv
    ::cuda::__driver::__memcpyAsync(
      __host_sketch_buf.data(), __sketch.data(), sizeof(__register_type) * __num_regs, __stream.get());
#endif // _CCCL_CTK_BELOW(13, 0)
    __stream.sync();

    __fp_type __sum               = 0;
    ::cuda::std::int32_t __zeroes = 0;

    // geometric mean computation + count registers with 0s
    for (const auto __reg : __host_sketch_buf)
    {
      __sum += __fp_type{1} / static_cast<__fp_type>(1ull << __reg);
      __zeroes += __reg == 0;
    }

    // dispatch to the policy's finalizer for bias correction, etc.
    return _Policy::finalize(__sum, __zeroes, __precision);
  }

  // #endif

  //! @brief Gets the hash function.
  //!
  //! @return The hash function, as exposed by the policy via `hash_function()`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto __hash_function() const
  {
    return __policy.hash_function();
  }

  //! @brief Gets the policy.
  //!
  //! @return The policy
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const _Policy& __policy_() const noexcept
  {
    return __policy;
  }

  //! @brief Gets the span of the sketch.
  //!
  //! @return The ::cuda::std::span of the sketch
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr ::cuda::std::span<::cuda::std::byte> __sketch_span() const noexcept
  {
    return ::cuda::std::span<::cuda::std::byte>(reinterpret_cast<::cuda::std::byte*>(__sketch.data()), __sketch_bytes());
  }

  //! @brief Gets the number of bytes required for the sketch storage.
  //!
  //! @return The number of bytes required for the sketch
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr ::cuda::std::size_t __sketch_bytes() const noexcept
  {
    return (1ull << __precision) * sizeof(__register_type);
  }

  //! @brief Gets the number of bytes required for the sketch storage.
  //!
  //! @param sketch_size_kb Upper bound sketch size in KB
  //!
  //! @return The number of bytes required for the sketch
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr ::cuda::std::size_t
  __sketch_bytes(::cuda::experimental::cuco::__sketch_size_kb_t __sketch_size_kb) noexcept
  {
    // minimum precision is 4 or 64 bytes
    return (::cuda::std::max) (static_cast<::cuda::std::size_t>(sizeof(__register_type) * (1ull << 4)),
                               ::cuda::std::bit_floor(static_cast<::cuda::std::size_t>(__sketch_size_kb * 1024)));
  }

  //! @brief Gets the number of bytes required for the sketch storage.
  //!
  //! @param __standard_deviation Upper bound standard deviation for approximation error
  //!
  //! @return The number of bytes required for the sketch
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr ::cuda::std::size_t
  sketch_bytes(::cuda::experimental::cuco::__standard_deviation_t __standard_deviation) noexcept
  {
    // implementation taken from
    // https://github.com/apache/spark/blob/6a27789ad7d59cd133653a49be0bb49729542abe/sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/util/HyperLogLogPlusPlusHelper.scala#L43

    const auto __precision_from_sd =
      static_cast<::cuda::std::int32_t>(::cuda::std::ceil(2.0 * ::cuda::std::log2(1.106 / __standard_deviation)));

    //  minimum precision is 4 or 64 bytes
    const auto __precision_ = (::cuda::std::max) (::cuda::std::int32_t{4}, __precision_from_sd);

    // inverse of this function (omitting the minimum precision constraint) is
    // standard_deviation = 1.106 / exp((__precision_ * log(2.0)) / 2.0)

    return sizeof(__register_type) * (1ull << __precision_);
  }

  //! @brief Gets the number of bytes required for the sketch storage.
  //!
  //! @param __precision HyperLogLog precision parameter
  //!
  //! @return The number of bytes required for the sketch
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr ::cuda::std::size_t
  sketch_bytes(::cuda::experimental::cuco::__precision_t __precision) noexcept
  {
    const auto __precision_value = static_cast<::cuda::std::int32_t>(__precision);

    return sizeof(__register_type) * (1ull << __precision_value);
  }

  //! @brief Gets the alignment required for the sketch storage.
  //!
  //! @return The required alignment
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr ::cuda::std::size_t __sketch_alignment() noexcept
  {
    return alignof(__register_type);
  }

private:
  //! @brief Atomically updates the register at position `i` with `max(reg[i], value)`.
  //!
  //! @param __i Register index
  //! @param __value New value
  _CCCL_DEVICE_API constexpr void __update_max(int __i, __register_type __value) noexcept
  {
    ::cuda::atomic_counter_ref<__register_type, _Scope>{__sketch[__i]}.fetch_max(__value);
  }

  //! @brief Try expanding the shmem partition for a given kernel beyond 48KB if necessary.
  //!
  //! @tparam _Kernel Type of kernel function
  //!
  //! @param __kernel The kernel function
  //! @param __shmem_bytes Number of requested dynamic shared memory bytes
  //! @param __stream CUDA stream this operation is executed in
  //!
  //! @returns True iff kernel configuration is successful
  template <typename _Kernel>
  [[nodiscard]] _CCCL_HOST_API constexpr bool
  __try_reserve_shmem(_Kernel __kernel, int __shmem_bytes, ::cuda::stream_ref __stream) const
  {
    const auto __max_shmem_bytes = ::cuda::device_attributes::max_shared_memory_per_block_optin(__stream.device());

    if (__shmem_bytes <= __max_shmem_bytes)
    {
      // Match cuda::launch's function attributes before querying occupancy. Function attributes
      // override kernel attributes, including values previously set for a smaller sketch.
      _CCCL_TRY_DRIVER_API(
        ::cuda::__driver::__functionSetAttributeNoThrow,
        "cuFuncSetAttribute failed",
        ::cuda::__get_cufunction_of(reinterpret_cast<const void*>(__kernel)),
        ::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        __shmem_bytes);
      return true;
    }
    else
    {
      return false;
    }
  }
};
} // namespace cuda::experimental::cuco

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDAX___CUCO_DETAIL_HYPERLOGLOG_IMPL_CUH
