//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_OPEN_ADDRESSING_LAUNCH_CUH
#define _CUDAX___CUCO_DETAIL_OPEN_ADDRESSING_LAUNCH_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)

#  include <cub/device/device_for.cuh>
#  include <cub/util_namespace.cuh>

#  include <cuda/__algorithm/copy.h>
#  include <cuda/__container/buffer.h>
#  include <cuda/__driver/driver_api.h>
#  include <cuda/__hierarchy/level_dimensions.h>
#  include <cuda/__launch/configuration.h>
#  include <cuda/__launch/launch.h>
#  include <cuda/__runtime/api_wrapper.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__limits/numeric_limits.h>
#  include <cuda/std/array>
#  include <cuda/std/span>

#  include <cuda/experimental/__cuco/detail/open_addressing/kernels.cuh>
#  include <cuda/experimental/__cuco/detail/utility/cuda.cuh>

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco::__open_addressing
{
//! @brief Returns the launch configuration in which groups of `__cg_size` threads handle one element each.
//!
//! @param[in] __num Number of elements
//! @param[in] __cg_size Number of threads that handle one element
//!
//! @return The configuration, with blocks of `detail::__default_block_size` threads
[[nodiscard]] _CCCL_HOST_API inline auto __bulk_config(::cuda::std::size_t __num, int __cg_size) noexcept
{
  const auto __grid_size = detail::__grid_size(__num, __cg_size);
  _CCCL_ASSERT(__grid_size <= ::cuda::std::numeric_limits<unsigned>::max(),
               "the elements need more blocks than one kernel launch has");
  return ::cuda::make_config(
    ::cuda::grid_dims(static_cast<unsigned>(__grid_size)), ::cuda::block_dims<detail::__default_block_size>());
}

//! @brief Launches the kernel that inserts the elements whose stencil satisfies a predicate and counts them.
//!
//! @tparam _InputIt Device accessible random access input iterator
//! @tparam _StencilIt Device accessible random access stencil iterator
//! @tparam _Predicate Unary predicate callable
//! @tparam _Ref Device reference to the container
//!
//! @param[in] __stream CUDA stream used for insertion
//! @param[in] __first Beginning of the input sequence
//! @param[in] __num_keys Number of input elements, greater than 0
//! @param[in] __stencil Beginning of the stencil sequence
//! @param[in] __pred Predicate applied to the stencil
//! @param[in,out] __num_successes Device counter to which the number of successful insertions is added
//! @param[in] __container_ref Container in which to insert the input elements
//!
//! @throws cuda_error if the insert operation fails to launch
template <class _InputIt, class _StencilIt, class _Predicate, class _Ref>
_CCCL_HOST_API void __launch_insert_if(
  ::cuda::stream_ref __stream,
  _InputIt __first,
  ::cuda::std::size_t __num_keys,
  _StencilIt __stencil,
  _Predicate __pred,
  typename _Ref::size_type* __num_successes,
  _Ref __container_ref)
{
  using __kernel_type _CCCL_NODEBUG =
    void (*)(_InputIt, ::cuda::std::size_t, _StencilIt, _Predicate, typename _Ref::size_type*, _Ref);
  const __kernel_type __kernel = __open_addressing::__insert_if_n<_Ref::cg_size, detail::__default_block_size>;
  ::cuda::launch(
    __stream,
    __open_addressing::__bulk_config(__num_keys, _Ref::cg_size),
    __kernel,
    __first,
    __num_keys,
    __stencil,
    __pred,
    __num_successes,
    __container_ref);
}

//! @brief Launches the kernel that writes whether each key whose stencil satisfies a predicate is present.
//!
//! @tparam _InputIt Device accessible random access input iterator
//! @tparam _StencilIt Device accessible random access stencil iterator
//! @tparam _Predicate Unary predicate callable
//! @tparam _OutputIt Device accessible random access output iterator assignable from `bool`
//! @tparam _Ref Device reference to the container
//!
//! @param[in] __stream CUDA stream used for the lookup
//! @param[in] __first Beginning of the key sequence
//! @param[in] __num_keys Number of keys; if it is 0, nothing is launched
//! @param[in] __stencil Beginning of the stencil sequence
//! @param[in] __pred Predicate applied to the stencil
//! @param[out] __output_begin Beginning of the output sequence
//! @param[in] __container_ref Container in which to look the keys up
//!
//! @throws cuda_error if the query operation fails to launch
template <class _InputIt, class _StencilIt, class _Predicate, class _OutputIt, class _Ref>
_CCCL_HOST_API void __launch_contains_if(
  ::cuda::stream_ref __stream,
  _InputIt __first,
  ::cuda::std::size_t __num_keys,
  _StencilIt __stencil,
  _Predicate __pred,
  _OutputIt __output_begin,
  _Ref __container_ref)
{
  if (__num_keys == 0)
  {
    return;
  }

  if constexpr (_Ref::cg_size == 1)
  {
    __open_addressing::__contains_if_fn __op{__first, __stencil, __pred, __output_begin, __container_ref};
    _CCCL_TRY_RUNTIME_API(CUB_NS_QUALIFIER::DeviceFor::Bulk, "cuco: failed to query keys", __num_keys, __op, __stream);
  }
  else
  {
    const auto& __kernel = __open_addressing::
      __contains_if_n<_Ref::cg_size, detail::__default_block_size, _InputIt, _StencilIt, _Predicate, _OutputIt, _Ref>;
    ::cuda::launch(
      __stream,
      __open_addressing::__bulk_config(__num_keys, _Ref::cg_size),
      __kernel,
      __first,
      __num_keys,
      __stencil,
      __pred,
      __output_begin,
      __container_ref);
  }
}

//! @brief Launches the kernel that inserts every filled slot of a storage into another container.
//!
//! @tparam _StorageRef `__slot_storage_ref` type of the storage to read
//! @tparam _Ref Device reference to the container
//! @tparam _Predicate Unary predicate callable on a slot
//!
//! @param[in] __stream CUDA stream used for this operation
//! @param[in] __old_storage Slots to read, at least one
//! @param[in] __container_ref Container in which to insert the filled slots
//! @param[in] __is_filled Predicate that returns whether a slot is filled
//!
//! @throws cuda_error if the operation fails to launch
template <class _StorageRef, class _Ref, class _Predicate>
_CCCL_HOST_API void
__launch_rehash(::cuda::stream_ref __stream, _StorageRef __old_storage, _Ref __container_ref, _Predicate __is_filled)
{
  const auto& __kernel = __open_addressing::__rehash<detail::__default_block_size, _StorageRef, _Ref, _Predicate>;
  ::cuda::launch(
    __stream,
    __open_addressing::__bulk_config(__old_storage.capacity(), 1),
    __kernel,
    __old_storage,
    __container_ref,
    __is_filled);
}

//! @brief Copies device counters to the host as they are after all work queued on the stream.
//!
//! @note This function synchronizes the given stream.
//!
//! @tparam _NumCounters Number of counters
//!
//! @param[in] __counters Device buffer of `_NumCounters` counters
//! @param[in] __stream CUDA stream used for the copy
//!
//! @return The values of the counters
//!
//! @throws cuda_error if the copy or the synchronization fails
template <::cuda::std::size_t _NumCounters>
[[nodiscard]] _CCCL_HOST_API ::cuda::std::array<::cuda::std::size_t, _NumCounters>
__read_counters(const ::cuda::device_buffer<::cuda::std::size_t>& __counters, ::cuda::stream_ref __stream)
{
  ::cuda::std::array<::cuda::std::size_t, _NumCounters> __result{};

#  if _CCCL_CTK_AT_LEAST(13, 0)
  ::cuda::copy_configuration __config{};
  __config.src_access_order = ::cuda::source_access_order::stream;
  ::cuda::copy_bytes(__stream, __counters, ::cuda::std::span<::cuda::std::size_t>{__result}, __config);
#  else // ^^^ _CCCL_CTK_AT_LEAST(13, 0) ^^^ / vvv _CCCL_CTK_BELOW(13, 0) vvv
  ::cuda::__driver::__memcpyAsync(__result.data(), __counters.data(), sizeof(__result), __stream.get());
#  endif // _CCCL_CTK_BELOW(13, 0)
  __stream.sync();
  return __result;
}
} // namespace cuda::experimental::cuco::__open_addressing

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)
#endif // _CUDAX___CUCO_DETAIL_OPEN_ADDRESSING_LAUNCH_CUH
