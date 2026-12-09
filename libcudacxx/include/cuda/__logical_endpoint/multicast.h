//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___LOGICAL_ENDPOINT_MULTICAST_H
#define _CUDA___LOGICAL_ENDPOINT_MULTICAST_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK() && _CCCL_CTK_AT_LEAST(13, 3) && !_CCCL_CUDA_COMPILER(NVRTC)

#  include <cuda/__logical_endpoint/common.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/std/__utility/to_underlying.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

//! @brief Size-independent configuration for a multicast CUDA logical endpoint.
class multicast_logical_endpoint_spec
{
  ::cuda::std::uint32_t __num_devices_{};
  logical_endpoint_flag __flags_          = logical_endpoint_flag::none;
  logical_endpoint_ipc_handle_type __ipc_ = logical_endpoint_ipc_handle_type::fabric;

  [[nodiscard]] _CCCL_HOST_API ::CUlogicalEndpointProp __as_prop(::cuda::std::uint64_t __bytes) const
  {
    ::CUlogicalEndpointProp __prop{};
    __prop.type                 = ::CU_LOGICAL_ENDPOINT_TYPE_MULTICAST;
    __prop.multicast.numDevices = num_devices();
    __prop.size                 = __bytes;
    __prop.ipcHandleTypes       = ::cuda::std::to_underlying(ipc_handle_type());
    __prop.flags                = ::cuda::std::to_underlying(flags());
    return __prop;
  }

public:
  friend class multicast_logical_endpoint;

  //! @brief Creates a multicast endpoint specification.
  //!
  //! @param[in] __num_devices The number of CUDA devices that will be added to the endpoint.
  //! @param[in] __flags Logical endpoint creation flags.
  //! @param[in] __ipc The IPC handle type requested for this endpoint.
  _CCCL_HOST_API explicit multicast_logical_endpoint_spec(
    ::cuda::std::uint32_t __num_devices,
    logical_endpoint_flag __flags          = logical_endpoint_flag::none,
    logical_endpoint_ipc_handle_type __ipc = logical_endpoint_ipc_handle_type::fabric) noexcept
      : __num_devices_(__num_devices)
      , __flags_(__flags)
      , __ipc_(__ipc)
  {}

  //! @brief Returns the number of devices expected by the multicast endpoint.
  //!
  //! @return The endpoint device count.
  [[nodiscard]] _CCCL_HOST_API constexpr ::cuda::std::uint32_t num_devices() const noexcept
  {
    return __num_devices_;
  }

  //! @brief Returns the creation flags in this specification.
  //!
  //! @return The logical endpoint flags.
  [[nodiscard]] _CCCL_HOST_API constexpr logical_endpoint_flag flags() const noexcept
  {
    return __flags_;
  }

  //! @brief Returns the requested IPC handle type.
  //!
  //! @return The logical endpoint IPC handle type.
  [[nodiscard]] _CCCL_HOST_API constexpr logical_endpoint_ipc_handle_type ipc_handle_type() const noexcept
  {
    return __ipc_;
  }

  //! @brief Checks whether a device supports this multicast endpoint configuration.
  //!
  //! @param[in] __device Device used for support attribute checks.
  //! @return `true` if the requested configuration is supported by the device.
  [[nodiscard]] _CCCL_HOST_API bool is_supported(::cuda::device_ref __device) const
  {
    return ::cuda::__detail::__is_logical_endpoint_supported(
      __device, ::cuda::device_attributes::logical_endpoint_multicast_supported, ipc_handle_type(), flags());
  }

  //! @brief Queries CUDA driver limits for this endpoint configuration.
  //!
  //! @return The required bind alignment and maximum endpoint size.
  [[nodiscard]] _CCCL_HOST_API logical_endpoint_limits limits() const
  {
    const auto __prop = __as_prop(0);
    logical_endpoint_limits __limits{};
    _CCCL_TRY_DRIVER_API(
      ::cuda::__driver::__logicalEndpointGetLimitsNoThrow,
      "Failed to get logical endpoint limits",
      __limits.bind_alignment,
      __limits.max_size,
      &__prop);
    return __limits;
  }
};

//! @brief Non-owning reference to a multicast CUDA logical endpoint.
//!
//! This type is trivially copyable and can be passed to device code directly, including raw `<<<>>>` kernel launches.
//! Owning `multicast_logical_endpoint` objects are also valid kernel arguments when using `cuda::launch`, which
//! transforms them to this ref type before invoking the kernel.
//!
//! Construct a reference explicitly from a `cuda::logical_endpoint_id`.
//! @rst
//! .. include:: /libcudacxx/extended_api/logical_endpoint_operations.inc
//! @endrst
class multicast_logical_endpoint_ref
    : public ::cuda::__detail::__logical_endpoint_ref_base<::cuda::__detail::__logical_endpoint_type::__multicast>
{
  using __base = ::cuda::__detail::__logical_endpoint_ref_base<::cuda::__detail::__logical_endpoint_type::__multicast>;

public:
  using __base::__base;

  //! @brief Adds a CUDA device to the multicast logical endpoint.
  //!
  //! @param[in] __device The device to add to the endpoint.
  _CCCL_HOST_API void add_device(::cuda::device_ref __device) const
  {
    ::cuda::__driver::__logicalEndpointAddDevice(this->native_handle(), ::cuda::__driver::__deviceGet(__device.get()));
  }
};

//! @brief Move-only owning RAII wrapper for a multicast CUDA logical endpoint.
//!
//! This type owns endpoint creation/import and destruction. It can be passed as a kernel argument through
//! `cuda::launch`; CCCL launch argument transformation converts it to `multicast_logical_endpoint_ref`. Raw `<<<>>>`
//! launches do not perform that transformation, so they should pass `multicast_logical_endpoint_ref` explicitly.
//!
//! Use `add_device(device)` to add a device to the multicast endpoint.
//! @rst
//! .. include:: /libcudacxx/extended_api/logical_endpoint_operations.inc
//!
//! .. include:: /libcudacxx/extended_api/logical_endpoint_owner_operations.inc
//! @endrst
class multicast_logical_endpoint
    : public ::cuda::__detail::__logical_endpoint_owner_base<multicast_logical_endpoint_ref,
                                                             ::cuda::__detail::__logical_endpoint_type::__multicast>
{
  using __base =
    ::cuda::__detail::__logical_endpoint_owner_base<multicast_logical_endpoint_ref,
                                                    ::cuda::__detail::__logical_endpoint_type::__multicast>;

#  ifndef _CCCL_DOXYGEN_INVOKED
  friend _CCCL_HOST_API constexpr multicast_logical_endpoint_ref
  transform_launch_argument(::cuda::stream_ref, const multicast_logical_endpoint&) noexcept;
#  endif // !_CCCL_DOXYGEN_INVOKED

public:
  //! @brief Creates an empty logical endpoint owner.
  _CCCL_HOST_API multicast_logical_endpoint() noexcept {}

  multicast_logical_endpoint(multicast_logical_endpoint&&) noexcept            = default;
  multicast_logical_endpoint& operator=(multicast_logical_endpoint&&) noexcept = default;

  multicast_logical_endpoint(const multicast_logical_endpoint&)            = delete;
  multicast_logical_endpoint& operator=(const multicast_logical_endpoint&) = delete;

  //! @brief Reserves one ID and creates a multicast logical endpoint.
  //!
  //! @param[in] __spec The endpoint specification.
  //! @param[in] __bytes The endpoint size in bytes.
  _CCCL_HOST_API explicit multicast_logical_endpoint(const multicast_logical_endpoint_spec& __spec,
                                                     ::cuda::std::uint64_t __bytes)
      : multicast_logical_endpoint(logical_endpoint_id_range{1}, 0, __spec, __bytes)
  {}

  //! @brief Reserves one ID and imports a multicast logical endpoint.
  //!
  //! @param[in] __handle The exported logical endpoint fabric handle.
  _CCCL_HOST_API explicit multicast_logical_endpoint(const logical_endpoint_fabric_handle& __handle)
      : multicast_logical_endpoint(logical_endpoint_id_range{1}, 0, __handle)
  {}

  //! @brief Creates a multicast logical endpoint from a caller-managed ID.
  //!
  //! @param[in] __id The caller-managed logical endpoint ID.
  //! @param[in] __spec The endpoint specification.
  //! @param[in] __bytes The endpoint size in bytes.
  _CCCL_HOST_API multicast_logical_endpoint(
    logical_endpoint_id __id, const multicast_logical_endpoint_spec& __spec, ::cuda::std::uint64_t __bytes)
  {
    this->__create_endpoint(__id, __spec.__as_prop(__bytes));
  }

  //! @brief Imports a multicast logical endpoint into a caller-managed ID.
  //!
  //! @param[in] __id The caller-managed logical endpoint ID.
  //! @param[in] __handle The exported logical endpoint fabric handle.
  _CCCL_HOST_API multicast_logical_endpoint(logical_endpoint_id __id, const logical_endpoint_fabric_handle& __handle)
  {
    this->__import_endpoint(__id, __handle);
  }

  //! @brief Creates a multicast logical endpoint from an ID in a retained range.
  //!
  //! @param[in] __range The logical endpoint ID range to retain.
  //! @param[in] __index The ID index in the range.
  //! @param[in] __spec The endpoint specification.
  //! @param[in] __bytes The endpoint size in bytes.
  _CCCL_HOST_API multicast_logical_endpoint(
    const logical_endpoint_id_range& __range,
    ::cuda::std::uint32_t __index,
    const multicast_logical_endpoint_spec& __spec,
    ::cuda::std::uint64_t __bytes)
  {
    const auto __id = __range.at(__index);
    this->__create_endpoint(__id, __spec.__as_prop(__bytes));
    this->__retain_id_range(__range);
  }

  //! @brief Imports a multicast logical endpoint into an ID in a retained range.
  //!
  //! @param[in] __range The logical endpoint ID range to retain.
  //! @param[in] __index The ID index in the range.
  //! @param[in] __handle The exported logical endpoint fabric handle.
  _CCCL_HOST_API multicast_logical_endpoint(
    const logical_endpoint_id_range& __range,
    ::cuda::std::uint32_t __index,
    const logical_endpoint_fabric_handle& __handle)
  {
    const auto __id = __range.at(__index);
    this->__import_endpoint(__id, __handle);
    this->__retain_id_range(__range);
  }
};

//! @brief Converts a multicast logical endpoint owner to the ref passed to kernels by `cuda::launch`.
//!
//! @param[in] __endpoint The non-empty owning endpoint.
//! @return A non-owning multicast endpoint ref for the kernel argument list.
[[nodiscard]] _CCCL_HOST_API constexpr multicast_logical_endpoint_ref
transform_launch_argument(::cuda::stream_ref, const multicast_logical_endpoint& __endpoint) noexcept
{
  _CCCL_ASSERT(__endpoint.__is_engaged(), "Cannot pass an empty logical endpoint to a kernel");
  return multicast_logical_endpoint_ref{__endpoint.id()};
}

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK() && _CCCL_CTK_AT_LEAST(13, 3) && !_CCCL_CUDA_COMPILER(NVRTC)

#endif // _CUDA___LOGICAL_ENDPOINT_MULTICAST_H
