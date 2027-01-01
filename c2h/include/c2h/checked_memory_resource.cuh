// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/std/detail/__config>

#include <cuda/__memory_resource/memory_resource_base.h>
#include <cuda/__memory_resource/properties.h>
#include <cuda/__memory_resource/resource.h>
#include <cuda/__numeric/overflow_cast.h>
#include <cuda/__runtime/api_wrapper.h>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__memory/uninitialized_algorithms.h>
#include <cuda/std/__utility/as_const.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/initializer_list>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>

#include <c2h/catch2_test_macros.h>
#include <c2h/detail/checked_memory.cuh>
#include <c2h/detail/current_device.cuh>

namespace c2h
{
//! @brief Device memory resource that rejects allocations when insufficient device memory is available.
//!
//! @pre The resource's device must be the current C2H test device when memory is allocated or deallocated.
class checked_device_memory_resource : public ::cuda::mr::memory_resource_base<checked_device_memory_resource>
{
public:
  _CCCL_HOST_API constexpr explicit checked_device_memory_resource(int device = 0) noexcept
      : m_device(device)
  {}

  _CCCL_HOST_API constexpr explicit checked_device_memory_resource(::cuda::device_ref device) noexcept
      : m_device(device.get())
  {}

  [[nodiscard]] _CCCL_HOST_API void*
  allocate_sync(std::size_t bytes, std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment) const
  {
    return ::c2h::detail::checked_device_allocate(m_device, bytes, alignment);
  }

  _CCCL_HOST_API void deallocate_sync(
    void* ptr,
    [[maybe_unused]] std::size_t bytes,
    [[maybe_unused]] std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment) const noexcept
  {
    ::c2h::detail::checked_device_deallocate(m_device, ptr);
  }

  _CCCL_HOST_API friend constexpr void
  get_property(checked_device_memory_resource const&, ::cuda::mr::device_accessible) noexcept
  {}

  [[nodiscard]] _CCCL_HOST_API friend constexpr bool
  operator==(checked_device_memory_resource lhs, checked_device_memory_resource rhs) noexcept
  {
    return lhs.m_device == rhs.m_device;
  }

#if _CCCL_STD_VER <= 2017
  [[nodiscard]] _CCCL_HOST_API friend constexpr bool
  operator!=(checked_device_memory_resource lhs, checked_device_memory_resource rhs) noexcept
  {
    return !(lhs == rhs);
  }
#endif // _CCCL_STD_VER <= 2017

  using default_queries = ::cuda::mr::properties_list<::cuda::mr::device_accessible>;

private:
  int m_device = 0;
};

static_assert(::cuda::mr::synchronous_resource_with<checked_device_memory_resource, ::cuda::mr::device_accessible>);

//! @brief Creates a device buffer backed by the checked C2H memory resource.
//!
//! @note For streams whose device cannot be queried, including the legacy default stream, this overload supports
//! allocation with @c cuda::no_init. Use the initializer-list overload below to create an initialized buffer.
//! @pre @p device must refer to the current C2H test device.
//! @pre @p stream must be valid for @p device.
template <typename T, typename... Args>
[[nodiscard]] _CCCL_HOST_API ::cuda::device_buffer<T>
make_device_buffer(::cuda::stream_ref stream, ::cuda::device_ref device, Args&&... args)
{
  ::c2h::detail::assert_current_device(device.get());
  return ::cuda::make_buffer<T>(stream, checked_device_memory_resource{device}, ::cuda::std::forward<Args>(args)...);
}

//! @brief Creates an initialized device buffer backed by the checked C2H memory resource.
//!
//! @note This overload supports streams whose device cannot be queried, including the legacy default stream.
//! @pre @p device must refer to the current C2H test device.
//! @pre @p stream must be valid for @p device. The legacy default stream is supported.
template <typename T>
[[nodiscard]] _CCCL_HOST_API ::cuda::device_buffer<T>
make_device_buffer(::cuda::stream_ref stream, ::cuda::device_ref device, ::cuda::std::initializer_list<T> values)
{
  ::c2h::detail::assert_current_device(device.get());

  if (stream.get() == ::cudaStream_t{})
  {
    // cuda::make_buffer(..., values) queries the stream's context before copying. CTK 12 cannot query a context from
    // the legacy default stream, so allocate first and initialize through the CUDA Runtime API using the current
    // device.
    auto result =
      ::cuda::make_buffer<T>(stream, checked_device_memory_resource{device}, values.size(), ::cuda::no_init);
    if (values.size() != 0)
    {
      _CCCL_TRY_RUNTIME_API(
        ::cudaMemcpy,
        "Failed to initialize a device buffer on the legacy default stream",
        result.data(),
        values.begin(),
        values.size() * sizeof(T),
        ::cudaMemcpyHostToDevice);
    }
    return result;
  }

  auto result = ::cuda::make_buffer<T>(stream, checked_device_memory_resource{device}, values);
  // The copy performed by cuda::make_buffer is asynchronous. Complete it before the initializer-list backing storage
  // can expire at the end of the caller's full expression.
  stream.sync();
  return result;
}

//! @brief Creates a device buffer backed by the checked C2H memory resource associated with @p stream.
//!
//! @pre Querying the device of @p stream must succeed and return the current C2H test device.
template <typename T, typename... Args>
[[nodiscard]] _CCCL_HOST_API ::cuda::device_buffer<T> make_device_buffer(::cuda::stream_ref stream, Args&&... args)
{
  return ::c2h::make_device_buffer<T>(stream, stream.device(), ::cuda::std::forward<Args>(args)...);
}

//! @brief Creates an initialized device buffer backed by the checked C2H memory resource associated with @p stream.
//!
//! @pre Querying the device of @p stream must succeed and return the current C2H test device.
template <typename T>
[[nodiscard]] _CCCL_HOST_API ::cuda::device_buffer<T>
make_device_buffer(::cuda::stream_ref stream, ::cuda::std::initializer_list<T> values)
{
  return ::c2h::make_device_buffer<T>(stream, stream.device(), values);
}

//! @brief Host memory resource that rejects allocations when insufficient integrated-device memory is available.
//!
//! @pre The resource's device must be the current C2H test device when memory is allocated.
class checked_host_buffer_memory_resource : public ::cuda::mr::memory_resource_base<checked_host_buffer_memory_resource>
{
public:
  _CCCL_HOST_API constexpr explicit checked_host_buffer_memory_resource(int device = 0) noexcept
      : m_device(device)
  {}

  _CCCL_HOST_API constexpr explicit checked_host_buffer_memory_resource(::cuda::device_ref device) noexcept
      : m_device(device.get())
  {}

  [[nodiscard]] _CCCL_HOST_API void*
  allocate_sync(std::size_t bytes, std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment) const
  {
    return ::c2h::detail::checked_host_allocate(m_device, bytes, alignment);
  }

  _CCCL_HOST_API void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept
  {
    ::c2h::detail::checked_host_deallocate(ptr, bytes, alignment);
  }

  _CCCL_HOST_API friend constexpr void
  get_property(checked_host_buffer_memory_resource const&, ::cuda::mr::host_accessible) noexcept
  {}

  [[nodiscard]] _CCCL_HOST_API friend constexpr bool
  operator==(checked_host_buffer_memory_resource lhs, checked_host_buffer_memory_resource rhs) noexcept
  {
    return lhs.m_device == rhs.m_device;
  }

#if _CCCL_STD_VER <= 2017
  [[nodiscard]] _CCCL_HOST_API friend constexpr bool
  operator!=(checked_host_buffer_memory_resource lhs, checked_host_buffer_memory_resource rhs) noexcept
  {
    return !(lhs == rhs);
  }
#endif // _CCCL_STD_VER <= 2017

  using default_queries = ::cuda::mr::properties_list<::cuda::mr::host_accessible>;

private:
  int m_device = 0;
};

static_assert(::cuda::mr::synchronous_resource_with<checked_host_buffer_memory_resource, ::cuda::mr::host_accessible>);

//! @brief Creates a host buffer backed by the checked C2H memory resource.
//!
//! @note For streams whose device cannot be queried, including the legacy default stream, this overload supports
//! allocation with @c cuda::no_init. Use the initializer-list overload below to create an initialized buffer.
//! @pre @p device must refer to the current C2H test device.
//! @pre @p stream must be valid for @p device.
template <typename T, typename... Args>
[[nodiscard]] _CCCL_HOST_API ::cuda::host_buffer<T>
make_host_buffer(::cuda::stream_ref stream, ::cuda::device_ref device, Args&&... args)
{
  ::c2h::detail::assert_current_device(device.get());
  return ::cuda::make_buffer<T>(
    stream, checked_host_buffer_memory_resource{device}, ::cuda::std::forward<Args>(args)...);
}

//! @brief Copies a mutable buffer into a host buffer backed by the checked C2H memory resource.
//!
//! @pre @p device must refer to the current C2H test device.
//! @pre @p stream must be valid for @p device.
template <typename T, typename FirstProperty, typename... Properties>
[[nodiscard]] _CCCL_HOST_API ::cuda::host_buffer<T> make_host_buffer(
  ::cuda::stream_ref stream, ::cuda::device_ref device, ::cuda::buffer<T, FirstProperty, Properties...>& source)
{
  // Clang 21 CUDA/C++20 can select an incompatible range overload after a host/device iterator-concept query.
  // Copy through the const-buffer overload without making the caller's buffer immutable.
  return ::c2h::make_host_buffer<T>(stream, device, ::cuda::std::as_const(source));
}

//! @brief Creates an initialized host buffer backed by the checked C2H memory resource.
//!
//! @note This overload supports streams whose device cannot be queried, including the legacy default stream.
//! @pre @p device must refer to the current C2H test device.
//! @pre @p stream must be valid for @p device. The legacy default stream is supported.
template <typename T>
[[nodiscard]] _CCCL_HOST_API ::cuda::host_buffer<T>
make_host_buffer(::cuda::stream_ref stream, ::cuda::device_ref device, ::cuda::std::initializer_list<T> values)
{
  ::c2h::detail::assert_current_device(device.get());

  auto result =
    ::cuda::make_buffer<T>(stream, checked_host_buffer_memory_resource{device}, values.size(), ::cuda::no_init);
  ::cuda::std::uninitialized_copy(values.begin(), values.end(), result.begin());
  return result;
}

// Fills the checked host buffer on the calling thread so its data is ready for immediate use.
//
// Note: This overload supports streams whose device cannot be queried, including the legacy default stream.
// Requires: device must refer to the current C2H test device.
// Requires: stream must be valid for device. The legacy default stream is supported.
_CCCL_TEMPLATE(typename T = void,
               typename Count,
               typename Value   = T,
               typename Element = ::cuda::std::conditional_t<::cuda::std::is_void_v<T>, ::cuda::std::decay_t<Value>, T>)
_CCCL_REQUIRES(::cuda::std::is_integral_v<Count> _CCCL_AND ::cuda::std::is_convertible_v<Value&&, const Element&>
                 _CCCL_AND(!::cuda::std::is_same_v<::cuda::std::decay_t<Value>, ::cuda::no_init_t>))
[[nodiscard]] auto make_host_buffer(cuda::stream_ref stream, cuda::device_ref device, Count num_items, Value&& value)
{
  if constexpr (::cuda::std::is_signed_v<Count>)
  {
    REQUIRE(num_items >= 0);
  }
  const Element& fill_value       = ::cuda::std::forward<Value>(value);
  const auto normalized_num_items = +num_items; // operator+ normalizes values from short integral types to int
  const auto cast_result          = cuda::overflow_cast<std::size_t>(normalized_num_items);
  REQUIRE(!cast_result.overflow);
  const auto n_elems = cast_result.value;
  auto result        = ::c2h::make_host_buffer<Element>(stream, device, n_elems, cuda::no_init);
  ::cuda::std::uninitialized_fill_n(result.begin(), n_elems, fill_value);

  return result;
}

//! @brief Creates a host buffer backed by the checked C2H memory resource associated with @p stream.
//!
//! @pre Querying the device of @p stream must succeed and return the current C2H test device.
template <typename T, typename... Args>
[[nodiscard]] _CCCL_HOST_API ::cuda::host_buffer<T> make_host_buffer(::cuda::stream_ref stream, Args&&... args)
{
  return ::c2h::make_host_buffer<T>(stream, stream.device(), ::cuda::std::forward<Args>(args)...);
}

//! @brief Creates an initialized host buffer backed by the checked C2H memory resource associated with @p stream.
//!
//! @pre Querying the device of @p stream must succeed and return the current C2H test device.
template <typename T>
[[nodiscard]] _CCCL_HOST_API ::cuda::host_buffer<T>
make_host_buffer(::cuda::stream_ref stream, ::cuda::std::initializer_list<T> values)
{
  return ::c2h::make_host_buffer<T>(stream, stream.device(), values);
}
} // namespace c2h
