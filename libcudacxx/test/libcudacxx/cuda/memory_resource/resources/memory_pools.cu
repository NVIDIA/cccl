//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__device/all_devices.h>
#include <cuda/__device/attributes.h>
#include <cuda/__runtime/api_wrapper.h>
#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <cstring>
#include <stdexcept>

#include <testing.cuh>

#include "pool_availability.cuh"

#if _CCCL_CTK_AT_LEAST(13, 0) && !_CCCL_OS(WINDOWS)
#  define TEST_TYPES cuda::managed_memory_pool, cuda::device_memory_pool, cuda::pinned_memory_pool
#elif _CCCL_CTK_AT_LEAST(12, 9)
#  define TEST_TYPES cuda::device_memory_pool, cuda::pinned_memory_pool
#else // ^^^ _CCCL_CTK_AT_LEAST(12, 9) ^^^ / vvv _CCCL_CTK_BELOW(12, 9)
#  define TEST_TYPES cuda::device_memory_pool
#endif // ^^^ _CCCL_CTK_BELOW(12, 9) ^^^

// check if pinned and managed pools are supported

template <typename PoolType>
void pool_static_asserts()
{
  static_assert(!cuda::std::is_trivial_v<PoolType>);
  static_assert(!cuda::std::is_trivially_default_constructible_v<PoolType>);
  static_assert(!cuda::std::is_copy_constructible_v<PoolType>);
  static_assert(!cuda::std::is_move_constructible_v<PoolType>);
  static_assert(!cuda::std::is_copy_assignable_v<PoolType>);
  static_assert(!cuda::std::is_move_assignable_v<PoolType>);
  static_assert(!cuda::std::is_trivially_destructible_v<PoolType>);
  static_assert(!cuda::std::is_empty_v<PoolType>);
}

#if _CCCL_CTK_AT_LEAST(13, 0)
template void pool_static_asserts<cuda::managed_memory_pool>();
#endif // _CCCL_CTK_AT_LEAST(13, 0)
#if _CCCL_CTK_AT_LEAST(12, 9)
template void pool_static_asserts<cuda::pinned_memory_pool>();
#endif // _CCCL_CTK_AT_LEAST(12, 9)
template void pool_static_asserts<cuda::device_memory_pool>();

#if _CCCL_CTK_AT_LEAST(13, 0)
static_assert(cuda::std::is_default_constructible_v<cuda::managed_memory_pool>);
static_assert(cuda::std::is_default_constructible_v<cuda::pinned_memory_pool>);
#endif // _CCCL_CTK_AT_LEAST(13, 0)
static_assert(!cuda::std::is_default_constructible_v<cuda::device_memory_pool>);

#if _CCCL_CTK_AT_LEAST(13, 3)
static_assert(cuda::std::is_same_v<cuda::memory_pool_attributes::allocation_type_t::type, cudaMemAllocationType>);
static_assert(
  cuda::std::is_same_v<cuda::memory_pool_attributes::export_handle_types_t::type, cudaMemAllocationHandleType>);
static_assert(cuda::std::is_same_v<cuda::memory_pool_attributes::location_id_t::type, int>);
static_assert(cuda::std::is_same_v<cuda::memory_pool_attributes::location_type_t::type, cudaMemLocationType>);
static_assert(cuda::std::is_same_v<cuda::memory_pool_attributes::location_t::type, cuda::memory_location>);
static_assert(cuda::std::is_same_v<cuda::memory_pool_attributes::max_pool_size_t::type, size_t>);
static_assert(cuda::std::is_same_v<cuda::memory_pool_attributes::hw_decompress_enabled_t::type, bool>);
#endif // _CCCL_CTK_AT_LEAST(13, 3)

template <typename PoolType>
PoolType construct_pool(cuda::memory_pool_properties props = {})
{
  if constexpr (cuda::std::is_same_v<PoolType, cuda::device_memory_pool>)
  {
    return cuda::device_memory_pool(0, props);
  }
#if _CCCL_CTK_AT_LEAST(12, 9)
  else if constexpr (cuda::std::is_same_v<PoolType, cuda::pinned_memory_pool>)
  {
    return cuda::pinned_memory_pool(0, props);
  }
#endif // _CCCL_CTK_AT_LEAST(12, 9)
#if _CCCL_CTK_AT_LEAST(13, 0)
  else if constexpr (cuda::std::is_same_v<PoolType, cuda::managed_memory_pool>)
  {
    return cuda::managed_memory_pool(props);
  }
#endif // _CCCL_CTK_AT_LEAST(13, 0)
}

static bool ensure_release_threshold(::cudaMemPool_t pool, const size_t expected_threshold)
{
  size_t release_threshold = expected_threshold + 1337; // use something different than the expected threshold
  _CCCL_TRY_RUNTIME_API(
    ::cudaMemPoolGetAttribute,
    "Failed to call cudaMemPoolGetAttribute",
    pool,
    ::cudaMemPoolAttrReleaseThreshold,
    &release_threshold);
  return release_threshold == expected_threshold;
}

static bool ensure_disable_reuse(::cudaMemPool_t pool)
{
  int disable_reuse = 0;
  _CCCL_TRY_RUNTIME_API(
    ::cudaMemPoolGetAttribute,
    "Failed to call cudaMemPoolGetAttribute",
    pool,
    ::cudaMemPoolReuseAllowOpportunistic,
    &disable_reuse);

  return disable_reuse != 0;
}

static bool ensure_export_handle(::cudaMemPool_t pool, const ::cudaMemAllocationHandleType allocation_handle)
{
  size_t handle              = 0;
  const ::cudaError_t status = ::cudaMemPoolExportToShareableHandle(&handle, pool, allocation_handle, 0);
  static_cast<void>(::cudaGetLastError()); // Clear CUDA error state

  // If no export was defined we need to query cudaErrorInvalidValue
  return allocation_handle == ::cudaMemHandleTypeNone ? status == ::cudaErrorInvalidValue : status == ::cudaSuccess;
}

#if _CCCL_CTK_AT_LEAST(13, 3)
template <typename PoolType>
static void
check_creation_attributes(const PoolType& pool, const cuda::memory_pool_properties props, const int current_device)
{
  auto expected_allocation_type = ::cudaMemAllocationTypePinned;
  auto expected_location_type   = ::cudaMemLocationTypeDevice;
  auto expected_location_id     = current_device;

#  if _CCCL_CTK_AT_LEAST(12, 9)
  if constexpr (cuda::std::is_same_v<PoolType, cuda::pinned_memory_pool>)
  {
    expected_location_type = ::cudaMemLocationTypeHostNuma;
    expected_location_id   = 0;
  }
#  endif // _CCCL_CTK_AT_LEAST(12, 9)
#  if _CCCL_CTK_AT_LEAST(13, 0)
  if constexpr (cuda::std::is_same_v<PoolType, cuda::managed_memory_pool>)
  {
    expected_allocation_type = ::cudaMemAllocationTypeManaged;
    expected_location_type   = ::cudaMemLocationTypeNone;
    expected_location_id     = 0;
  }
#  endif // _CCCL_CTK_AT_LEAST(13, 0)

  REQUIRE(pool.attribute(cuda::memory_pool_attributes::allocation_type) == expected_allocation_type);
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::export_handle_types) == props.allocation_handle_type);
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::location_id) == expected_location_id);
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::location_type) == expected_location_type);
  const auto location = pool.attribute(cuda::memory_pool_attributes::location);
  REQUIRE(location.id == expected_location_id);
  REQUIRE(location.type == expected_location_type);
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::max_pool_size) >= props.max_pool_size);
  REQUIRE(!pool.attribute(cuda::memory_pool_attributes::hw_decompress_enabled));
}

#  if _CCCL_HAS_EXCEPTIONS()
template <typename PoolType, typename Attr>
static void check_creation_attribute_is_read_only(PoolType& pool, const Attr attr)
{
  const auto value = pool.attribute(attr);
  try
  {
    pool.set_attribute(attr, value);
    CHECK(false);
  }
  catch (const ::std::invalid_argument& err)
  {
    CHECK(strcmp(err.what(), "This attribute can't be set") == 0);
  }
  catch (...)
  {
    CHECK(false);
  }
}

template <typename PoolType>
static void check_creation_attributes_are_read_only(PoolType& pool)
{
  check_creation_attribute_is_read_only(pool, cuda::memory_pool_attributes::allocation_type);
  check_creation_attribute_is_read_only(pool, cuda::memory_pool_attributes::export_handle_types);
  check_creation_attribute_is_read_only(pool, cuda::memory_pool_attributes::location_id);
  check_creation_attribute_is_read_only(pool, cuda::memory_pool_attributes::location_type);
  check_creation_attribute_is_read_only(pool, cuda::memory_pool_attributes::location);
  check_creation_attribute_is_read_only(pool, cuda::memory_pool_attributes::max_pool_size);
  check_creation_attribute_is_read_only(pool, cuda::memory_pool_attributes::hw_decompress_enabled);
}
#  endif // _CCCL_HAS_EXCEPTIONS()
#endif // _CCCL_CTK_AT_LEAST(13, 3)

C2H_CCCLRT_TEST_LIST("device_memory_pool construction", "[memory_resource]", TEST_TYPES)
{
  using memory_pool = TestType;
  test::skip_if_unsupported_memory_pool<memory_pool>();

  int current_device{};
  {
    _CCCL_TRY_RUNTIME_API(::cudaGetDevice, "Failed to query current device with with cudaGetDevice.", &current_device);
  }

  int driver_version = 0;
  {
    _CCCL_TRY_RUNTIME_API(::cudaDriverGetVersion, "Failed to call cudaDriverGetVersion", &driver_version);
  }

  ::cudaMemPool_t current_default_pool{};
  {
    _CCCL_TRY_RUNTIME_API(
      ::cudaDeviceGetDefaultMemPool,
      "Failed to call cudaDeviceGetDefaultMemPool",
      &current_default_pool,
      current_device);
  }

  SECTION("Construct from device id")
  {
    const memory_pool from_device = construct_pool<memory_pool>();

    ::cudaMemPool_t get = from_device.get();
    CHECK(get != current_default_pool);

    // Ensure we use the right release threshold
    CHECK(ensure_release_threshold(get, cuda::std::numeric_limits<size_t>::max()));

    // Ensure that we disable reuse with unsupported drivers
    CHECK(ensure_disable_reuse(get));

    // Ensure that we disable export
    CHECK(ensure_export_handle(get, ::cudaMemHandleTypeNone));

#if _CCCL_CTK_AT_LEAST(13, 3)
    cuda::memory_pool_properties expected_props{};
    check_creation_attributes(from_device, expected_props, current_device);
#endif // _CCCL_CTK_AT_LEAST(13, 3)
  }

  SECTION("Construct with empty properties")
  {
    const cuda::memory_pool_properties props{};
    const memory_pool from_defaulted_properties = construct_pool<memory_pool>(props);

    ::cudaMemPool_t get = from_defaulted_properties.get();
    CHECK(get != current_default_pool);

    // Ensure we use the right release threshold
    CHECK(ensure_release_threshold(get, cuda::std::numeric_limits<size_t>::max()));

    // Ensure that we disable reuse with unsupported drivers
    CHECK(ensure_disable_reuse(get));

    // Ensure that we disable export
    CHECK(ensure_export_handle(get, ::cudaMemHandleTypeNone));

#if _CCCL_CTK_AT_LEAST(13, 3)
    check_creation_attributes(from_defaulted_properties, props, current_device);
#endif // _CCCL_CTK_AT_LEAST(13, 3)
  }

  SECTION("Construct with initial pool size")
  {
    const cuda::memory_pool_properties props = {20, 42};
    const memory_pool with_threshold         = construct_pool<memory_pool>(props);

    ::cudaMemPool_t get = with_threshold.get();
    CHECK(get != current_default_pool);

    // Ensure we use the right release threshold
    CHECK(ensure_release_threshold(get, props.release_threshold));

    // Ensure that we disable reuse
    CHECK(ensure_disable_reuse(get));

    // Ensure that we disable export
    CHECK(ensure_export_handle(get, ::cudaMemHandleTypeNone));

#if _CCCL_CTK_AT_LEAST(13, 3)
    check_creation_attributes(with_threshold, props, current_device);
#endif // _CCCL_CTK_AT_LEAST(13, 3)
  }

  SECTION("Take ownership of native handle")
  {
    ::cudaMemPoolProps pool_properties{};
    pool_properties.handleTypes = ::cudaMemAllocationHandleType(cudaMemAllocationHandleType::cudaMemHandleTypeNone);
    if (cuda::std::is_same_v<memory_pool, cuda::device_memory_pool>)
    {
      pool_properties.allocType     = ::cudaMemAllocationTypePinned;
      pool_properties.location.type = ::cudaMemLocationTypeDevice;
      pool_properties.location.id   = current_device;
    }
#if _CCCL_CTK_AT_LEAST(12, 9)
    else if (cuda::std::is_same_v<memory_pool, cuda::pinned_memory_pool>)
    {
      pool_properties.allocType     = ::cudaMemAllocationTypePinned;
      pool_properties.location.type = cudaMemLocationTypeHostNuma;
      pool_properties.location.id   = 0;
    }
#  if _CCCL_CTK_AT_LEAST(13, 0)
    else if (cuda::std::is_same_v<memory_pool, cuda::managed_memory_pool>)
    {
      pool_properties.allocType     = ::cudaMemAllocationTypeManaged;
      pool_properties.location.type = cudaMemLocationTypeNone;
      pool_properties.location.id   = 0;
    }
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
#endif // _CCCL_CTK_AT_LEAST(12, 9)
    else
    {
      REQUIRE(false);
    }
    ::cudaMemPool_t new_pool{};
    _CCCL_TRY_RUNTIME_API(::cudaMemPoolCreate, "Failed to call cudaMemPoolCreate", &new_pool, &pool_properties);

    const memory_pool from_handle = memory_pool::from_native_handle(new_pool);
    CHECK(from_handle.get() == new_pool);
  }
}

C2H_CCCLRT_TEST_LIST("base_memory_pool construction", "[memory_resource]", TEST_TYPES)
{
  using memory_pool = TestType;
  test::skip_if_unsupported_memory_pool<memory_pool>();

  const int current_device = 0;
  const cuda::__ensure_current_context guard{cuda::device_ref{current_device}};

  int driver_version = 0;
  {
    _CCCL_TRY_RUNTIME_API(::cudaDriverGetVersion, "Failed to call cudaDriverGetVersion", &driver_version);
  }

  ::cudaMemPool_t current_default_pool{};
  {
    _CCCL_TRY_RUNTIME_API(
      ::cudaDeviceGetDefaultMemPool,
      "Failed to call cudaDeviceGetDefaultMemPool",
      &current_default_pool,
      current_device);
  }

  SECTION("Construct with max pool size")
  {
    cuda::memory_pool_properties props{};
    props.max_pool_size = 1 << 20; // 1MB

#if _CCCL_CTK_AT_LEAST(12, 2)
#  if _CCCL_CTK_AT_LEAST(13, 0)
    if constexpr (cuda::std::is_same_v<memory_pool, cuda::managed_memory_pool>)
    {
      CHECK_THROWS_AS(construct_pool<memory_pool>(props), std::invalid_argument);
    }
    else
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
    {
      const memory_pool with_max_pool_size = construct_pool<memory_pool>(props);

      ::cudaMemPool_t get = with_max_pool_size.get();
      CHECK(get != current_default_pool);

      // Ensure we use the right release threshold
      CHECK(ensure_release_threshold(get, cuda::std::numeric_limits<size_t>::max()));

      // Ensure that we disable reuse with unsupported drivers
      CHECK(ensure_disable_reuse(get));

      // Ensure that we disable export
      CHECK(ensure_export_handle(get, ::cudaMemHandleTypeNone));

#  if _CCCL_CTK_AT_LEAST(13, 3)
      check_creation_attributes(with_max_pool_size, props, current_device);
#  endif // _CCCL_CTK_AT_LEAST(13, 3)

      void* ptr{nullptr};

      ::cudaStream_t stream{nullptr};
      // make an allocation smaller than the max pool size
      _CCCL_TRY_RUNTIME_API(
        ::cudaMallocAsync,
        "Failed to allocate with pool passed to cuda::device_memory_pool_ref",
        &ptr,
        42,
        current_default_pool,
        stream);
      CHECK(ptr != nullptr);

      _CCCL_ASSERT_RUNTIME_API(
        ::cudaFreeAsync, "Failed to deallocate with pool passed to cuda::device_memory_pool_ref", ptr, stream);
      // make an allocation larger than the max pool size
      // NOTE: currently cuda driver rounds up max size to 32MB. So we need to allocate 32MB + 1 byte.
      const cudaError_t status = ::cudaMallocAsync(&ptr, 33 << 20, get, stream);
      CHECK(status == cudaErrorMemoryAllocation);
      CHECK(ptr == nullptr);
    }
#else
    // max_pool_size is not supported on this CUDA driver version
    CHECK_THROWS_AS(construct_pool<memory_pool>(props), std::invalid_argument);
#endif // _CCCL_CTK_AT_LEAST(12, 2)
  }

  SECTION("Construct with max pool size < initial pool size")
  {
    cuda::memory_pool_properties props{};
    props.max_pool_size     = 1 << 20; // 1MB
    props.initial_pool_size = 10 << 20; // 10MB
    // this should fail in any driver version (12.2< this will fail because max pool size is set)
    CHECK_THROWS_AS(construct_pool<memory_pool>(props), std::invalid_argument);
  }
}

C2H_CCCLRT_TEST_LIST("device_memory_pool comparison", "[memory_resource]", TEST_TYPES)
{
  using memory_pool = TestType;
  test::skip_if_unsupported_memory_pool<memory_pool>();

  int current_device{};
  {
    _CCCL_TRY_RUNTIME_API(::cudaGetDevice, "Failed to query current device with with cudaGetDevice.", &current_device);
  }

  int driver_version = 0;
  {
    _CCCL_TRY_RUNTIME_API(::cudaDriverGetVersion, "Failed to call cudaDriverGetVersion", &driver_version);
  }

  ::cudaMemPool_t current_default_pool{};
  {
    _CCCL_TRY_RUNTIME_API(
      ::cudaDeviceGetDefaultMemPool,
      "Failed to call cudaDeviceGetDefaultMemPool",
      &current_default_pool,
      current_device);
  }

  const memory_pool first = construct_pool<memory_pool>();
  { // comparison against a plain device_memory_pool
    const memory_pool second = construct_pool<memory_pool>();
    CHECK(first == first);
    CHECK(first != second);
  }
}

C2H_CCCLRT_TEST_LIST("device_memory_pool accessors", "[memory_resource]", TEST_TYPES)
{
  int current_device{};
  {
    _CCCL_TRY_RUNTIME_API(::cudaGetDevice, "Failed to query current device with with cudaGetDevice.", &current_device);
  }

  int driver_version = 0;
  {
    _CCCL_TRY_RUNTIME_API(::cudaDriverGetVersion, "Failed to call cudaDriverGetVersion", &driver_version);
  }

  using memory_pool     = TestType;
  using memory_resource = typename memory_pool::reference_type;
  test::skip_if_unsupported_memory_pool<memory_pool>();

  SECTION("device_memory_pool::set_attribute")
  {
    memory_pool pool = construct_pool<memory_pool>();

    { // cudaMemPoolReuseFollowEventDependencies
      // Get the attribute value
      const bool attr = pool.attribute(cuda::memory_pool_attributes::reuse_follow_event_dependencies);

      // Set it to the opposite
      pool.set_attribute(cuda::memory_pool_attributes::reuse_follow_event_dependencies, !attr);

      // Retrieve again and verify it was changed
      const bool new_attr = pool.attribute(cuda::memory_pool_attributes::reuse_follow_event_dependencies);
      CHECK(attr == !new_attr);

      // Set it back
      pool.set_attribute(cuda::memory_pool_attributes::reuse_follow_event_dependencies, attr);
    }

    { // cudaMemPoolReuseAllowOpportunistic
      // Get the attribute value
      const bool attr = pool.attribute(cuda::memory_pool_attributes::reuse_allow_opportunistic);

      // Set it to the opposite
      pool.set_attribute(cuda::memory_pool_attributes::reuse_allow_opportunistic, !attr);

      // Retrieve again and verify it was changed
      const bool new_attr = pool.attribute(cuda::memory_pool_attributes::reuse_allow_opportunistic);
      CHECK(attr == !new_attr);

      // Set it back
      pool.set_attribute(cuda::memory_pool_attributes::reuse_allow_opportunistic, attr);
    }

    { // cudaMemPoolReuseAllowInternalDependencies
      // Get the attribute value
      const bool attr = pool.attribute(cuda::memory_pool_attributes::reuse_allow_internal_dependencies);

      // Set it to the opposite
      pool.set_attribute(cuda::memory_pool_attributes::reuse_allow_internal_dependencies, !attr);

      // Retrieve again and verify it was changed
      const bool new_attr = pool.attribute(cuda::memory_pool_attributes::reuse_allow_internal_dependencies);
      CHECK(attr == !new_attr);

      // Set it back
      pool.set_attribute(cuda::memory_pool_attributes::reuse_allow_internal_dependencies, attr);
    }

    { // cudaMemPoolAttrReleaseThreshold
      // Get the attribute value
      const size_t attr = pool.attribute(cuda::memory_pool_attributes::release_threshold);

      // Set it to something else
      pool.set_attribute(cuda::memory_pool_attributes::release_threshold, 2 * attr);

      // Retrieve again and verify it was changed
      const size_t new_attr = pool.attribute(cuda::memory_pool_attributes::release_threshold);
      CHECK(new_attr == 2 * attr);

      // Set it back
      pool.set_attribute(cuda::memory_pool_attributes::release_threshold, attr);
    }

    // prime the pool to a given size
    memory_resource resource{pool};
    const cuda::stream stream{cuda::device_ref{0}};

    // Allocate a buffer to prime
    auto* ptr = resource.allocate(stream, 256 * sizeof(int));
    stream.sync();

    { // cudaMemPoolAttrReservedMemHigh
      // Get the attribute value
      const size_t attr = pool.attribute(cuda::memory_pool_attributes::reserved_mem_high);

      // Set it to zero as everything else is illegal
      pool.set_attribute(cuda::memory_pool_attributes::reserved_mem_high, 0);

      // Retrieve again and verify it was changed, which it wasn't...
      const size_t new_attr = pool.attribute(cuda::memory_pool_attributes::reserved_mem_high);
      CHECK(new_attr == attr);

#if _CCCL_HAS_EXCEPTIONS()
      try
      {
        // Ensure we catch the contract violation
        pool.set_attribute(cuda::memory_pool_attributes::reserved_mem_high, attr);
        CHECK(false);
      }
      catch (::std::invalid_argument& err)
      {
        CHECK(strcmp(err.what(), "This attribute can't be set to a non-zero value.") == 0);
      }
      catch (...)
      {
        CHECK(false);
      }
#endif // _CCCL_HAS_EXCEPTIONS()
    }

    { // cudaMemPoolAttrUsedMemHigh
      // Get the attribute value
      const size_t attr = pool.attribute(cuda::memory_pool_attributes::used_mem_high);

      // Set it to zero as everything else is illegal
      pool.set_attribute(cuda::memory_pool_attributes::used_mem_high, 0);

      // Retrieve again and verify it was changed, which it wasn't...
      const size_t new_attr = pool.attribute(cuda::memory_pool_attributes::used_mem_high);
      CHECK(new_attr == attr);

#if _CCCL_HAS_EXCEPTIONS()
      try
      {
        // Ensure we catch the contract violation
        pool.set_attribute(cuda::memory_pool_attributes::used_mem_high, attr);
        CHECK(false);
      }
      catch (::std::invalid_argument& err)
      {
        CHECK(strcmp(err.what(), "This attribute can't be set to a non-zero value.") == 0);
      }
      catch (...)
      {
        CHECK(false);
      }
#endif // _CCCL_HAS_EXCEPTIONS()
    }

    // Reallocate as the checks above have screwed with the allocation count
    resource.deallocate(stream, ptr, 256 * sizeof(int));
    ptr = resource.allocate(stream, 2048 * sizeof(int));
    stream.sync();

    { // cudaMemPoolAttrReservedMemCurrent
      // Get the attribute value
      const size_t attr = pool.attribute(cuda::memory_pool_attributes::reserved_mem_current);
      CHECK(attr >= 2048 * sizeof(int));
      // cudaMemPoolAttrReservedMemCurrent cannot be set
    }

    { // cudaMemPoolAttrUsedMemCurrent
      // Get the attribute value
      const size_t attr = pool.attribute(cuda::memory_pool_attributes::used_mem_current);
      CHECK(attr == 2048 * sizeof(int));
      // cudaMemPoolAttrUsedMemCurrent cannot be set
    }

#if _CCCL_CTK_AT_LEAST(13, 3) && _CCCL_HAS_EXCEPTIONS()
    check_creation_attributes_are_read_only(pool);
#endif // _CCCL_CTK_AT_LEAST(13, 3) && _CCCL_HAS_EXCEPTIONS()

    // Free the last allocation
    resource.deallocate(stream, ptr, 2048 * sizeof(int));
    stream.sync();
  }

  SECTION("device_memory_pool::trim_to")
  {
    memory_pool pool = construct_pool<memory_pool>();

    // prime the pool to a given size
    memory_resource resource{pool};
    const cuda::stream stream{cuda::device_ref{0}};

    // Allocate 2 buffers
    auto* ptr1 = resource.allocate(stream, 2048 * sizeof(int));
    auto* ptr2 = resource.allocate(stream, 2048 * sizeof(int));
    resource.deallocate(stream, ptr1, 2048 * sizeof(int));
    stream.sync();

    // Ensure that we still hold some memory, otherwise everything is freed
    const auto backing_size = pool.attribute(cuda::memory_pool_attributes::reserved_mem_current);
    CHECK(backing_size >= 4096 * sizeof(int));

    // Trim the pool to something smaller than currently held
    pool.trim_to(1024);

    // Should be a noop
    const auto noop_backing_size = pool.attribute(cuda::memory_pool_attributes::reserved_mem_current);
    CHECK(backing_size == noop_backing_size);

    // Trim to larger than ever allocated
    pool.trim_to(backing_size * 24);

    // Should be a noop
    const auto another_noop_backing_size = pool.attribute(cuda::memory_pool_attributes::reserved_mem_current);
    CHECK(backing_size == another_noop_backing_size);

    // Trim to smaller than current backing but larger than current allocated
    pool.trim_to(2560 * sizeof(int));

    // Check the backing size again
    const auto new_backing_size = pool.attribute(cuda::memory_pool_attributes::reserved_mem_current);
    CHECK(new_backing_size <= backing_size);
    CHECK(new_backing_size >= 4096 * sizeof(int));

    // Free the last allocation
    resource.deallocate(stream, ptr2, 2048 * sizeof(int));
    stream.sync();

    // By default the pool should not release anything without a trim call
    const auto no_backing = pool.attribute(cuda::memory_pool_attributes::reserved_mem_current);
    CHECK(no_backing == new_backing_size);

    // We can still trim the pool without effect
    pool.trim_to(2560 * sizeof(int));

    const auto still_no_backing = pool.attribute(cuda::memory_pool_attributes::reserved_mem_current);
    CHECK(still_no_backing == new_backing_size);
  }

  SECTION("memory_pool::as_ref")
  {
    memory_pool pool = construct_pool<memory_pool>();
    auto ref         = pool.as_ref(); // NOLINT(misc-const-correctness)
    static_assert(!cuda::std::copyable<memory_pool>);
    static_assert(cuda::std::copyable<decltype(ref)>);
    CHECK(ref == pool);
  }
}

C2H_CCCLRT_TEST("device_memory_pool::enable_access", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::device_memory_pool>();

  if (cuda::devices.size() > 1)
  {
    const auto peers = cuda::devices[0].peers();
    if (!peers.empty())
    {
      cuda::device_memory_pool pool{cuda::devices[0]};
      CHECK(pool.is_accessible_from(cuda::devices[0]));

      pool.enable_access_from(peers);
      CHECK(pool.is_accessible_from(peers.front()));

      pool.disable_access_from(peers.front());
      CHECK(!pool.is_accessible_from(peers.front()));

      if (peers.size() > 1)
      {
        CHECK(pool.is_accessible_from(peers[1]));
      }
    }
  }
}

#if _CCCL_CTK_AT_LEAST(12, 9)
C2H_CCCLRT_TEST("pinned_memory_pool::enable_access", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::pinned_memory_pool>();

  cuda::pinned_memory_pool pool{0};
  CHECK(pool.is_accessible_from(cuda::devices[0]));

  // Currently bugged, need to wait for driver fix
  // pool.disable_access_from(cuda::devices[0]);
  // CHECK(!pool.is_accessible_from(cuda::devices[0]));

  // pool.enable_access_from(cuda::devices[0]);
  // CHECK(pool.is_accessible_from(cuda::devices[0]));
}
#endif // _CCCL_CTK_AT_LEAST(12, 9)

#if !_CCCL_OS(WINDOWS)
C2H_CCCLRT_TEST("device_memory_pool with allocation handle", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::device_memory_pool>();

  if (!(cuda::device_attributes::memory_pool_supported_handle_types(cuda::devices[0])
        & cudaMemHandleTypePosixFileDescriptor))
  {
    return;
  }
  const cuda::memory_pool_properties props              = {20, 42, ::cudaMemHandleTypePosixFileDescriptor};
  const cuda::device_memory_pool with_allocation_handle = cuda::device_memory_pool(cuda::device_ref{0}, props);

  ::cudaMemPool_t current_default_pool{};
  {
    _CCCL_TRY_RUNTIME_API(
      ::cudaDeviceGetDefaultMemPool, "Failed to call cudaDeviceGetDefaultMemPool", &current_default_pool, 0);
  }

  ::cudaMemPool_t get = with_allocation_handle.get();
  CHECK(get != current_default_pool);

  // Ensure we use the right release threshold
  CHECK(ensure_release_threshold(get, props.release_threshold));

  // Ensure that we disable reuse
  CHECK(ensure_disable_reuse(get));

  // Ensure that we disable export
  CHECK(ensure_export_handle(get, static_cast<cudaMemAllocationHandleType>(props.allocation_handle_type)));

#  if _CCCL_CTK_AT_LEAST(13, 3)
  check_creation_attributes(with_allocation_handle, props, 0);
#  endif // _CCCL_CTK_AT_LEAST(13, 3)
}

#  if _CCCL_CTK_AT_LEAST(12, 9)
C2H_CCCLRT_TEST("pinned_memory_pool with allocation handle", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::pinned_memory_pool>();

  if (!(cuda::device_attributes::memory_pool_supported_handle_types(cuda::devices[0])
        & cudaMemHandleTypePosixFileDescriptor))
  {
    return;
  }
  const cuda::memory_pool_properties props              = {20, 42, ::cudaMemHandleTypePosixFileDescriptor};
  const cuda::pinned_memory_pool with_allocation_handle = cuda::pinned_memory_pool(0, props);

  ::cudaMemPool_t get = with_allocation_handle.get();
  CHECK(get != cuda::pinned_default_memory_pool().get());

  // Ensure we use the right release threshold
  CHECK(ensure_release_threshold(get, props.release_threshold));

  // Ensure that we disable reuse
  CHECK(ensure_disable_reuse(get));

  // Ensure that we disable export
  CHECK(ensure_export_handle(get, static_cast<cudaMemAllocationHandleType>(props.allocation_handle_type)));

#    if _CCCL_CTK_AT_LEAST(13, 3)
  check_creation_attributes(with_allocation_handle, props, 0);
#    endif // _CCCL_CTK_AT_LEAST(13, 3)
}
#  endif // _CCCL_CTK_AT_LEAST(12, 9)

// managed memory pool does not support allocation handles yet.
#endif // !_CCCL_OS(WINDOWS)

C2H_CCCLRT_TEST("device_memory_pool conversion to resource_ref", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::device_memory_pool>();

  const int current_device = 0;
  const cuda::__ensure_current_context guard{cuda::device_ref{current_device}};

  cuda::device_memory_pool pool{cuda::device_ref{0}};
  const cuda::mr::resource_ref<cuda::mr::device_accessible> ref1 = pool.as_ref();

  cuda::device_memory_pool_ref pool_ref                          = pool.as_ref();
  const cuda::mr::resource_ref<cuda::mr::device_accessible> ref2 = pool_ref;
  CHECK((ref1 == ref2));
}

#if _CCCL_CTK_AT_LEAST(13, 0) && !_CCCL_OS(WINDOWS)
C2H_CCCLRT_TEST("managed_memory_pool conversion to resource_ref", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::managed_memory_pool>();

  const int current_device = 0;
  const cuda::__ensure_current_context guard{cuda::device_ref{current_device}};

  cuda::managed_memory_pool pool{};

  { // host device accessible
    const cuda::mr::resource_ref<cuda::mr::host_accessible, cuda::mr::device_accessible> ref1 = pool.as_ref();

    cuda::managed_memory_pool_ref pool_ref                                                    = pool.as_ref();
    const cuda::mr::resource_ref<cuda::mr::host_accessible, cuda::mr::device_accessible> ref2 = pool_ref;
    CHECK((ref1 == ref2));
  }

  { // host  accessible
    const cuda::mr::resource_ref<cuda::mr::host_accessible> ref1 = pool.as_ref();

    cuda::managed_memory_pool_ref pool_ref                       = pool.as_ref();
    const cuda::mr::resource_ref<cuda::mr::host_accessible> ref2 = pool_ref;
    CHECK((ref1 == ref2));
  }

  { // device accessible
    const cuda::mr::resource_ref<cuda::mr::device_accessible> ref1 = pool.as_ref();

    cuda::managed_memory_pool_ref pool_ref                         = pool.as_ref();
    const cuda::mr::resource_ref<cuda::mr::device_accessible> ref2 = pool_ref;
    CHECK((ref1 == ref2));
  }
}
#endif // _CCCL_CTK_AT_LEAST(13, 0) && !_CCCL_OS(WINDOWS)

#if _CCCL_CTK_AT_LEAST(12, 9)
C2H_CCCLRT_TEST("pinned_memory_pool conversion to resource_ref", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::pinned_memory_pool>();

  const int current_device = 0;
  const cuda::__ensure_current_context guard{cuda::device_ref{current_device}};

  cuda::pinned_memory_pool pool{0};

  { // host device accessible
    const cuda::mr::resource_ref<cuda::mr::host_accessible, cuda::mr::device_accessible> ref1 = pool.as_ref();

    cuda::pinned_memory_pool_ref pool_ref                                                     = pool.as_ref();
    const cuda::mr::resource_ref<cuda::mr::host_accessible, cuda::mr::device_accessible> ref2 = pool_ref;
    CHECK((ref1 == ref2));
  }

  { // host  accessible
    const cuda::mr::resource_ref<cuda::mr::host_accessible> ref1 = pool.as_ref();

    cuda::pinned_memory_pool_ref pool_ref                        = pool.as_ref();
    const cuda::mr::resource_ref<cuda::mr::host_accessible> ref2 = pool_ref;
    CHECK((ref1 == ref2));
  }

  { // device accessible
    const cuda::mr::resource_ref<cuda::mr::device_accessible> ref1 = pool.as_ref();

    cuda::pinned_memory_pool_ref pool_ref                          = pool.as_ref();
    const cuda::mr::resource_ref<cuda::mr::device_accessible> ref2 = pool_ref;
    CHECK((ref1 == ref2));
  }
}
#endif // _CCCL_CTK_AT_LEAST(12, 9)

// --- no_init constructors ---

C2H_CCCLRT_TEST("device_memory_pool no_init constructor", "[memory_resource]")
{
  const cuda::device_memory_pool pool(cuda::no_init);
  CHECK(pool.get() == nullptr);
}

#if _CCCL_CTK_AT_LEAST(12, 9)
C2H_CCCLRT_TEST("pinned_memory_pool no_init constructor", "[memory_resource]")
{
  const cuda::pinned_memory_pool pool(cuda::no_init);
  CHECK(pool.get() == nullptr);
}
#endif // _CCCL_CTK_AT_LEAST(12, 9)

#if _CCCL_CTK_AT_LEAST(13, 0)
C2H_CCCLRT_TEST("managed_memory_pool no_init constructor", "[memory_resource]")
{
  const cuda::managed_memory_pool pool(cuda::no_init);
  CHECK(pool.get() == nullptr);
}
#endif // _CCCL_CTK_AT_LEAST(13, 0)
