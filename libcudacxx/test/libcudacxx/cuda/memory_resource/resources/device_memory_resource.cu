//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__runtime/api_wrapper.h>
#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/devices>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <stdexcept>
#include <vector>

#include <cuda.h>
#include <testing.cuh>
#include <utility.cuh>

#include "pool_availability.cuh"

static_assert(!cuda::std::is_trivial_v<cuda::device_memory_pool_ref>);
static_assert(!cuda::std::is_trivially_default_constructible_v<cuda::device_memory_pool_ref>);
static_assert(cuda::std::is_copy_constructible_v<cuda::device_memory_pool_ref>);
static_assert(cuda::std::is_move_constructible_v<cuda::device_memory_pool_ref>);
static_assert(cuda::std::is_copy_assignable_v<cuda::device_memory_pool_ref>);
static_assert(cuda::std::is_move_assignable_v<cuda::device_memory_pool_ref>);
static_assert(cuda::std::is_trivially_destructible_v<cuda::device_memory_pool_ref>);
static_assert(!cuda::std::is_empty_v<cuda::device_memory_pool_ref>);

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

static bool ensure_disable_reuse(::cudaMemPool_t pool, const int driver_version)
{
  int disable_reuse = 0;
  _CCCL_TRY_RUNTIME_API(
    ::cudaMemPoolGetAttribute,
    "Failed to call cudaMemPoolGetAttribute",
    pool,
    ::cudaMemPoolReuseAllowOpportunistic,
    &disable_reuse);

  constexpr int min_async_version = 11050;
  return driver_version < min_async_version ? disable_reuse == 0 : disable_reuse != 0;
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
template <typename T>
[[nodiscard]] static T get_raw_attribute(const ::cudaMemPool_t pool, const ::cudaMemPoolAttr attr)
{
  T value{};
  _CCCL_TRY_RUNTIME_API(::cudaMemPoolGetAttribute, "Failed to call cudaMemPoolGetAttribute", pool, attr, &value);
  return value;
}

static inline void check_default_device_pool_attributes(const cuda::device_memory_pool_ref pool, const int device)
{
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::allocation_type)
          == get_raw_attribute<cudaMemAllocationType>(pool.get(), ::cudaMemPoolAttrAllocationType));
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::allocation_type) == ::cudaMemAllocationTypePinned);

  REQUIRE(pool.attribute(cuda::memory_pool_attributes::export_handle_types)
          == get_raw_attribute<cudaMemAllocationHandleType>(pool.get(), ::cudaMemPoolAttrExportHandleTypes));
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::location_id)
          == get_raw_attribute<int>(pool.get(), ::cudaMemPoolAttrLocationId));
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::location_id) == device);

  REQUIRE(pool.attribute(cuda::memory_pool_attributes::location_type)
          == get_raw_attribute<cudaMemLocationType>(pool.get(), ::cudaMemPoolAttrLocationType));
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::location_type) == ::cudaMemLocationTypeDevice);

  const auto location = pool.attribute(cuda::memory_pool_attributes::location);
  REQUIRE(location.id == get_raw_attribute<int>(pool.get(), ::cudaMemPoolAttrLocationId));
  REQUIRE(location.id == device);
  REQUIRE(location.type == get_raw_attribute<cudaMemLocationType>(pool.get(), ::cudaMemPoolAttrLocationType));
  REQUIRE(location.type == ::cudaMemLocationTypeDevice);

  REQUIRE(pool.attribute(cuda::memory_pool_attributes::max_pool_size)
          == get_raw_attribute<::cuuint64_t>(pool.get(), ::cudaMemPoolAttrMaxPoolSize));
  REQUIRE(pool.attribute(cuda::memory_pool_attributes::hw_decompress_enabled)
          == (get_raw_attribute<int>(pool.get(), ::cudaMemPoolAttrHwDecompressEnabled) != 0));
}
#endif // _CCCL_CTK_AT_LEAST(13, 3)

C2H_CCCLRT_TEST("device_memory_pool construction", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::device_memory_pool_ref>();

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

  using test_resource = cuda::device_memory_pool_ref;
  SECTION("Default construction")
  {
    {
      const test_resource default_constructed = cuda::device_default_memory_pool(cuda::device_ref{0});
      CHECK(default_constructed.get() == current_default_pool);
      CHECK(ensure_release_threshold(default_constructed.get(), cuda::std::numeric_limits<size_t>::max()));
    }

    // Ensure that the pool was not destroyed by allocating something
    void* ptr{nullptr};
    _CCCL_TRY_RUNTIME_API(
      ::cudaMallocAsync,
      "Failed to allocate with pool passed to cuda::device_memory_pool_ref",
      &ptr,
      42,
      current_default_pool,
      ::cudaStream_t{nullptr});
    CHECK(ptr != nullptr);

    _CCCL_ASSERT_RUNTIME_API(
      ::cudaFreeAsync,
      "Failed to deallocate with pool passed to cuda::device_memory_pool_ref",
      ptr,
      ::cudaStream_t{nullptr});
  }

#if _CCCL_CTK_AT_LEAST(13, 3)
  SECTION("Default pool attributes")
  {
    test_resource default_pool = cuda::device_default_memory_pool(cuda::device_ref{current_device});
    check_default_device_pool_attributes(default_pool, current_device);
  }
#endif // _CCCL_CTK_AT_LEAST(13, 3)

  SECTION("Construct from mempool handle")
  {
    ::cudaMemPoolProps pool_properties{};
    pool_properties.allocType     = ::cudaMemAllocationTypePinned;
    pool_properties.handleTypes   = ::cudaMemAllocationHandleType(0);
    pool_properties.location.type = ::cudaMemLocationTypeDevice;
    pool_properties.location.id   = current_device;
    cudaMemPool_t cuda_pool_handle{};
    _CCCL_TRY_RUNTIME_API(::cudaMemPoolCreate, "Failed to call cudaMemPoolCreate", &cuda_pool_handle, &pool_properties);

    {
      const test_resource from_cudaMemPool{cuda_pool_handle};
      CHECK(from_cudaMemPool.get() == cuda_pool_handle);
      CHECK(from_cudaMemPool.get() != current_default_pool);
    }

    // Ensure that the pool was not destroyed by allocating something
    void* ptr{nullptr};
    _CCCL_TRY_RUNTIME_API(
      ::cudaMallocAsync,
      "Failed to allocate with pool passed to cuda::device_memory_pool_ref",
      &ptr,
      42,
      current_default_pool,
      ::cudaStream_t{nullptr});
    CHECK(ptr != nullptr);

    _CCCL_ASSERT_RUNTIME_API(
      ::cudaFreeAsync,
      "Failed to deallocate with pool passed to cuda::device_memory_pool_ref",
      ptr,
      ::cudaStream_t{nullptr});
  }

  SECTION("Construct with initial pool size")
  {
    const cuda::memory_pool_properties props = {
      42,
    };
    const cuda::device_memory_pool from_initial_pool_size{current_device, props};

    ::cudaMemPool_t get = from_initial_pool_size.get();
    CHECK(get != current_default_pool);

    // Ensure we use the right release threshold
    CHECK(ensure_release_threshold(get, cuda::std::numeric_limits<size_t>::max()));

    // Ensure that we disable reuse with unsupported drivers
    CHECK(ensure_disable_reuse(get, driver_version));

    // Ensure that we disable export
    CHECK(ensure_export_handle(get, ::cudaMemHandleTypeNone));
  }

  SECTION("Construct with release threshold")
  {
    const cuda::memory_pool_properties props = {
      20,
      42,
    };
    const cuda::device_memory_pool with_threshold{current_device, props};

    ::cudaMemPool_t get = with_threshold.get();
    CHECK(get != current_default_pool);

    // Ensure we use the right release threshold
    CHECK(ensure_release_threshold(get, props.release_threshold));

    // Ensure that we disable reuse with unsupported drivers
    CHECK(ensure_disable_reuse(get, driver_version));

    // Ensure that we disable export
    CHECK(ensure_export_handle(get, ::cudaMemHandleTypeNone));
  }

  // Allocation handles are only supported after 11.2 and not on Windows
#if !_CCCL_OS(WINDOWS)
  if (cuda::devices[0].attribute(::cuda::device_attributes::memory_pool_supported_handle_types)
      & ::cudaMemHandleTypePosixFileDescriptor)
  {
    SECTION("Construct with allocation handle")
    {
      const cuda::memory_pool_properties props = {
        20,
        42,
        ::cudaMemHandleTypePosixFileDescriptor,
      };
      const cuda::device_memory_pool with_allocation_handle{current_device, props};

      ::cudaMemPool_t get = with_allocation_handle.get();
      CHECK(get != current_default_pool);

      // Ensure we use the right release threshold
      CHECK(ensure_release_threshold(get, props.release_threshold));

      // Ensure that we disable reuse with unsupported drivers
      CHECK(ensure_disable_reuse(get, driver_version));

      // Ensure that we disable export
      CHECK(ensure_export_handle(get, props.allocation_handle_type));
    }
  }
#endif // !_CCCL_OS(WINDOWS)
}

static void ensure_device_ptr(void* ptr)
{
  CHECK(ptr != nullptr);
  cudaPointerAttributes attributes{};
  const cudaError_t status = cudaPointerGetAttributes(&attributes, ptr);
  CHECK(status == cudaSuccess);
  CHECK(attributes.type == cudaMemoryTypeDevice);
}

C2H_CCCLRT_TEST("device_memory_pool allocation", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::device_memory_pool_ref>();

  cudaStream_t raw_stream;
  {
    const cuda::__ensure_current_context guard{cuda::device_ref{0}};
    REQUIRE(cudaSuccess == cudaStreamCreate(&raw_stream));
  }
  cuda::device_memory_pool_ref res = cuda::device_default_memory_pool(cuda::device_ref{0});

  { // allocate_sync / deallocate_sync
    auto* ptr = res.allocate_sync(42);
    static_assert(cuda::std::is_same_v<decltype(ptr), void*>);
    ensure_device_ptr(ptr);

    res.deallocate_sync(ptr, 42);
  }

  { // allocate_sync / deallocate_sync with alignment
    auto* ptr = res.allocate_sync(42, 4);
    static_assert(cuda::std::is_same_v<decltype(ptr), void*>);
    ensure_device_ptr(ptr);

    res.deallocate_sync(ptr, 42, 4);
  }

  { // allocate / deallocate
    const cuda::stream_ref stream{raw_stream};

    auto* ptr = res.allocate(stream, 42);
    static_assert(cuda::std::is_same_v<decltype(ptr), void*>);

    stream.sync();
    ensure_device_ptr(ptr);

    res.deallocate(stream, ptr, 42);
  }

  { // allocate / deallocate with alignment
    const cuda::stream_ref stream{raw_stream};

    auto* ptr = res.allocate(stream, 42, 4);
    static_assert(cuda::std::is_same_v<decltype(ptr), void*>);

    stream.sync();
    ensure_device_ptr(ptr);

    res.deallocate(stream, ptr, 42, 4);
  }

#if _CCCL_HAS_EXCEPTIONS()
  { // allocate with zero alignment
    REQUIRE_THROWS_MATCHES(
      res.allocate_sync(5, 0),
      ::std::invalid_argument,
      Catch::Matchers::ExceptionMessageMatcher("Invalid alignment passed to __memory_pool_base::allocate_sync."));
  }

  { // allocate with too small alignment
    REQUIRE_THROWS_MATCHES(
      res.allocate_sync(5, 42),
      ::std::invalid_argument,
      Catch::Matchers::ExceptionMessageMatcher("Invalid alignment passed to __memory_pool_base::allocate_sync."));
  }

  { // allocate with non matching alignment
    REQUIRE_THROWS_MATCHES(
      res.allocate_sync(5, 1337),
      ::std::invalid_argument,
      Catch::Matchers::ExceptionMessageMatcher("Invalid alignment passed to __memory_pool_base::allocate_sync."));
  }

  { // allocate with zero alignment
    REQUIRE_THROWS_MATCHES(
      res.allocate(raw_stream, 5, 0),
      ::std::invalid_argument,
      Catch::Matchers::ExceptionMessageMatcher("Invalid alignment passed to __memory_pool_base::allocate."));
  }

  { // allocate with too small alignment
    REQUIRE_THROWS_MATCHES(
      res.allocate(raw_stream, 5, 42),
      ::std::invalid_argument,
      Catch::Matchers::ExceptionMessageMatcher("Invalid alignment passed to __memory_pool_base::allocate."));
  }

  { // allocate with non matching alignment
    REQUIRE_THROWS_MATCHES(
      res.allocate(raw_stream, 5, 1337),
      ::std::invalid_argument,
      Catch::Matchers::ExceptionMessageMatcher("Invalid alignment passed to __memory_pool_base::allocate."));
  }
#endif // _CCCL_HAS_EXCEPTIONS()
  {
    const cuda::__ensure_current_context guard{cuda::device_ref{0}};
    REQUIRE(cudaSuccess == cudaStreamDestroy(raw_stream));
  }
}

C2H_CCCLRT_TEST("device_memory_pool comparison", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::device_memory_pool_ref>();

  const int current_device = 0;
  const cuda::__ensure_current_context guard{cuda::device_ref{current_device}};

  const cuda::device_memory_pool_ref first = cuda::device_default_memory_pool(cuda::device_ref{0});
  { // comparison against a plain device_memory_pool_ref
    const cuda::device_memory_pool_ref second = cuda::device_default_memory_pool(cuda::device_ref{0});
    CHECK((first == second));
    CHECK(!(first != second));
  }

  { // default pools are cached per physical device
    if (cuda::devices.size() > 1)
    {
      const cuda::device_memory_pool_ref second = cuda::device_default_memory_pool(cuda::device_ref{1});
      CHECK(first.get() != second.get());
      CHECK((first != second));
      CHECK(!(first == second));
    }
  }

  { // comparison against a plain device_memory_pool_ref with a different pool
    cudaMemPool_t cuda_pool_handle{};
    {
      ::cudaMemPoolProps pool_properties{};
      pool_properties.allocType     = ::cudaMemAllocationTypePinned;
      pool_properties.handleTypes   = ::cudaMemAllocationHandleType(0);
      pool_properties.location.type = ::cudaMemLocationTypeDevice;
      pool_properties.location.id   = current_device;
      _CCCL_TRY_RUNTIME_API(
        ::cudaMemPoolCreate, "Failed to call cudaMemPoolCreate", &cuda_pool_handle, &pool_properties);
    }
    const cuda::device_memory_pool_ref second{cuda_pool_handle};
    CHECK((first != second));
    CHECK(!(first == second));
  }

  { // comparison against a device_memory_pool_ref wrapped inside a synchronous_resource_ref<device_accessible>
    cuda::device_memory_pool_ref second = cuda::device_default_memory_pool(cuda::device_ref{0});
    const cuda::mr::synchronous_resource_ref<::cuda::mr::device_accessible> second_ref{second};
    CHECK((first == second_ref));
    CHECK(!(first != second_ref));
    CHECK((second_ref == first));
    CHECK(!(second_ref != first));
  }

  { // comparison against a device_memory_pool_ref wrapped inside a resource_ref
    cuda::device_memory_pool_ref second = cuda::device_default_memory_pool(cuda::device_ref{0});
    const cuda::mr::resource_ref<::cuda::mr::device_accessible> second_ref{second};

    CHECK((first == second_ref));
    CHECK(!(first != second_ref));
    CHECK((second_ref == first));
    CHECK(!(second_ref != first));
  }
}

C2H_CCCLRT_TEST("Async memory resource access", "")
{
  test::skip_if_unsupported_memory_pool<cuda::device_memory_pool>();

  if (cuda::devices.size() > 1)
  {
    auto peers = cuda::devices[0].peers();
    if (!peers.empty())
    {
      cuda::device_memory_pool pool{cuda::devices[0]};
      cuda::stream stream{peers.front()};
      CHECK(pool.is_accessible_from(cuda::devices[0]));

      auto allocate_and_check_access = [&](auto& mr) {
        auto* ptr1  = mr.allocate(stream, sizeof(int));
        auto* ptr2  = mr.allocate_sync(sizeof(int));
        auto config = cuda::distribute<1>(1);
        cuda::launch(stream, config, test::assign_42{}, (int*) ptr1);
        cuda::launch(stream, config, test::assign_42{}, (int*) ptr2);
        stream.sync();
        mr.deallocate(stream, ptr1, sizeof(int));
        mr.deallocate_sync(ptr2, sizeof(int));
      };

      pool.enable_access_from(peers);

      CHECK(pool.is_accessible_from(peers.front()));
      allocate_and_check_access(pool);

      cuda::device_memory_pool_ref resource{pool};
      CHECK(resource.is_accessible_from(peers.front()));
      allocate_and_check_access(resource);

      pool.disable_access_from(peers.front());
      CHECK(!pool.is_accessible_from(peers.front()));
      CHECK(!resource.is_accessible_from(peers.front()));

      if (peers.size() > 1)
      {
        CHECK(pool.is_accessible_from(peers[1]));
      }

      pool.disable_access_from(peers);

      pool.enable_access_from(peers.front());
      CHECK(pool.is_accessible_from(peers.front()));
      CHECK(resource.is_accessible_from(peers.front()));

      // Check if enable can include the device on which the pool resides
      {
        // Separate insert call because GCC 7 doesn't like the constructor from iterators
        std::vector<cuda::device_ref> peers_ext;
        peers_ext.insert(peers_ext.end(), peers.begin(), peers.end());
        peers_ext.push_back(cuda::devices[0]);
        pool.enable_access_from(peers_ext);

        // Check the resource using the default pool
        cuda::device_memory_pool_ref default_pool_resource = cuda::device_default_memory_pool(cuda::device_ref{0});
        cuda::device_memory_pool_ref another_default_pool_resource =
          cuda::device_default_memory_pool(cuda::device_ref{0});

        default_pool_resource.enable_access_from(peers_ext);

        REQUIRE(default_pool_resource.is_accessible_from(peers_ext.front()));
        allocate_and_check_access(default_pool_resource);
        REQUIRE(another_default_pool_resource.is_accessible_from(peers_ext.front()));
        allocate_and_check_access(another_default_pool_resource);
      }
    }
  }
}
