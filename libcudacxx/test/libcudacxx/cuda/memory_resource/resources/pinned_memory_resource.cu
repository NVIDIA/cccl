//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <stdexcept>

#include <testing.cuh>

#include "pool_availability.cuh"

#if _CCCL_CTK_AT_LEAST(12, 9)
#  define TEST_TYPES cuda::mr::legacy_pinned_memory_resource, cuda::pinned_memory_pool_ref
#else // ^^^ _CCCL_CTK_AT_LEAST(12, 9) ^^^ / vvv _CCCL_CTK_BELOW(12, 9) vvv
#  define TEST_TYPES cuda::mr::legacy_pinned_memory_resource
#endif // ^^^ _CCCL_CTK_BELOW(12, 9) ^^^

template <typename Resource>
void resource_static_asserts()
{
  static_assert(!cuda::std::is_trivial_v<Resource>);
  static_assert(!cuda::std::is_trivially_default_constructible_v<Resource>);
  static_assert(cuda::std::is_trivially_copy_constructible_v<Resource>);
  static_assert(cuda::std::is_trivially_move_constructible_v<Resource>);
  static_assert(cuda::std::is_trivially_copy_assignable_v<Resource>);
  static_assert(cuda::std::is_trivially_move_assignable_v<Resource>);
  static_assert(cuda::std::is_trivially_destructible_v<Resource>);
  if constexpr (cuda::std::is_same_v<Resource, cuda::mr::legacy_pinned_memory_resource>)
  {
    static_assert(cuda::std::is_default_constructible_v<Resource>);
  }
}

template void resource_static_asserts<cuda::mr::legacy_pinned_memory_resource>();
#if _CCCL_CTK_AT_LEAST(12, 9)
template void resource_static_asserts<cuda::pinned_memory_pool_ref>();
#endif // _CCCL_CTK_AT_LEAST(12, 9)

template <class Resource>
Resource get_resource()
{
#if _CCCL_CTK_AT_LEAST(12, 9)
  if constexpr (cuda::std::is_same_v<Resource, cuda::pinned_memory_pool_ref>)
  {
    return cuda::pinned_default_memory_pool();
  }
  else
#endif // _CCCL_CTK_AT_LEAST(12, 9)
  {
    return Resource{};
  }
}

static bool cuda_malloc_host_reports_memory_type(cudaMemoryType type)
{
  const cuda::__ensure_current_context guard(cuda::device_ref{0});
  void* cuda_malloc_host_ptr = nullptr;
  cudaError_t status         = cudaMallocHost(&cuda_malloc_host_ptr, 1);
  if (status != cudaSuccess || cuda_malloc_host_ptr == nullptr)
  {
    return false;
  }

  cudaPointerAttributes attributes{};
  status                        = cudaPointerGetAttributes(&attributes, cuda_malloc_host_ptr);
  const cudaError_t free_status = cudaFreeHost(cuda_malloc_host_ptr);
  CHECK(free_status == cudaSuccess);

  return status == cudaSuccess && free_status == cudaSuccess && attributes.type == type;
}

static void ensure_pinned_ptr(void* ptr)
{
  CHECK(ptr != nullptr);
  cudaPointerAttributes attributes{};
  const cudaError_t status = cudaPointerGetAttributes(&attributes, ptr);
  CHECK(status == cudaSuccess);
  if (attributes.type != cudaMemoryTypeHost)
  {
    // Some platforms emulate pinned host allocations with another memory type.
    CHECK(cuda_malloc_host_reports_memory_type(attributes.type));
  }
  // Driver bug fixed in r575
  // TODO Re-enable one we start testing with r575
  // CHECK(attributes.devicePointer != nullptr);
}

C2H_CCCLRT_TEST_LIST("pinned_memory_resource allocation", "[memory_resource]", TEST_TYPES)
{
  using pinned_resource = TestType;
  if constexpr (test::is_memory_pool_type<pinned_resource>)
  {
    test::skip_if_unsupported_memory_pool<pinned_resource>();
  }

  pinned_resource res = get_resource<pinned_resource>();
  cuda::stream stream{cuda::device_ref{0}}; // NOLINT(misc-const-correctness)

  { // allocate_sync / deallocate_sync
    auto* ptr = res.allocate_sync(42);
    static_assert(cuda::std::is_same_v<decltype(ptr), void*>);
    ensure_pinned_ptr(ptr);

    res.deallocate_sync(ptr, 42);
  }

  { // allocate_sync / deallocate_sync with alignment
    auto* ptr = res.allocate_sync(42, 4);
    static_assert(cuda::std::is_same_v<decltype(ptr), void*>);
    ensure_pinned_ptr(ptr);

    res.deallocate_sync(ptr, 42, 4);
  }

  if constexpr (cuda::mr::resource<pinned_resource>)
  {
    { // allocate / deallocate
      auto* ptr = res.allocate(stream, 42);
      static_assert(cuda::std::is_same_v<decltype(ptr), void*>);

      stream.sync();
      ensure_pinned_ptr(ptr);

      res.deallocate(stream, ptr, 42);
    }

    { // allocate / deallocate with alignment
      auto* ptr = res.allocate(stream, 42, 4);
      static_assert(cuda::std::is_same_v<decltype(ptr), void*>);

      stream.sync();
      ensure_pinned_ptr(ptr);

      res.deallocate(stream, ptr, 42, 4);
    }
  }

#if _CCCL_HAS_EXCEPTIONS()
  {
    const char* error_msg =
      cuda::std::is_same_v<pinned_resource, cuda::mr::legacy_pinned_memory_resource>
        ? "Invalid alignment passed to legacy_pinned_memory_resource::allocate_sync."
        : "Invalid alignment passed to __memory_pool_base::allocate_sync.";

    { // allocate_sync with zero alignment
      REQUIRE_THROWS_MATCHES(
        res.allocate_sync(5, 0), ::std::invalid_argument, Catch::Matchers::ExceptionMessageMatcher(error_msg));
    }

    { // allocate_sync with too small alignment
      REQUIRE_THROWS_MATCHES(
        res.allocate_sync(5, 42), ::std::invalid_argument, Catch::Matchers::ExceptionMessageMatcher(error_msg));
    }

    { // allocate_sync with non matching alignment
      REQUIRE_THROWS_MATCHES(
        res.allocate_sync(5, 1337), ::std::invalid_argument, Catch::Matchers::ExceptionMessageMatcher(error_msg));
    }
  }

  if constexpr (cuda::mr::resource<pinned_resource>)
  {
    const char* error_msg =
      cuda::std::is_same_v<pinned_resource, cuda::mr::legacy_pinned_memory_resource>
        ? "Invalid alignment passed to legacy_pinned_memory_resource::allocate."
        : "Invalid alignment passed to __memory_pool_base::allocate.";

    { // allocate_sync with zero alignment
      REQUIRE_THROWS_MATCHES(
        res.allocate(stream, 5, 0), ::std::invalid_argument, Catch::Matchers::ExceptionMessageMatcher(error_msg));
    }

    { // allocate with too small alignment
      REQUIRE_THROWS_MATCHES(
        res.allocate(stream, 5, 42), ::std::invalid_argument, Catch::Matchers::ExceptionMessageMatcher(error_msg));
    }

    { // allocate with non matching alignment
      REQUIRE_THROWS_MATCHES(
        res.allocate(stream, 5, 1337), ::std::invalid_argument, Catch::Matchers::ExceptionMessageMatcher(error_msg));
    }
  }
#endif // _CCCL_HAS_EXCEPTIONS()
}

// test for cccl#2214: https://github.com/NVIDIA/cccl/issues/2214
struct derived_pinned_resource : cuda::mr::legacy_pinned_memory_resource
{
  using legacy_pinned_memory_resource::legacy_pinned_memory_resource;
};
static_assert(cuda::mr::synchronous_resource<derived_pinned_resource>);

C2H_CCCLRT_TEST_LIST("pinned_memory_resource comparison", "[memory_resource]", TEST_TYPES)
{
  using pinned_resource = TestType;
  if constexpr (test::is_memory_pool_type<pinned_resource>)
  {
    test::skip_if_unsupported_memory_pool<pinned_resource>();
  }

  const pinned_resource first = get_resource<pinned_resource>();
  { // comparison against a plain pinned_memory_resource
    const pinned_resource second = get_resource<pinned_resource>();
    CHECK((first == second));
    CHECK(!(first != second));
  }

  { // comparison against a pinned_memory_resource wrapped inside a synchronous_resource_ref<device_accessible>
    pinned_resource second = get_resource<pinned_resource>();
    cuda::mr::synchronous_resource_ref<::cuda::mr::device_accessible> const second_ref{second};

    CHECK((first == second_ref));
    CHECK(!(first != second_ref));
    CHECK((second_ref == first));
    CHECK(!(second_ref != first));
  }

  if constexpr (cuda::mr::resource<pinned_resource>)
  { // comparison against a pinned_memory_resource wrapped inside a resource_ref
    pinned_resource second = get_resource<pinned_resource>();
    const cuda::mr::resource_ref<::cuda::mr::device_accessible> second_ref{second};

    CHECK((first == second_ref));
    CHECK(!(first != second_ref));
    CHECK((second_ref == first));
    CHECK(!(second_ref != first));
  }
}

#if _CCCL_CTK_AT_LEAST(12, 9)
C2H_CCCLRT_TEST("pinned_memory_resource async.deallocate_sync", "[memory_resource]")
{
  test::skip_if_unsupported_memory_pool<cuda::pinned_memory_pool_ref>();

  cuda::pinned_memory_pool_ref resource = cuda::pinned_default_memory_pool();
  test_deallocate_async(resource);
}
#endif // _CCCL_CTK_AT_LEAST(12, 9)
