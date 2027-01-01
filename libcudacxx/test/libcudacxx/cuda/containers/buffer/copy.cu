//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__container/empty_like.h>
#include <cuda/__memory_resource/shared_resource.h>
#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/__type_traits/type_set.h>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/iterator>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <testing.cuh>

#include <test_resources.h>

#include "helper.h"
#include "test_resources.h"

template <class T1, class T2, class... PropertiesSuperSet, class... PropertiesSubset>
constexpr bool is_matching_buffer(const cuda::buffer<T1, PropertiesSuperSet...>&,
                                  const cuda::buffer<T2, PropertiesSubset...>&) noexcept
{
  return ::cuda::std::__type_set_contains_v<::cuda::std::__make_type_set<PropertiesSuperSet...>, PropertiesSubset...>
      && ::cuda::std::is_same_v<T1, T2>;
}

C2H_CCCLRT_TEST("cuda::buffer make_buffer", "[container][buffer]", test_types)
{
  using Buffer   = c2h::get<0, TestType>;
  using Resource = typename extract_properties<Buffer>::resource;
  using T        = typename Buffer::value_type;

  if (!extract_properties<Buffer>::is_resource_supported())
  {
    return;
  }

  const cuda::stream stream{cuda::device_ref{0}};
  Resource resource = extract_properties<Buffer>::get_resource();

  SECTION("Same resource and stream")
  {
    { // empty input
      const Buffer input{stream, resource};
      const Buffer buf = cuda::make_buffer(input.stream(), input.memory_resource(), input);
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // non-empty input
      const Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      const Buffer buf = cuda::make_buffer(input.stream(), input.memory_resource(), input);
      CHECK(!buf.empty());
      CHECK(equal_range(buf));
    }

    { // empty input
      const Buffer input{stream, resource};
      const Buffer buf = cuda::make_buffer(input.stream(), input.memory_resource(), input);
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // non-empty input
      const Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      const Buffer buf = cuda::make_buffer(input.stream(), input.memory_resource(), input);
      CHECK(!buf.empty());
      CHECK(equal_range(buf));
    }
  }

  SECTION("Different stream")
  {
    const cuda::stream other_stream{cuda::device_ref{0}};
    { // empty input
      const Buffer input{stream, resource};
      const Buffer buf = cuda::make_buffer(other_stream, input.memory_resource(), input);
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // non-empty input
      const Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      const Buffer buf = cuda::make_buffer(other_stream, input.memory_resource(), input);
      CHECK(!buf.empty());
      CHECK(equal_range(buf));
    }
  }

  SECTION("Different resource and stream")
  {
    const cuda::stream other_stream{cuda::device_ref{0}};
    { // empty input
      const Buffer input{stream, resource};
      auto buf = cuda::make_buffer(other_stream, resource, input);
      static_assert(is_matching_buffer(buf, input));
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // non-empty input
      const Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      const auto buf = cuda::make_buffer(other_stream, resource, input);
      static_assert(is_matching_buffer(buf, input));
      CHECK(!buf.empty());
      CHECK(equal_range(buf));
    }
  }

  SECTION("Different resource, same stream")
  {
    { // empty input
      const Buffer input{stream, resource};
      const auto buf = cuda::make_buffer(stream, resource, input);
      static_assert(is_matching_buffer(buf, input));
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // non-empty input
      const Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      const auto buf = cuda::make_buffer(stream, resource, input);
      static_assert(is_matching_buffer(buf, input));
      CHECK(!buf.empty());
      CHECK(equal_range(buf));
    }

    { // empty input
      const Buffer input{stream, resource};
      const auto buf = cuda::make_buffer(stream, resource, input);
      static_assert(is_matching_buffer(buf, input));
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // non-empty input
      const Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      const auto buf = cuda::make_buffer(stream, resource, input);
      static_assert(is_matching_buffer(buf, input));
      CHECK(!buf.empty());
      CHECK(equal_range(buf));
    }
  }
}

C2H_CCCLRT_TEST("cuda::buffer __empty_like", "[container][buffer]", test_types)
{
  using Buffer   = c2h::get<0, TestType>;
  using Resource = typename extract_properties<Buffer>::resource;
  using T        = typename Buffer::value_type;

  if (!extract_properties<Buffer>::is_resource_supported())
  {
    return;
  }

  const cuda::stream stream{cuda::device_ref{0}};
  const cuda::stream other_stream{cuda::device_ref{0}};
  const cuda::stream_ref stream_ref{stream};
  const cuda::stream_ref other_stream_ref{other_stream};
  const Resource resource = extract_properties<Buffer>::get_resource();

  { // matching size
    const Buffer input{stream_ref, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
    const auto buf = cuda::__empty_like(other_stream_ref, input);

    static_assert(cuda::std::is_same_v<cuda::std::remove_cv_t<decltype(buf)>, Buffer>);
    CCCLRT_CHECK(buf.size() == input.size());
    CCCLRT_CHECK(buf.stream() == other_stream_ref);
    CCCLRT_CHECK(buf.memory_resource() == input.memory_resource());
    CCCLRT_CHECK(buf.alignment() == input.alignment());
    CCCLRT_CHECK(cuda::allocation_alignment(buf) == cuda::allocation_alignment(input));
    CCCLRT_CHECK(buf.data() != nullptr);
    CCCLRT_CHECK(buf.data() != input.data());
    CCCLRT_CHECK(is_pointer_aligned(buf.data(), input.alignment()));
  }

  { // explicit size
    const Buffer input{stream_ref, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
    const auto buf = cuda::__empty_like(other_stream_ref, input, 3);

    static_assert(cuda::std::is_same_v<cuda::std::remove_cv_t<decltype(buf)>, Buffer>);
    CCCLRT_CHECK(buf.size() == 3);
    CCCLRT_CHECK(buf.stream() == other_stream_ref);
    CCCLRT_CHECK(buf.memory_resource() == input.memory_resource());
    CCCLRT_CHECK(buf.alignment() == input.alignment());
    CCCLRT_CHECK(buf.data() != nullptr);
    CCCLRT_CHECK(buf.data() != input.data());
    CCCLRT_CHECK(is_pointer_aligned(buf.data(), input.alignment()));
  }

  { // explicit zero size
    const Buffer input{stream_ref, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
    const auto buf = cuda::__empty_like(other_stream_ref, input, 0);

    static_assert(cuda::std::is_same_v<cuda::std::remove_cv_t<decltype(buf)>, Buffer>);
    CCCLRT_CHECK(buf.empty());
    CCCLRT_CHECK(buf.data() == nullptr);
    CCCLRT_CHECK(buf.stream() == other_stream_ref);
    CCCLRT_CHECK(buf.memory_resource() == input.memory_resource());
    CCCLRT_CHECK(buf.alignment() == input.alignment());
  }

  { // custom allocation alignment
    const ::cuda::std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment / 2;
    const auto env                      = ::cuda::std::execution::prop{::cuda::allocation_alignment, alignment};
    const Buffer input{stream_ref, resource, 5, cuda::no_init, env};
    const auto buf = cuda::__empty_like(other_stream_ref, input, 7);

    static_assert(cuda::std::is_same_v<cuda::std::remove_cv_t<decltype(buf)>, Buffer>);
    CCCLRT_CHECK(buf.size() == 7);
    CCCLRT_CHECK(buf.stream() == other_stream_ref);
    CCCLRT_CHECK(buf.memory_resource() == input.memory_resource());
    CCCLRT_CHECK(buf.alignment() == alignment);
    CCCLRT_CHECK(cuda::allocation_alignment(buf) == alignment);
    CCCLRT_CHECK(is_pointer_aligned(buf.data(), alignment));
  }
}

C2H_CCCLRT_TEST("make_buffer variants", "[container][buffer]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  const cuda::buffer<int, cuda::mr::device_accessible, other_property> input{
    stream, cuda::device_default_memory_pool(cuda::device_ref{0}), {1, 42, 1337, 0, 12, -1}};

  // straight from a resource
  auto buf = cuda::make_buffer(input.stream(), cuda::device_default_memory_pool(cuda::device_ref{0}), input);
  CHECK(equal_range(buf));
  // nvcc requires typename for these nested types of deduced buffer variables.
  // NOLINTBEGIN(readability-redundant-typename)
  static_assert(
    ::cuda::mr::synchronous_resource_with<typename decltype(buf)::__resource_t, cuda::mr::device_accessible>);
  static_assert(
    !::cuda::mr::synchronous_resource_with<typename decltype(buf)::__resource_t, cuda::mr::host_accessible>);
  static_assert(!::cuda::mr::synchronous_resource_with<typename decltype(buf)::__resource_t, other_property>);
  // NOLINTEND(readability-redundant-typename)

  auto buf2 = cuda::make_buffer<int, cuda::mr::device_accessible>(
    input.stream(), cuda::device_default_memory_pool(cuda::device_ref{0}), input);
  CHECK(equal_range(buf2));
  // nvcc requires typename for these nested types of deduced buffer variables.
  // NOLINTBEGIN(readability-redundant-typename)
  static_assert(
    ::cuda::mr::synchronous_resource_with<typename decltype(buf2)::__resource_t, cuda::mr::device_accessible>);
  static_assert(!::cuda::mr::synchronous_resource_with<typename decltype(buf2)::__resource_t, other_property>);
  static_assert(
    !::cuda::mr::synchronous_resource_with<typename decltype(buf2)::__resource_t, cuda::mr::host_accessible>);
  // NOLINTEND(readability-redundant-typename)

  // from any resource
  auto any_res = cuda::mr::any_resource<cuda::mr::device_accessible, other_property>(
    cuda::device_default_memory_pool(cuda::device_ref{0}));
  auto buf3 = cuda::make_buffer(input.stream(), any_res, input);
  CHECK(equal_range(buf3));
  // nvcc requires typename for these nested types of deduced buffer variables.
  // NOLINTBEGIN(readability-redundant-typename)
  static_assert(
    ::cuda::mr::synchronous_resource_with<typename decltype(buf3)::__resource_t, cuda::mr::device_accessible>);
  static_assert(::cuda::mr::synchronous_resource_with<typename decltype(buf3)::__resource_t, other_property>);
  static_assert(
    !::cuda::mr::synchronous_resource_with<typename decltype(buf3)::__resource_t, cuda::mr::host_accessible>);
  // NOLINTEND(readability-redundant-typename)

  auto buf4 = cuda::make_buffer<int, cuda::mr::device_accessible>(input.stream(), any_res, input);
  CHECK(equal_range(buf4));
  // nvcc requires typename for these nested types of deduced buffer variables.
  // NOLINTBEGIN(readability-redundant-typename)
  static_assert(
    ::cuda::mr::synchronous_resource_with<typename decltype(buf4)::__resource_t, cuda::mr::device_accessible>);
  static_assert(!::cuda::mr::synchronous_resource_with<typename decltype(buf4)::__resource_t, other_property>);
  static_assert(
    !::cuda::mr::synchronous_resource_with<typename decltype(buf4)::__resource_t, cuda::mr::host_accessible>);
  // NOLINTEND(readability-redundant-typename)

  // from a resource reference
  auto res_ref = cuda::mr::resource_ref<cuda::mr::device_accessible, other_property>{any_res};
  auto buf5    = cuda::make_buffer(input.stream(), res_ref, input);
  CHECK(equal_range(buf5));
  // nvcc requires typename for these nested types of deduced buffer variables.
  // NOLINTBEGIN(readability-redundant-typename)
  static_assert(
    ::cuda::mr::synchronous_resource_with<typename decltype(buf5)::__resource_t, cuda::mr::device_accessible>);
  static_assert(::cuda::mr::synchronous_resource_with<typename decltype(buf5)::__resource_t, other_property>);
  static_assert(
    !::cuda::mr::synchronous_resource_with<typename decltype(buf5)::__resource_t, cuda::mr::host_accessible>);
  // NOLINTEND(readability-redundant-typename)

  auto buf6 = cuda::make_buffer<int, cuda::mr::device_accessible>(input.stream(), res_ref, input);
  CHECK(equal_range(buf6));
  // nvcc requires typename for these nested types of deduced buffer variables.
  // NOLINTBEGIN(readability-redundant-typename)
  static_assert(
    ::cuda::mr::synchronous_resource_with<typename decltype(buf6)::__resource_t, cuda::mr::device_accessible>);
  static_assert(!::cuda::mr::synchronous_resource_with<typename decltype(buf6)::__resource_t, other_property>);
  static_assert(
    !::cuda::mr::synchronous_resource_with<typename decltype(buf6)::__resource_t, cuda::mr::host_accessible>);
  // NOLINTEND(readability-redundant-typename)

  auto shared_res =
    cuda::mr::make_shared_resource<cuda::device_memory_pool_ref>(cuda::device_default_memory_pool(cuda::device_ref{0}));
  auto buf7 = cuda::make_buffer(input.stream(), shared_res, input);
  CHECK(equal_range(buf7));
  // nvcc requires typename for these nested types of deduced buffer variables.
  // NOLINTBEGIN(readability-redundant-typename)
  static_assert(
    ::cuda::mr::synchronous_resource_with<typename decltype(buf7)::__resource_t, cuda::mr::device_accessible>);
  static_assert(!::cuda::mr::synchronous_resource_with<typename decltype(buf7)::__resource_t, other_property>);
  static_assert(
    !::cuda::mr::synchronous_resource_with<typename decltype(buf7)::__resource_t, cuda::mr::host_accessible>);
  // NOLINTEND(readability-redundant-typename)

  auto buf8 = cuda::make_buffer<int, cuda::mr::device_accessible>(input.stream(), shared_res, input);
  CHECK(equal_range(buf8));
  // nvcc requires typename for these nested types of deduced buffer variables.
  // NOLINTBEGIN(readability-redundant-typename)
  static_assert(
    ::cuda::mr::synchronous_resource_with<typename decltype(buf8)::__resource_t, cuda::mr::device_accessible>);
  static_assert(!::cuda::mr::synchronous_resource_with<typename decltype(buf8)::__resource_t, other_property>);
  static_assert(
    !::cuda::mr::synchronous_resource_with<typename decltype(buf8)::__resource_t, cuda::mr::host_accessible>);
  // NOLINTEND(readability-redundant-typename)
}

C2H_CCCLRT_TEST("cuda::buffer make_buffer uses the explicit device", "[container][buffer][multi_gpu]")
{
  if (cuda::devices.size() < 2)
  {
    return;
  }

  const cuda::device_ref current_device{0};
  const cuda::device_ref explicit_device{1};
  const cuda::stream explicit_device_stream{explicit_device};
  cuda::std::array<int, 6> input{1, 42, 1337, 0, 12, -1};

  {
    const cuda::__ensure_current_context guard{current_device};
    auto resource = cuda::device_default_memory_pool(explicit_device);
    const cuda::device_buffer<int> source{explicit_device_stream, resource, input};
    auto copy = cuda::make_buffer(explicit_device_stream, resource, source);

    CHECK(source.size() == input.size());
    CHECK(copy.size() == source.size());
    check_allocation_device(source, explicit_device);
    check_allocation_device(copy, explicit_device);
    CHECK(equal_range(source));
    CHECK(equal_range(copy));
  }

  explicit_device_stream.sync();
}

C2H_CCCLRT_TEST("cuda::buffer make_buffer copies between peer devices", "[container][buffer][multi_gpu]")
{
  // Cross-device copy coverage requires at least two GPUs.
  if (cuda::devices.size() < 2)
  {
    return;
  }

  const cuda::device_ref source_device{0};
  auto peers = source_device.peers();
  // This test exercises direct peer memory access; non-peer topologies have no legal device-to-device path to cover.
  if (peers.empty())
  {
    return;
  }

  const cuda::device_ref destination_device = peers.front();
  // Device buffers are allocated from stream-ordered memory pools.
  if (!source_device.attribute(cuda::device_attributes::memory_pools_supported)
      || !destination_device.attribute(cuda::device_attributes::memory_pools_supported))
  {
    return;
  }

  const cuda::stream source_stream{source_device};
  const cuda::stream destination_stream{destination_device};
  cuda::device_memory_pool source_pool{source_device};
  cuda::device_memory_pool destination_pool{destination_device};
  source_pool.enable_access_from(destination_device);
  REQUIRE(source_pool.is_accessible_from(destination_device));
  auto source_resource      = source_pool.as_ref();
  auto destination_resource = destination_pool.as_ref();

  {
    const cuda::device_buffer<int> source{source_stream, source_resource, compare_data_initializer_list};
    destination_stream.wait(source_stream);
    auto copy = cuda::make_buffer(destination_stream, destination_resource, source);

    CHECK(source.size() == cuda::std::size(compare_data_initializer_list));
    CHECK(copy.size() == source.size());
    check_allocation_device(source, source_device);
    check_allocation_device(copy, destination_device);
    CHECK(equal_range(source));
    CHECK(equal_range(copy));
  }

  source_stream.sync();
  destination_stream.sync();
}

C2H_CCCLRT_TEST("make_buffer with legacy resource", "[container][buffer]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  auto resource = cuda::mr::legacy_pinned_memory_resource{};
  const cuda::buffer<int, cuda::mr::host_accessible> input{stream, resource, {1, 42, 1337, 0, 12, -1}};
  auto buf = cuda::make_buffer(input.stream(), resource, input);
  CHECK(equal_range(buf));
}
