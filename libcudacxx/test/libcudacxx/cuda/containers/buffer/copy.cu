//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__memory_resource/shared_resource.h>
#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/__type_traits/type_set.h>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/iterator>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <vector>

#include <testing.cuh>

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

namespace
{
__global__ void buffer_copy_fill_kernel(int* ptr, size_t n, int val)
{
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
  {
    ptr[idx] = val;
  }
}
} // namespace

C2H_CCCLRT_TEST("cuda::buffer copies preserve stream ordering", "[container][buffer]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  auto device_mr = cuda::device_default_memory_pool(cuda::device_ref{0});

  constexpr int old_val       = 0x11111111;
  constexpr int new_val       = 0x22222222;
  constexpr auto gate_timeout = std::chrono::seconds{2};

  // Test both <= 128 KiB and > 128 KiB copy sizes to cover both overlap-flag branches.
  const size_t count = GENERATE(size_t{16}, size_t{40000});

  // Warm up the pool so allocations during the test hit cached pool memory.
  {
    const cuda::device_buffer<int> warmup{stream, device_mr, count, cuda::no_init};
    stream.sync();
  }

  SECTION("Device buffer copy constructor and make_buffer")
  {
    cuda::device_buffer<int> dev_src{stream, device_mr, count, cuda::no_init};
    std::vector<int> host_out_ctor(count, 0);
    std::vector<int> host_out_make(count, 0);

    const unsigned int blocks = static_cast<unsigned int>((count + 255) / 256);
    {
      const cuda::__ensure_current_context guard{cuda::device_ref{0}};
      buffer_copy_fill_kernel<<<blocks, 256, 0, stream.get()>>>(dev_src.data(), count, old_val);
      CHECK(cudaGetLastError() == cudaSuccess);
    }

    std::promise<void> gate;
    auto fut = gate.get_future().share();
    std::atomic<bool> woke_by_signal{false};

    cuda::host_launch(stream, [fut, gate_timeout, &woke_by_signal] {
      woke_by_signal.store(fut.wait_for(gate_timeout) == std::future_status::ready, std::memory_order_relaxed);
    });

    {
      const cuda::__ensure_current_context guard{cuda::device_ref{0}};
      buffer_copy_fill_kernel<<<blocks, 256, 0, stream.get()>>>(dev_src.data(), count, new_val);
      CHECK(cudaGetLastError() == cudaSuccess);
    }

    const cuda::device_buffer<int> copied_ctor{dev_src};
    const auto copied_make = cuda::make_buffer(stream, device_mr, dev_src);
    gate.set_value();

    cuda::copy_bytes(stream, copied_ctor, host_out_ctor);
    cuda::copy_bytes(stream, copied_make, host_out_make);
    stream.sync();

    CHECK(woke_by_signal.load(std::memory_order_relaxed));
    CHECK(host_out_ctor.front() == new_val);
    CHECK(host_out_ctor.back() == new_val);
    CHECK(host_out_make.front() == new_val);
    CHECK(host_out_make.back() == new_val);
  }

#if _CCCL_CTK_AT_LEAST(12, 9)
  if (cuda::__is_host_memory_pool_supported())
  {
    SECTION("Pinned host buffer to device buffer")
    {
      auto pin_src = cuda::make_pinned_buffer<int>(stream, count, old_val);
      std::vector<int> host_out(count, 0);
      stream.sync();

      std::promise<void> gate;
      auto fut = gate.get_future().share();
      std::atomic<bool> woke_by_signal{false};

      cuda::host_launch(stream, [fut, gate_timeout, &woke_by_signal, &pin_src, count, new_val] {
        woke_by_signal.store(fut.wait_for(gate_timeout) == std::future_status::ready, std::memory_order_relaxed);
        std::fill(pin_src.data(), pin_src.data() + count, new_val);
      });

      const cuda::device_buffer<int> dev_copy{stream, device_mr, pin_src};
      gate.set_value();

      cuda::copy_bytes(stream, dev_copy, host_out);
      stream.sync();

      CHECK(woke_by_signal.load(std::memory_order_relaxed));
      CHECK(host_out.front() == new_val);
      CHECK(host_out.back() == new_val);
    }
  }
#endif // _CCCL_CTK_AT_LEAST(12, 9)

#if _CCCL_CTK_AT_LEAST(13, 0)
  if (test::cuda_driver_version() >= 13000)
  {
    if (cuda::__is_host_memory_pool_supported())
    {
      SECTION("Pinned and pageable sources to pinned buffer stay async and stream-ordered")
      {
        auto pinned_mr = cuda::pinned_default_memory_pool();
        auto pin_src   = cuda::make_pinned_buffer<int>(stream, count, old_val);
        std::vector<int> page_src(count, old_val);
        stream.sync();

        std::promise<void> gate;
        auto fut = gate.get_future().share();
        std::atomic<bool> woke_by_signal{false};

        cuda::host_launch(stream, [fut, gate_timeout, &woke_by_signal, &pin_src, &page_src, count, new_val] {
          woke_by_signal.store(fut.wait_for(gate_timeout) == std::future_status::ready, std::memory_order_relaxed);
          std::fill(pin_src.data(), pin_src.data() + count, new_val);
          std::fill(page_src.begin(), page_src.end(), new_val);
        });

        const auto pin_from_pin  = cuda::make_buffer(stream, pinned_mr, pin_src);
        const auto pin_from_page = cuda::make_pinned_buffer<int>(stream, page_src);
        gate.set_value();
        stream.sync();

        CHECK(woke_by_signal.load(std::memory_order_relaxed));
        CHECK(pin_from_pin.get_unsynchronized(0) == new_val);
        CHECK(pin_from_pin.get_unsynchronized(count - 1) == new_val);
        CHECK(pin_from_page.get_unsynchronized(0) == new_val);
        CHECK(pin_from_page.get_unsynchronized(count - 1) == new_val);
      }
    }

    SECTION("Pageable host range to device buffer")
    {
      std::vector<int> host_src(count, old_val);
      std::vector<int> host_out(count, 0);

      cuda::host_launch(stream, [&host_src, new_val] {
        std::this_thread::sleep_for(std::chrono::milliseconds{5});
        std::fill(host_src.begin(), host_src.end(), new_val);
      });

      const cuda::device_buffer<int> dev_buf{stream, device_mr, host_src};
      cuda::copy_bytes(stream, dev_buf, host_out);
      stream.sync();

      CHECK(host_out.front() == new_val);
      CHECK(host_out.back() == new_val);
    }
  }
#endif // _CCCL_CTK_AT_LEAST(13, 0)
}

C2H_CCCLRT_TEST("cuda::buffer copies work on default, legacy, and per-thread streams", "[container][buffer]")
{
  const cuda::__ensure_current_context guard{cuda::device_ref{0}};
  auto device_mr = cuda::device_default_memory_pool(cuda::device_ref{0});
  const cuda::std::array<int, 6> input{1, 42, 1337, 0, 12, -1};

  for (const cudaStream_t raw_stream : {cudaStream_t{nullptr}, cudaStreamLegacy, cudaStreamPerThread})
  {
    const cuda::stream_ref stream{raw_stream};

    const cuda::device_buffer<int> from_range{stream, device_mr, input};
    CHECK(equal_range(from_range));

    const cuda::device_buffer<int> from_copy{from_range};
    CHECK(equal_range(from_copy));

    const auto from_make = cuda::make_buffer(stream, device_mr, from_range);
    CHECK(equal_range(from_make));

    const cuda::device_buffer<int> empty_src{stream, device_mr};
    const auto empty_copy = cuda::make_buffer(stream, device_mr, empty_src);
    CHECK(empty_copy.empty());
    CHECK(empty_copy.data() == nullptr);
  }
}

C2H_CCCLRT_TEST("cuda::buffer copies succeed during CUDA stream capture", "[container][buffer]")
{
  const cuda::__ensure_current_context guard{cuda::device_ref{0}};
  const cuda::stream stream{cuda::device_ref{0}};
  auto device_mr = cuda::device_default_memory_pool(cuda::device_ref{0});
  const cuda::std::array<int, 6> input{1, 42, 1337, 0, 12, -1};

  const cuda::device_buffer<int> src{stream, device_mr, input};
  cuda::device_buffer<int> dst_from_make{stream, device_mr, input.size(), cuda::no_init};
  cuda::device_buffer<int> dst_from_ctor{stream, device_mr, input.size(), cuda::no_init};
  stream.sync();

  for (const cudaStreamCaptureMode mode : {cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal})
  {
    cuda::fill_bytes(stream, dst_from_make, 0);
    cuda::fill_bytes(stream, dst_from_ctor, 0);
    stream.sync();

    REQUIRE(cudaStreamBeginCapture(stream.get(), mode) == cudaSuccess);
    {
      const auto captured_make = cuda::make_buffer(stream, device_mr, src);
      const cuda::device_buffer<int> captured_ctor{captured_make};
      cuda::copy_bytes(stream, captured_make, dst_from_make);
      cuda::copy_bytes(stream, captured_ctor, dst_from_ctor);
    }
    cudaGraph_t graph = nullptr;
    REQUIRE(cudaStreamEndCapture(stream.get(), &graph) == cudaSuccess);
    REQUIRE(graph != nullptr);

    cudaGraphExec_t exec = nullptr;
    REQUIRE(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    REQUIRE(cudaGraphLaunch(exec, stream.get()) == cudaSuccess);
    stream.sync();

    CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
    CHECK(cudaGraphDestroy(graph) == cudaSuccess);

    CHECK(equal_range(dst_from_make));
    CHECK(equal_range(dst_from_ctor));
  }
}
