//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/execution>
#include <cuda/std/initializer_list>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cstdint>
#include <vector>

#include <test_resources.h>
#include <testing.cuh>

#include "helper.h"
#include "types.h" // IWYU pragma: keep

// Checks if the offsetting resource wrapper correctly got passed the alignment by the buffer constructor.
template <typename T>
bool check_offseted_pointer(const T* ptr)
{
  return (ptr != nullptr)
      && (reinterpret_cast<std::uintptr_t>(ptr) % cuda::mr::default_cuda_malloc_alignment == alignof(T));
}

template <typename T>
bool check_offseted_pointer_with_alignment(const T* ptr, ::cuda::std::size_t alignment)
{
  return (ptr != nullptr)
      && (reinterpret_cast<std::uintptr_t>(ptr) % cuda::mr::default_cuda_malloc_alignment == alignment);
}

template <class T, class Source, class = void>
inline constexpr bool can_make_buffer_from = false;

template <class T, class Source>
inline constexpr bool can_make_buffer_from<
  T,
  Source,
  cuda::std::void_t<decltype(cuda::make_buffer<T>(cuda::std::declval<cuda::stream_ref>(),
                                                  cuda::std::declval<cuda::mr::legacy_pinned_memory_resource>(),
                                                  cuda::std::declval<Source>())),
                    decltype(cuda::make_buffer<T, cuda::mr::device_accessible>(
                      cuda::std::declval<cuda::stream_ref>(),
                      cuda::std::declval<cuda::mr::legacy_pinned_memory_resource>(),
                      cuda::std::declval<Source>()))>> = true;

C2H_CCCLRT_TEST("cuda::buffer constructors", "[container][buffer]", test_types)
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

  SECTION("Construction with explicit size")
  {
    { // from stream and resource, no allocation
      const Buffer buf{stream, resource};
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    {
      const auto buf = cuda::make_buffer<T>(stream, resource);
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    {
      const auto buf = cuda::make_buffer(stream, extract_properties<Buffer>::get_resource(), 0, T{42});
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    {
      const auto buf = cuda::make_buffer(stream, extract_properties<Buffer>::get_resource(), 5, T{42});
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(buf.size() == 5);
      CHECK(equal_size_value(buf, 5, T(42)));
    }
  }

  { // from size with no_init, no allocation
    SECTION("from size with no_init, no allocation")
    {
      const Buffer buf{stream, resource, 0, cuda::no_init};
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }
    {
      const auto buf = cuda::make_buffer<T>(stream, resource, 0, cuda::no_init);
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // from size with no_init
      const Buffer buf{stream, resource, 5, cuda::no_init};
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(buf.size() == 5);
    }
    {
      const auto buf = cuda::make_buffer<T>(stream, resource, 5, cuda::no_init);
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(buf.size() == 5);
    }

    { // from size with no_init and allocation_alignment env (offset_by_alignment_resource verifies alignment)
      const ::cuda::std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment / 2;
      const auto env                      = ::cuda::std::execution::prop{::cuda::allocation_alignment, alignment};
      const Buffer buf{stream, resource, 5, cuda::no_init, env};
      CHECK(check_offseted_pointer_with_alignment(buf.data(), alignment));
      CHECK(buf.alignment() == alignment);
      CHECK(cuda::allocation_alignment(buf) == alignment);
      CHECK(buf.size() == 5);
    }

    { // from size with value and allocation_alignment env
      const ::cuda::std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment / 2;
      const auto env                      = ::cuda::std::execution::prop{::cuda::allocation_alignment, alignment};
      const auto buf                      = cuda::make_buffer(stream, resource, 5, T{42}, env);
      const auto made = cuda::make_buffer<T, cuda::mr::device_accessible>(stream, resource, 5, T{42}, env);
      CHECK(check_offseted_pointer_with_alignment(buf.data(), alignment));
      CHECK(buf.alignment() == alignment);
      CHECK(equal_size_value(buf, 5, T(42)));
      CHECK(check_offseted_pointer_with_alignment(made.data(), alignment));
      CHECK(made.alignment() == alignment);
      CHECK(equal_size_value(made, 5, T(42)));
    }
  }

  SECTION("Construction from iterators")
  {
    const cuda::std::array<T, 6> input{T(1), T(42), T(1337), T(0), T(12), T(-1)};
    { // can be constructed from two equal input iterators
      Buffer buf(stream, resource, input.begin(), input.begin());
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }
    {
      const auto buf = cuda::make_buffer<T>(stream, resource, input.begin(), input.begin());
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // can be constructed from two input iterators
      Buffer buf(stream, resource, input.begin(), input.end());
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(buf.size() == 6);
      CHECK(equal_range(buf));
    }
    {
      const auto buf = cuda::make_buffer<T>(stream, resource, input.begin(), input.end());
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(buf.size() == 6);
      CHECK(equal_range(buf));
    }
  }

  SECTION("Construction from range")
  {
    { // can be constructed from an empty random access range
      Buffer buf(stream, resource, cuda::std::array<T, 0>{});
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }
    {
      const auto buf = cuda::make_buffer<T>(stream, resource, cuda::std::array<T, 0>{});
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // can be constructed from a non-empty random access range
      Buffer buf(stream, resource, cuda::std::array<T, 6>{T(1), T(42), T(1337), T(0), T(12), T(-1)});
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(!buf.empty());
      CHECK(equal_range(buf));
    }
    {
      const auto buf =
        cuda::make_buffer<T>(stream, resource, cuda::std::array<T, 6>{T(1), T(42), T(1337), T(0), T(12), T(-1)});
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(!buf.empty());
      CHECK(equal_range(buf));
    }
  }

  SECTION("Construction from initializer_list")
  {
    using List      = cuda::std::initializer_list<T>;
    using OtherT    = cuda::std::conditional_t<cuda::std::is_same_v<T, int>, unsigned int, int>;
    using OtherList = cuda::std::initializer_list<OtherT>;
    static_assert(cuda::std::is_constructible_v<Buffer, cuda::stream_ref, Resource&, List>);
    static_assert(cuda::std::is_constructible_v<Buffer, cuda::stream_ref, Resource&, List&>);
    static_assert(cuda::std::is_constructible_v<Buffer, cuda::stream_ref, Resource&, const List&>);
    static_assert(cuda::std::is_constructible_v<Buffer, cuda::stream_ref, Resource&, const List&&>);
    static_assert(!cuda::std::is_constructible_v<Buffer, cuda::stream_ref, Resource&, OtherList>);
    static_assert(!cuda::std::is_constructible_v<Buffer, cuda::stream_ref, Resource&, OtherList&>);
    static_assert(!cuda::std::is_constructible_v<Buffer, cuda::stream_ref, Resource&, const OtherList&>);
    static_assert(!cuda::std::is_constructible_v<Buffer, cuda::stream_ref, Resource&, const OtherList&&>);
    static_assert(can_make_buffer_from<T, List>);
    static_assert(can_make_buffer_from<T, List&>);
    static_assert(can_make_buffer_from<T, const List&>);
    static_assert(can_make_buffer_from<T, const List&&>);
    static_assert(!can_make_buffer_from<T, OtherList>);
    static_assert(!can_make_buffer_from<T, OtherList&>);
    static_assert(!can_make_buffer_from<T, const OtherList&>);
    static_assert(!can_make_buffer_from<T, const OtherList&&>);

    { // can be constructed from an empty initializer_list
      const cuda::std::initializer_list<T> input{};
      Buffer buf(stream, resource, input);
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }
    {
      const auto buf = cuda::make_buffer(stream, resource, cuda::std::initializer_list<T>{});
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
    }

    { // can be constructed from a non-empty initializer_list
      const cuda::std::initializer_list<T> input{T(1), T(42), T(1337), T(0), T(12), T(-1)};
      Buffer buf(stream, resource, input);
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(buf.size() == 6);
      CHECK(equal_range(buf));
    }
    {
      const auto buf =
        cuda::make_buffer(stream, resource, cuda::std::initializer_list<T>{T(1), T(42), T(1337), T(0), T(12), T(-1)});
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(buf.size() == 6);
      CHECK(equal_range(buf));
    }
    {
      const auto buf = cuda::make_buffer<T>(stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)});
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(buf.size() == 6);
      CHECK(equal_range(buf));
    }
    {
      const ::cuda::std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment / 2;
      const auto env                      = ::cuda::std::execution::prop{::cuda::allocation_alignment, alignment};
      const auto buf = cuda::make_buffer<T>(stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}, env);
      CHECK(check_offseted_pointer_with_alignment(buf.data(), alignment));
      CHECK(buf.alignment() == alignment);
      CHECK(cuda::allocation_alignment(buf) == alignment);
      CHECK(buf.size() == 6);
      CHECK(equal_range(buf));
    }
  }

  SECTION("Initializer list source lifetime")
  {
    const auto alignment = cuda::mr::default_cuda_malloc_alignment / 2;
    const auto env       = cuda::std::execution::prop{cuda::allocation_alignment, alignment};

    // Each source expires before equal_range synchronizes the stream.
    {
      const auto buf = [&] {
        return Buffer{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}, env};
      }();
      CHECK(buf.alignment() == alignment);
      CHECK(equal_range(buf));
    }
    {
      const auto buf = [&] {
        // Keep this list mutable to cover a non-const rvalue source.
        cuda::std::initializer_list<T> input{T(1), T(42), T(1337), T(0), T(12), T(-1)}; // NOLINT(misc-const-correctness)
        return Buffer{stream, resource, cuda::std::move(input), env};
      }();
      CHECK(buf.alignment() == alignment);
      CHECK(equal_range(buf));
    }
    {
      const auto buf = [&] {
        const cuda::std::initializer_list<T> input{T(1), T(42), T(1337), T(0), T(12), T(-1)};
        return cuda::make_buffer<T>(stream, resource, cuda::std::move(input), env);
      }();
      CHECK(buf.alignment() == alignment);
      CHECK(equal_range(buf));
    }
    {
      const auto buf = [&] {
        return cuda::make_buffer<T, cuda::mr::device_accessible>(
          stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}, env);
      }();
      CHECK(buf.alignment() == alignment);
      CHECK(equal_range(buf));
    }
    {
      const cuda::std::initializer_list<T> input{T(1), T(42), T(1337), T(0), T(12), T(-1)};
      const Buffer buf{stream, resource, input};
      const auto made = cuda::make_buffer<T>(stream, resource, input);
      CHECK(equal_range(buf));
      CHECK(equal_range(made));
    }
    {
      const Buffer buf{stream, resource, cuda::std::initializer_list<T>{}, env};
      const auto made = cuda::make_buffer<T, cuda::mr::device_accessible>(stream, resource, {}, env);
      CHECK(buf.empty());
      CHECK(buf.data() == nullptr);
      CHECK(buf.alignment() == alignment);
      CHECK(made.empty());
      CHECK(made.data() == nullptr);
      CHECK(made.alignment() == alignment);
    }
  }

  SECTION("copy construction")
  {
    static_assert(!cuda::std::is_nothrow_copy_constructible_v<Buffer>);
    { // can be copy constructed from empty input
      const Buffer input{stream, resource, 0, cuda::no_init};
      const Buffer buf(input); // NOLINT(performance-unnecessary-copy-initialization)
      CHECK(buf.empty());
      CHECK(buf.alignment() == input.alignment());
    }

    { // can be copy constructed from non-empty input
      const Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      Buffer buf(input); // NOLINT(performance-unnecessary-copy-initialization)
      CHECK(buf.alignment() == input.alignment());
      CHECK(is_pointer_aligned(buf.data(), buf.alignment()));
      CHECK(check_offseted_pointer(buf.data()));
      CHECK(!buf.empty());
      CHECK(equal_range(buf));
    }

    { // copy construction preserves custom allocation_alignment
      const ::cuda::std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment / 2;
      const auto env                      = ::cuda::std::execution::prop{::cuda::allocation_alignment, alignment};
      const Buffer input{stream, resource, 5, cuda::no_init, env};
      Buffer buf(input); // NOLINT(performance-unnecessary-copy-initialization)
      CHECK(buf.alignment() == alignment);
      CHECK(input.alignment() == alignment);
      CHECK(cuda::allocation_alignment(buf) == alignment);
      CHECK(cuda::allocation_alignment(input) == alignment);
      CHECK(is_pointer_aligned(buf.data(), alignment));
      CHECK(buf.size() == 5);
    }
  }

  SECTION("move construction")
  {
    static_assert(cuda::std::is_nothrow_move_constructible_v<Buffer>);

    { // can be move constructed with empty input
      Buffer input{stream, resource, 0, cuda::no_init};
      const auto expected_alignment = input.alignment();
      const Buffer buf(cuda::std::move(input));
      CHECK(buf.empty());
      CHECK(input.empty());
      CHECK(buf.alignment() == expected_alignment);
    }

    { // can be move constructed from non-empty input
      Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      const auto expected_alignment = input.alignment();

      // ensure that we steal the data
      const auto* allocation = input.data();
      Buffer buf(cuda::std::move(input));
      CHECK(buf.size() == 6);
      CHECK(buf.data() == allocation);
      CHECK(buf.alignment() == expected_alignment);
      CHECK(is_pointer_aligned(buf.data(), expected_alignment));
      CHECK(input.size() == 0);
      CHECK(input.data() == nullptr);
      CHECK(equal_range(buf));
    }

    { // move construction preserves custom allocation_alignment
      const ::cuda::std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment / 2;
      const auto env                      = ::cuda::std::execution::prop{::cuda::allocation_alignment, alignment};
      Buffer input{stream, resource, 5, cuda::no_init, env};
      const auto* allocation = input.data();
      Buffer buf(cuda::std::move(input));
      CHECK(buf.alignment() == alignment);
      CHECK(cuda::allocation_alignment(buf) == alignment);
      CHECK(buf.data() == allocation);
      CHECK(is_pointer_aligned(buf.data(), alignment));
      CHECK(buf.size() == 5);
      CHECK(input.empty());
    }
  }

  SECTION("move assignment")
  {
    { // can be move assigned with empty input
      Buffer input{stream, resource, 0, cuda::no_init};
      const auto expected_alignment = input.alignment();
      Buffer buf{stream, resource, {T(1), T(42), T(1337)}};
      buf = cuda::std::move(input);
      CHECK(buf.empty());
      CHECK(input.empty());
      CHECK(buf.alignment() == expected_alignment);
    }

    { // can be move assigned from non-empty input
      Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      Buffer buf{stream, resource, {T(99), T(88)}};
      const auto expected_alignment = input.alignment();

      // ensure that we steal the data
      const auto* allocation = input.data();
      buf                    = cuda::std::move(input);
      CHECK(buf.size() == 6);
      CHECK(buf.data() == allocation);
      CHECK(buf.alignment() == expected_alignment);
      CHECK(is_pointer_aligned(buf.data(), expected_alignment));
      CHECK(input.size() == 0);
      CHECK(input.data() == nullptr);
      CHECK(equal_range(buf));
    }

    { // can be move assigned to empty buffer
      Buffer input{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      Buffer buf{stream, resource, 0, cuda::no_init};
      const auto expected_alignment = input.alignment();

      const auto* allocation = input.data();
      buf                    = cuda::std::move(input);
      CHECK(buf.size() == 6);
      CHECK(buf.data() == allocation);
      CHECK(buf.alignment() == expected_alignment);
      CHECK(is_pointer_aligned(buf.data(), expected_alignment));
      CHECK(input.size() == 0);
      CHECK(input.data() == nullptr);
      CHECK(equal_range(buf));
    }

    { // move assignment preserves custom allocation_alignment
      const ::cuda::std::size_t alignment = ::cuda::mr::default_cuda_malloc_alignment / 2;
      const auto env                      = ::cuda::std::execution::prop{::cuda::allocation_alignment, alignment};
      Buffer input{stream, resource, 5, cuda::no_init, env};
      Buffer buf{stream, resource, 3, cuda::no_init};
      const auto* allocation = input.data();
      buf                    = cuda::std::move(input);
      CHECK(buf.alignment() == alignment);
      CHECK(cuda::allocation_alignment(buf) == alignment);
      CHECK(buf.data() == allocation);
      CHECK(is_pointer_aligned(buf.data(), alignment));
      CHECK(buf.size() == 5);
      CHECK(input.empty());
    }

    { // self move assignment
      Buffer buf{stream, resource, {T(1), T(42), T(1337), T(0), T(12), T(-1)}};
      const auto* allocation = buf.data();
      const auto size        = buf.size();
      const auto alignment   = buf.alignment();
      test::assign(buf, cuda::std::move(buf));
      CHECK(buf.size() == size);
      CHECK(buf.data() == allocation);
      CHECK(buf.alignment() == alignment);
      CHECK(equal_range(buf));
    }
  }
  stream.sync();

#if 0 // NOLINT(readability-avoid-unconditional-preprocessor-if): Implement exception handling
#  if _CCCL_HAS_EXCEPTIONS()
  SECTION("Exception handling throwing bad_alloc")
  {
    using buffer = cuda::buffer<int>;

    try
    {
      buffer too_small(2 * capacity);
    }
    catch (const std::bad_alloc&)
    {}
    catch (...)
    {
      CHECK(false);
    }

    try
    {
      buffer too_small(2 * capacity, 42);
    }
    catch (const std::bad_alloc&)
    {}
    catch (...)
    {
      CHECK(false);
    }

    try
    {
      cuda::std::array<int, 2 * capacity> input{0, 1, 2, 3, 4, 5, 6, 7};
      buffer too_small(input.begin(), input.end());
    }
    catch (const std::bad_alloc&)
    {}
    catch (...)
    {
      CHECK(false);
    }

    try
    {
      cuda::std::initializer_list<int> input{0, 1, 2, 3, 4, 5, 6};
      buffer too_small(input);
    }
    catch (const std::bad_alloc&)
    {}
    catch (...)
    {
      CHECK(false);
    }

    try
    {
      uncommon_range<int, 2 * capacity> input{{0, 1, 2, 3, 4, 5, 6, 7}};
      buffer too_small(input);
    }
    catch (const std::bad_alloc&)
    {}
    catch (...)
    {
      CHECK(false);
    }

    try
    {
      sized_uncommon_range<int, 2 * capacity> input{{0, 1, 2, 3, 4, 5, 6, 7}};
      buffer too_small(input);
    }
    catch (const std::bad_alloc&)
    {}
    catch (...)
    {
      CHECK(false);
    }

    try
    {
      cuda::std::array<int, 2 * capacity> input{0, 1, 2, 3, 4, 5, 6, 7};
      buffer too_small(input);
    }
    catch (const std::bad_alloc&)
    {}
    catch (...)
    {
      CHECK(false);
    }
  }
#  endif // _CCCL_HAS_EXCEPTIONS()
#endif // 0
}

C2H_CCCLRT_TEST("cuda::buffer constructors with legacy resource", "[container][buffer]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  const cuda::mr::legacy_pinned_memory_resource resource;
  auto input = compare_data_initializer_list;
  const cuda::buffer<int, cuda::mr::device_accessible> buffer{stream, resource, input};
  CHECK(equal_range(buffer));
  STATIC_CHECK(!decltype(buffer)::properties_list::has_property(cuda::mr::host_accessible{}));
  STATIC_CHECK(decltype(buffer)::properties_list::has_property(cuda::mr::device_accessible{}));

  const cuda::buffer<int, cuda::mr::host_accessible> buffer2{stream, resource, input};
  auto buf2 = cuda::make_buffer(stream, resource, buffer2);
  CHECK(equal_range(buffer2));
  STATIC_CHECK(decltype(buffer2)::properties_list::has_property(cuda::mr::host_accessible{}));
  STATIC_CHECK(!decltype(buffer2)::properties_list::has_property(cuda::mr::device_accessible{}));
}

C2H_CCCLRT_TEST("cuda::buffer initializer lists with default streams", "[container][buffer]")
{
  const cuda::__ensure_current_context guard{cuda::device_ref{0}};
  const auto handle = GENERATE(static_cast<cudaStream_t>(nullptr), cudaStreamLegacy, cudaStreamPerThread);
  const cuda::stream_ref stream{handle};
  const cuda::mr::legacy_pinned_memory_resource resource;

  // Match the host-vector-to-pinned construction used by the segmented-reduce tests.
  const std::vector<int> input{1, 42, 1337, 0, 12, -1};
  const auto from_range = cuda::make_buffer<int>(stream, resource, input);
  CHECK(equal_range(from_range));

  const cuda::std::initializer_list<int> list{1, 42, 1337, 0, 12, -1};
  const auto from_list = cuda::make_buffer<int>(stream, resource, list);
  CHECK(equal_range(from_list));

  const auto from_temporary = cuda::make_buffer<int>(stream, resource, {1, 42, 1337, 0, 12, -1});
  CHECK(equal_range(from_temporary));

  const auto device_buffer = cuda::make_device_buffer<int>(stream, cuda::device_ref{0}, {1, 42, 1337, 0, 12, -1});
  CHECK(equal_range(device_buffer));

  const auto empty = cuda::make_buffer<int>(stream, resource, {});
  CHECK(empty.empty());
  CHECK(empty.data() == nullptr);
}

#if _CCCL_CTK_AT_LEAST(12, 9)
C2H_CCCLRT_TEST("cuda::make_buffer narrowing properties", "[container][buffer]")
{
  if (!cuda::__is_host_memory_pool_supported())
  {
    return;
  }
  auto resource = cuda::pinned_default_memory_pool();
  const cuda::stream stream{cuda::device_ref{0}};

  auto buf = cuda::make_buffer<int>(stream, resource, 0, cuda::no_init);

  auto input      = compare_data_initializer_list;
  auto buf_host   = cuda::make_buffer<int, cuda::mr::host_accessible>(stream, resource, input);
  auto buf_device = cuda::make_buffer<int, cuda::mr::device_accessible>(stream, resource, 2, 42);

  STATIC_CHECK(decltype(buf)::properties_list::has_property(cuda::mr::host_accessible{}));
  STATIC_CHECK(decltype(buf)::properties_list::has_property(cuda::mr::device_accessible{}));
  STATIC_CHECK(decltype(buf_host)::properties_list::has_property(cuda::mr::host_accessible{}));
  STATIC_CHECK(!decltype(buf_host)::properties_list::has_property(cuda::mr::device_accessible{}));
  STATIC_CHECK(decltype(buf_device)::properties_list::has_property(cuda::mr::device_accessible{}));
  STATIC_CHECK(!decltype(buf_device)::properties_list::has_property(cuda::mr::host_accessible{}));

  CHECK(buf.empty());
  CHECK(equal_range(buf_host));
  CHECK(buf_device.size() == 2);
}
#endif // ^^^ _CCCL_CTK_AT_LEAST(12, 9) ^^^

C2H_CCCLRT_TEST("cuda::make_buffer with memory_pool_ref", "[container][buffer]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  cuda::device_memory_pool pool{cuda::device_ref{0}};
  auto buf = cuda::make_buffer(stream, pool.as_ref(), 10, 42);
  CHECK(buf.size() == 10);
  static_assert(decltype(buf)::properties_list::has_property(cuda::mr::device_accessible{}));
  static_assert(!decltype(buf)::properties_list::has_property(cuda::mr::host_accessible{}));
}

C2H_CCCLRT_TEST("cuda::make_buffer with shared_resource", "[container][buffer]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  auto shared_res = cuda::mr::make_shared_resource<cuda::device_memory_pool>(cuda::device_ref{0});
  auto buf        = cuda::make_buffer(stream, shared_res, 10, 42);
  CHECK(buf.size() == 10);
  static_assert(decltype(buf)::properties_list::has_property(cuda::mr::device_accessible{}));
  static_assert(!decltype(buf)::properties_list::has_property(cuda::mr::host_accessible{}));
}

// ── make_device_buffer ──────────────────────────────────────────────────────

C2H_CCCLRT_TEST("cuda::make_device_buffer", "[container][buffer]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  const cuda::device_ref dev{0};

  SECTION("empty")
  {
    auto buf = cuda::make_device_buffer<int>(stream, dev);
    CHECK(buf.empty());
    CHECK(buf.data() == nullptr);
    STATIC_CHECK(decltype(buf)::properties_list::has_property(cuda::mr::device_accessible{}));
    STATIC_CHECK(!decltype(buf)::properties_list::has_property(cuda::mr::host_accessible{}));
  }

  SECTION("size with value")
  {
    auto buf = cuda::make_device_buffer<int>(stream, dev, 5, 42);
    CHECK(buf.size() == 5);
    CHECK(equal_size_value(buf, 5, 42));
  }

  SECTION("size with no_init")
  {
    auto buf = cuda::make_device_buffer<int>(stream, dev, 10, cuda::no_init);
    CHECK(buf.size() == 10);
    CHECK(buf.data() != nullptr);
  }

  SECTION("iterator range")
  {
    cuda::std::array<int, 6> input{1, 42, 1337, 0, 12, -1};
    auto buf = cuda::make_device_buffer<int>(stream, dev, input.begin(), input.end());
    CHECK(buf.size() == 6);
    CHECK(equal_range(buf));
  }

  SECTION("range")
  {
    cuda::std::array<int, 6> input{1, 42, 1337, 0, 12, -1};
    auto buf = cuda::make_device_buffer<int>(stream, dev, input);
    CHECK(buf.size() == 6);
    CHECK(equal_range(buf));
  }

  SECTION("initializer_list")
  {
    auto buf = cuda::make_device_buffer<int>(stream, dev, {1, 42, 1337, 0, 12, -1});
    CHECK(buf.size() == 6);
    CHECK(equal_range(buf));
  }

  SECTION("initializer_list with env")
  {
    const auto alignment = cuda::mr::default_cuda_malloc_alignment / 2;
    const auto env       = cuda::std::execution::prop{cuda::allocation_alignment, alignment};
    auto buf             = cuda::make_device_buffer<int>(stream, dev, {1, 42, 1337, 0, 12, -1}, env);
    CHECK(buf.size() == 6);
    CHECK(buf.alignment() == alignment);
    CHECK(cuda::allocation_alignment(buf) == alignment);
    CHECK(equal_range(buf));
  }

  SECTION("named initializer_list")
  {
    const cuda::std::initializer_list<int> input{1, 42, 1337, 0, 12, -1};
    auto buf = cuda::make_device_buffer<int>(stream, dev, input);
    CHECK(equal_range(buf));
  }

  SECTION("const rvalue initializer_list source lifetime")
  {
    auto buf = [&] {
      const cuda::std::initializer_list<int> input{1, 42, 1337, 0, 12, -1};
      return cuda::make_device_buffer<int>(stream, dev, cuda::std::move(input));
    }();
    CHECK(equal_range(buf));
  }

  stream.sync();
}

C2H_CCCLRT_TEST("cuda::make_device_buffer uses the explicit device", "[container][buffer][multi_gpu]")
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
    auto buf = cuda::make_device_buffer<int>(explicit_device_stream, explicit_device, input);

    CHECK(buf.size() == input.size());
    check_allocation_device(buf, explicit_device);
    CHECK(equal_range(buf));

    auto filled = cuda::make_device_buffer<int>(explicit_device_stream, explicit_device, 5, 42);
    CHECK(filled.size() == 5);
    check_allocation_device(filled, explicit_device);
    CHECK(equal_size_value(filled, 5, 42));
  }

  explicit_device_stream.sync();
}

// ── make_pinned_buffer ──────────────────────────────────────────────────────

#if _CCCL_CTK_AT_LEAST(12, 9)
C2H_CCCLRT_TEST("cuda::make_pinned_buffer", "[container][buffer]")
{
  if (!cuda::__is_host_memory_pool_supported())
  {
    return;
  }

  const cuda::stream stream{cuda::device_ref{0}};

  SECTION("empty")
  {
    auto buf = cuda::make_pinned_buffer<int>(stream);
    CHECK(buf.empty());
    CHECK(buf.data() == nullptr);
    STATIC_CHECK(decltype(buf)::properties_list::has_property(cuda::mr::host_accessible{}));
    STATIC_CHECK(decltype(buf)::properties_list::has_property(cuda::mr::device_accessible{}));
  }

  SECTION("size with value")
  {
    auto buf = cuda::make_pinned_buffer<int>(stream, 5, 42);
    CHECK(buf.size() == 5);
    CHECK(equal_size_value(buf, 5, 42));
  }

  SECTION("size with no_init")
  {
    auto buf = cuda::make_pinned_buffer<int>(stream, 10, cuda::no_init);
    CHECK(buf.size() == 10);
    CHECK(buf.data() != nullptr);
  }

  SECTION("iterator range")
  {
    cuda::std::array<int, 6> input{1, 42, 1337, 0, 12, -1};
    auto buf = cuda::make_pinned_buffer<int>(stream, input.begin(), input.end());
    CHECK(buf.size() == 6);
    CHECK(equal_range(buf));
  }

  SECTION("range")
  {
    cuda::std::array<int, 6> input{1, 42, 1337, 0, 12, -1};
    auto buf = cuda::make_pinned_buffer<int>(stream, input);
    CHECK(buf.size() == 6);
    CHECK(equal_range(buf));
  }

  SECTION("initializer_list")
  {
    auto buf = cuda::make_pinned_buffer<int>(stream, {1, 42, 1337, 0, 12, -1});
    CHECK(buf.size() == 6);
    CHECK(equal_range(buf));
  }

  SECTION("initializer_list with env")
  {
    const auto alignment = cuda::mr::default_cuda_malloc_alignment / 2;
    const auto env       = cuda::std::execution::prop{cuda::allocation_alignment, alignment};
    auto buf             = cuda::make_pinned_buffer<int>(stream, {1, 42, 1337, 0, 12, -1}, env);
    CHECK(buf.size() == 6);
    CHECK(buf.alignment() == alignment);
    CHECK(cuda::allocation_alignment(buf) == alignment);
    CHECK(equal_range(buf));
  }

  SECTION("named initializer_list")
  {
    const cuda::std::initializer_list<int> input{1, 42, 1337, 0, 12, -1};
    auto buf = cuda::make_pinned_buffer<int>(stream, input);
    CHECK(equal_range(buf));
  }

  SECTION("const rvalue initializer_list source lifetime")
  {
    auto buf = [&] {
      const cuda::std::initializer_list<int> input{1, 42, 1337, 0, 12, -1};
      return cuda::make_pinned_buffer<int>(stream, cuda::std::move(input));
    }();
    CHECK(equal_range(buf));
  }

  stream.sync();
}
#endif // _CCCL_CTK_AT_LEAST(12, 9)

// ── make_managed_buffer ─────────────────────────────────────────────────────

#if _CCCL_CTK_AT_LEAST(13, 0)
C2H_CCCLRT_TEST("cuda::make_managed_buffer", "[container][buffer]")
{
  if (!cuda::device_attributes::concurrent_managed_access(cuda::device_ref{0}))
  {
    return;
  }

  cuda::stream stream{cuda::device_ref{0}};

  SECTION("empty")
  {
    auto buf = cuda::make_managed_buffer<int>(stream);
    CHECK(buf.empty());
    CHECK(buf.data() == nullptr);
    STATIC_CHECK(decltype(buf)::properties_list::has_property(cuda::mr::host_accessible{}));
    STATIC_CHECK(decltype(buf)::properties_list::has_property(cuda::mr::device_accessible{}));
  }

  SECTION("size with value")
  {
    auto buf = cuda::make_managed_buffer<int>(stream, 5, 42);
    CHECK(buf.size() == 5);
    CHECK(equal_size_value(buf, 5, 42));
  }

  SECTION("size with no_init")
  {
    auto buf = cuda::make_managed_buffer<int>(stream, 10, cuda::no_init);
    CHECK(buf.size() == 10);
    CHECK(buf.data() != nullptr);
  }

  SECTION("iterator range")
  {
    cuda::std::array<int, 6> input{1, 42, 1337, 0, 12, -1};
    auto buf = cuda::make_managed_buffer<int>(stream, input.begin(), input.end());
    CHECK(buf.size() == 6);
    CHECK(equal_range(buf));
  }

  SECTION("range")
  {
    cuda::std::array<int, 6> input{1, 42, 1337, 0, 12, -1};
    auto buf = cuda::make_managed_buffer<int>(stream, input);
    CHECK(buf.size() == 6);
    CHECK(equal_range(buf));
  }

  SECTION("initializer_list")
  {
    auto buf = cuda::make_managed_buffer<int>(stream, {1, 42, 1337, 0, 12, -1});
    CHECK(buf.size() == 6);
    CHECK(equal_range(buf));
  }

  SECTION("initializer_list with env")
  {
    const auto alignment = cuda::mr::default_cuda_malloc_alignment / 2;
    const auto env       = cuda::std::execution::prop{cuda::allocation_alignment, alignment};
    auto buf             = cuda::make_managed_buffer<int>(stream, {1, 42, 1337, 0, 12, -1}, env);
    CHECK(buf.size() == 6);
    CHECK(buf.alignment() == alignment);
    CHECK(cuda::allocation_alignment(buf) == alignment);
    CHECK(equal_range(buf));
  }

  SECTION("named initializer_list")
  {
    const cuda::std::initializer_list<int> input{1, 42, 1337, 0, 12, -1};
    auto buf = cuda::make_managed_buffer<int>(stream, input);
    CHECK(equal_range(buf));
  }

  SECTION("const rvalue initializer_list source lifetime")
  {
    auto buf = [&] {
      const cuda::std::initializer_list<int> input{1, 42, 1337, 0, 12, -1};
      return cuda::make_managed_buffer<int>(stream, cuda::std::move(input));
    }();
    CHECK(equal_range(buf));
  }

  stream.sync();
}
#endif // _CCCL_CTK_AT_LEAST(13, 0)
