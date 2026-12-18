//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/cstddef>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <test_resources.h>
#include <testing.cuh>

#include "helper.h"

template <class Buf, class = void>
inline constexpr bool has_subscript = false;
template <class Buf>
inline constexpr bool has_subscript<Buf, cuda::std::void_t<decltype(cuda::std::declval<Buf&>()[0])>> = true;

template <class Buf, class = void>
inline constexpr bool has_front = false;
template <class Buf>
inline constexpr bool has_front<Buf, cuda::std::void_t<decltype(cuda::std::declval<Buf&>().front())>> = true;

template <class Buf, class = void>
inline constexpr bool has_at = false;
template <class Buf>
inline constexpr bool has_at<Buf, cuda::std::void_t<decltype(cuda::std::declval<Buf&>().at(0))>> = true;

template <class It, class = void>
inline constexpr bool is_dereferenceable = false;
template <class It>
inline constexpr bool is_dereferenceable<It, cuda::std::void_t<decltype(*cuda::std::declval<It&>())>> = true;

using unknown_buffer = cuda::buffer<int>;
static_assert(!has_subscript<unknown_buffer>);
static_assert(!has_front<unknown_buffer>);
static_assert(!has_at<unknown_buffer>);
static_assert(!is_dereferenceable<unknown_buffer::iterator>);
static_assert(!is_dereferenceable<unknown_buffer::const_iterator>);

template <class Buf, class = void>
inline constexpr bool is_launch_transformable = false;
template <class Buf>
inline constexpr bool is_launch_transformable<Buf,
                                              cuda::std::void_t<decltype(transform_launch_argument(
                                                cuda::std::declval<cuda::stream_ref>(), cuda::std::declval<Buf&>()))>> =
  true;

static_assert(!is_launch_transformable<unknown_buffer>);
static_assert(!is_launch_transformable<const unknown_buffer>);
static_assert(is_launch_transformable<cuda::device_buffer<int>>);

template <class Buf, class = void>
inline constexpr bool has_get_unsynchronized = false;
template <class Buf>
inline constexpr bool
  has_get_unsynchronized<Buf, cuda::std::void_t<decltype(cuda::std::declval<Buf&>().get_unsynchronized(0))>> = true;

static_assert(!has_get_unsynchronized<cuda::buffer<int>>);
static_assert(!has_get_unsynchronized<const cuda::buffer<int>>);
static_assert(has_get_unsynchronized<cuda::host_buffer<int>>);

C2H_CCCLRT_TEST("cuda::buffer without execution space", "[container][buffer]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  cuda::device_memory_pool_ref pool = cuda::device_default_memory_pool(cuda::device_ref{0});

  SECTION("Construct directly from a resource")
  {
    cuda::buffer<int> buf{stream, pool, 6, cuda::no_init};
    CHECK(buf.size() == 6);
    CHECK(buf.data() != nullptr);

    cuda::mr::any_resource<> res{pool};
    cuda::buffer<int> filled = cuda::make_buffer<int>(stream, res, 6, 42);
    cuda::buffer<int> from_range{stream, res, compare_data_initializer_list};

    cuda::host_buffer<int> host_copy{stream, cuda::mr::legacy_pinned_memory_resource{}, 6, cuda::no_init};
    cuda::__driver::__memcpyAsync(host_copy.data(), filled.data(), 6 * sizeof(int), stream.get());
    stream.sync();
    for (const int v : host_copy)
    {
      CHECK(v == 42);
    }
    cuda::__driver::__memcpyAsync(host_copy.data(), from_range.data(), 6 * sizeof(int), stream.get());
    stream.sync();
    CHECK(equal_range(host_copy));
  }

#if _CCCL_CTK_AT_LEAST(12, 9) // pinned memory pools
  SECTION("Fill pinned memory through an any_resource<>")
  {
    cuda::mr::any_resource<> res{cuda::pinned_default_memory_pool()};
    cuda::buffer<int> filled = cuda::make_buffer<int>(stream, res, 6, 7);
    stream.sync();
    const int* p = filled.data();
    for (int i = 0; i < 6; ++i)
    {
      CHECK(p[i] == 7);
    }
  }
#endif // _CCCL_CTK_AT_LEAST(12, 9)

  SECTION("Fill pageable host memory through an any_resource<>")
  {
    cuda::mr::any_resource<> res{pageable_host_resource{}};
    cuda::buffer<int> filled = cuda::make_buffer<int>(stream, res, 6, 7);
    stream.sync();
    const int* p = filled.data();
    for (int i = 0; i < 6; ++i)
    {
      CHECK(p[i] == 7);
    }
  }

  SECTION("Move conversion is zero copy")
  {
    cuda::device_buffer<cuda::std::byte> dev{stream, pool, 16, cuda::no_init};
    const auto* dev_ptr = dev.data();
    cuda::buffer<cuda::std::byte> a{cuda::std::move(dev)};
    CHECK(a.data() == dev_ptr);
    CHECK(a.size() == 16);
    CHECK(get_property(a.memory_resource(), cuda::mr::dynamic_accessibility_property{})
          == cuda::mr::__memory_accessibility::__device);

    cuda::host_buffer<cuda::std::byte> host{stream, cuda::mr::legacy_pinned_memory_resource{}, 16, cuda::no_init};
    const auto* host_ptr = host.data();
    cuda::buffer<cuda::std::byte> b{cuda::std::move(host)};
    CHECK(b.data() == host_ptr);
    // The legacy pinned resource is both host and device accessible.
    CHECK(get_property(b.memory_resource(), cuda::mr::dynamic_accessibility_property{})
          == cuda::mr::__memory_accessibility::__host_device);

#if _CCCL_CTK_AT_LEAST(12, 9) // pinned memory pools
    auto pinned         = cuda::make_pinned_buffer<cuda::std::byte>(stream, 16, cuda::no_init);
    const auto* pin_ptr = pinned.data();
    cuda::buffer<cuda::std::byte> c{cuda::std::move(pinned)};
    CHECK(c.data() == pin_ptr);
    CHECK(get_property(c.memory_resource(), cuda::mr::dynamic_accessibility_property{})
          == cuda::mr::__memory_accessibility::__host_device);
#endif // _CCCL_CTK_AT_LEAST(12, 9)
  }

  SECTION("Iterators support arithmetic")
  {
    cuda::buffer<int> buf{stream, pool, 6, cuda::no_init};
    CHECK(buf.end() - buf.begin() == static_cast<cuda::std::ptrdiff_t>(buf.size()));
    CHECK(buf.begin() + 6 == buf.end());
    CHECK(buf.begin() < buf.end());
  }

  SECTION("Copy construction")
  {
    cuda::mr::any_resource<> res{pool};
    cuda::buffer<int> src = cuda::make_buffer<int>(stream, res, 6, 3);
    cuda::buffer<int> copy{src};
    CHECK(copy.size() == 6);
    CHECK(copy.data() != src.data());

    cuda::device_buffer<int> typed = cuda::make_buffer<int>(stream, pool, 6, 5);
    cuda::buffer<int> copy2{typed};
    CHECK(copy2.size() == 6);
    stream.sync();
  }
}
