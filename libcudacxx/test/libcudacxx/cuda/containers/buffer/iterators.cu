//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//
#include <thrust/type_traits/is_contiguous_iterator.h>
#include <thrust/type_traits/unwrap_contiguous_iterator.h>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/memory>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <memory>

#include <testing.cuh>

#include "helper.h"
#include "types.h"

C2H_CCCLRT_TEST("cuda::buffer iterators", "[container][buffer]", test_types)
{
  using Buffer   = c2h::get<0, TestType>;
  using Resource = typename extract_properties<Buffer>::resource;
  using T        = typename Buffer::value_type;

  using iterator       = typename Buffer::iterator;
  using const_iterator = typename Buffer::const_iterator;

  using reverse_iterator       = cuda::std::reverse_iterator<iterator>;
  using const_reverse_iterator = cuda::std::reverse_iterator<const_iterator>;

  if (!extract_properties<Buffer>::is_resource_supported())
  {
    return;
  }

  const cuda::stream stream{cuda::device_ref{0}};
  Resource resource = extract_properties<Buffer>::get_resource();

  SECTION("cuda::buffer::begin/end properties")
  {
    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<Buffer&>().begin()), iterator>);
    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<const Buffer&>().begin()), const_iterator>);
    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<Buffer&>().cbegin()), const_iterator>);
    STATIC_REQUIRE(noexcept(cuda::std::declval<Buffer&>().begin()));
    STATIC_REQUIRE(noexcept(cuda::std::declval<const Buffer&>().begin()));
    STATIC_REQUIRE(noexcept(cuda::std::declval<Buffer&>().cbegin()));

    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<Buffer&>().end()), iterator>);
    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<const Buffer&>().end()), const_iterator>);
    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<Buffer&>().cend()), const_iterator>);
    STATIC_REQUIRE(noexcept(cuda::std::declval<Buffer&>().end()));
    STATIC_REQUIRE(noexcept(cuda::std::declval<const Buffer&>().end()));
    STATIC_REQUIRE(noexcept(cuda::std::declval<Buffer&>().cend()));
  }

  SECTION("cuda::buffer::begin/end thrust properties")
  {
    STATIC_REQUIRE(thrust::is_contiguous_iterator_v<iterator>);
    STATIC_REQUIRE(thrust::is_contiguous_iterator_v<const_iterator>);

    STATIC_REQUIRE(cuda::std::is_same_v<thrust::try_unwrap_contiguous_iterator_t<iterator>, T*>);
    STATIC_REQUIRE(
      cuda::std::is_same_v<decltype(thrust::try_unwrap_contiguous_iterator(::cuda::std::declval<iterator>())), T*>);
  }

  SECTION("cuda::buffer::begin/end no allocation")
  {
    Buffer buf = make_buffer(stream, extract_properties<Buffer>::get_resource(), 0, T());
    CHECK(buf.begin() == iterator{nullptr});
    CHECK(cuda::std::as_const(buf).begin() == const_iterator{nullptr});
    CHECK(buf.cbegin() == const_iterator{nullptr});

    CHECK(buf.end() == iterator{nullptr});
    CHECK(cuda::std::as_const(buf).end() == const_iterator{nullptr});
    CHECK(buf.cend() == const_iterator{nullptr});

    CHECK(buf.begin() == buf.end());
    CHECK(cuda::std::as_const(buf).begin() == cuda::std::as_const(buf).end());
    CHECK(buf.cbegin() == buf.cend());
  }

  SECTION("cuda::buffer::begin/end with allocation")
  {
    Buffer buf{stream, resource, 42, cuda::no_init}; // Note we do not care about the elements just the sizes
    // begin points to the element at data()
    CHECK(buf.begin() == iterator{buf.data()});
    CHECK(cuda::std::as_const(buf).begin() == const_iterator{buf.data()});
    CHECK(buf.cbegin() == const_iterator{buf.data()});

    // end points to the element at data() + 42
    CHECK(buf.end() == iterator{buf.data() + 42});
    CHECK(cuda::std::as_const(buf).end() == const_iterator{buf.data() + 42});
    CHECK(buf.cend() == const_iterator{buf.data() + 42});

    // begin and end are not equal
    CHECK(buf.begin() != buf.end());
    CHECK(cuda::std::as_const(buf).begin() != cuda::std::as_const(buf).end());
    CHECK(buf.cbegin() != buf.cend());
  }

  SECTION("cuda::buffer::begin/end pointer_traits")
  {
    Buffer buf{stream, resource, 42, cuda::no_init};
    CHECK(cuda::std::to_address(buf.begin()) == buf.data());
    CHECK(cuda::std::to_address(buf.end()) == buf.data() + 42);
    CHECK(cuda::std::to_address(buf.cbegin()) == buf.data());
    CHECK(cuda::std::to_address(buf.cend()) == buf.data() + 42);

    // The host standard library has to agree with cuda::std::pointer_traits
    using host_traits       = std::pointer_traits<iterator>;
    using const_host_traits = std::pointer_traits<const_iterator>;
    STATIC_REQUIRE(cuda::std::is_same_v<typename host_traits::pointer, iterator>);
    STATIC_REQUIRE(cuda::std::is_same_v<typename host_traits::element_type, T>);
    STATIC_REQUIRE(cuda::std::is_same_v<typename const_host_traits::pointer, const_iterator>);
    STATIC_REQUIRE(cuda::std::is_same_v<typename const_host_traits::element_type, const T>);
    CHECK(host_traits::to_address(buf.begin()) == buf.data());
    CHECK(host_traits::to_address(buf.end()) == buf.data() + 42);
    CHECK(const_host_traits::to_address(buf.cbegin()) == buf.data());
    CHECK(const_host_traits::to_address(buf.cend()) == buf.data() + 42);
  }

  SECTION("cuda::buffer::rbegin/rend properties")
  {
    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<Buffer&>().rbegin()), reverse_iterator>);
    STATIC_REQUIRE(
      cuda::std::is_same_v<decltype(cuda::std::declval<const Buffer&>().rbegin()), const_reverse_iterator>);
    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<Buffer&>().crbegin()), const_reverse_iterator>);
    STATIC_REQUIRE(noexcept(cuda::std::declval<Buffer&>().rbegin()));
    STATIC_REQUIRE(noexcept(cuda::std::declval<const Buffer&>().rbegin()));
    STATIC_REQUIRE(noexcept(cuda::std::declval<Buffer&>().crbegin()));

    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<Buffer&>().rend()), reverse_iterator>);
    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<const Buffer&>().rend()), const_reverse_iterator>);
    STATIC_REQUIRE(cuda::std::is_same_v<decltype(cuda::std::declval<Buffer&>().crend()), const_reverse_iterator>);
    STATIC_REQUIRE(noexcept(cuda::std::declval<Buffer&>().rend()));
    STATIC_REQUIRE(noexcept(cuda::std::declval<const Buffer&>().rend()));
    STATIC_REQUIRE(noexcept(cuda::std::declval<Buffer&>().crend()));
  }

  SECTION("cuda::buffer::rbegin/rend no allocation")
  {
    Buffer buf = make_buffer(stream, extract_properties<Buffer>::get_resource(), 0, T());
    CHECK(buf.rbegin() == reverse_iterator{iterator{nullptr}});
    CHECK(cuda::std::as_const(buf).rbegin() == const_reverse_iterator{const_iterator{nullptr}});
    CHECK(buf.crbegin() == const_reverse_iterator{const_iterator{nullptr}});

    CHECK(buf.rend() == reverse_iterator{iterator{nullptr}});
    CHECK(cuda::std::as_const(buf).rend() == const_reverse_iterator{const_iterator{nullptr}});
    CHECK(buf.crend() == const_reverse_iterator{const_iterator{nullptr}});

    CHECK(buf.rbegin() == buf.rend());
    CHECK(cuda::std::as_const(buf).rbegin() == cuda::std::as_const(buf).rend());
    CHECK(buf.crbegin() == buf.crend());
  }

  SECTION("cuda::buffer::rbegin/rend with allocation")
  {
    Buffer buf{stream, resource, 42, cuda::no_init}; // Note we do not care about the elements just the sizes
    // rbegin points to the element at data() + 42
    CHECK(buf.rbegin() == reverse_iterator{iterator{buf.data() + 42}});
    CHECK(cuda::std::as_const(buf).rbegin() == const_reverse_iterator{const_iterator{buf.data() + 42}});
    CHECK(buf.crbegin() == const_reverse_iterator{const_iterator{buf.data() + 42}});

    // rend points to the element at data()
    CHECK(buf.rend() == reverse_iterator{iterator{buf.data()}});
    CHECK(cuda::std::as_const(buf).rend() == const_reverse_iterator{const_iterator{buf.data()}});
    CHECK(buf.crend() == const_reverse_iterator{const_iterator{buf.data()}});

    // begin and end are not equal
    CHECK(buf.rbegin() != buf.rend());
    CHECK(cuda::std::as_const(buf).rbegin() != cuda::std::as_const(buf).rend());
    CHECK(buf.crbegin() != buf.crend());
  }
}
