//===---------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES.
//
//===---------------------------------------------------------------------===//

// <span>

// template <class It>
// constexpr explicit(Extent != dynamic_extent) span(It first, size_type count);
//  If Extent is not equal to dynamic_extent, then count shall be equal to Extent.
//

#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#include "test_macros.h"

template <size_t>
struct Element
{
  int value;
};

template <size_t Extent>
TEST_FUNC constexpr bool test_constructibility()
{
  struct Other
  {};
  struct Derived : Other
  {
    int value;
  };
  struct PointerLike
  {
    TEST_FUNC operator Other*() const;
  };

  // Pointer arithmetic must work even if the element class template has not yet been instantiated.
  static_assert(
    cuda::std::is_constructible_v<cuda::std::span<const Element<Extent>, Extent>, Element<Extent>*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<Other, Extent>, Derived*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<Other, Extent>, PointerLike, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<Other, Extent>, decltype(nullptr), size_t>);
  static_assert(cuda::std::is_constructible_v<cuda::std::span<volatile int, Extent>, volatile int*, size_t>);
  static_assert(cuda::std::is_constructible_v<cuda::std::span<volatile Other, Extent>, volatile Other*, size_t>
                == cuda::std::contiguous_iterator<volatile Other*>);

  static_assert(cuda::std::is_constructible_v<cuda::std::span<int, Extent>, int*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<int, Extent>, const int*, size_t>);
  static_assert(cuda::std::is_constructible_v<cuda::std::span<const int, Extent>, int*, size_t>);
  static_assert(cuda::std::is_constructible_v<cuda::std::span<const int, Extent>, const int*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<int, Extent>, volatile int*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<int, Extent>, const volatile int*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<const int, Extent>, volatile int*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<const int, Extent>, const volatile int*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<volatile int, Extent>, const int*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<volatile int, Extent>, const volatile int*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<int, Extent>, double*, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<int, Extent>, size_t, size_t>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::span<int, Extent>, Other*, size_t>);

  return true;
}

template <class T>
TEST_FUNC constexpr bool test_ctor()
{
  T val[2] = {};
  auto s1  = cuda::std::span<T>(val, 2);
  auto s2  = cuda::std::span<T, 2>(val, 2);
  assert(s1.data() == val && s1.size() == 2);
  assert(s2.data() == val && s2.size() == 2);
  return true;
}

TEST_FUNC constexpr bool test()
{
  test_constructibility<cuda::std::dynamic_extent>();
  test_constructibility<3>();

  struct A
  {};
  test_ctor<int>();
  test_ctor<A>();

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
