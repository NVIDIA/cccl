//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <numeric>

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/numeric>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;

static_assert(__cccl_lib_ranges_iota >= 202202L);
static_assert(cuda::std::is_same_v<ranges::iota_result<int*, int>, ranges::out_value_result<int*, int>>);

using Iota = decltype(ranges::iota);
static_assert(cuda::std::is_invocable_v<Iota, int*, int*, int>);
static_assert(!cuda::std::is_invocable_v<Iota, const int*, const int*, int>);
static_assert(!cuda::std::is_invocable_v<Iota, int*, long*, int>);
static_assert(!cuda::std::is_invocable_v<Iota, int*, int*, double>);
static_assert(!cuda::std::is_invocable_v<Iota, const int (&)[3], int>);
static_assert(!cuda::std::is_invocable_v<Iota, int (&)[3], double>);

// A move-only weakly incrementable value. Assignment must read it through a const reference.
struct counter
{
  using difference_type = int;
  int value;

  TEST_FUNC constexpr explicit counter(int v)
      : value(v)
  {}
  counter(counter&&)            = default;
  counter& operator=(counter&&) = default;

  TEST_FUNC constexpr counter& operator++()
  {
    ++value;
    return *this;
  }
  TEST_FUNC constexpr void operator++(int)
  {
    ++*this;
  }
  TEST_FUNC constexpr operator int() const
  {
    return value;
  }
  operator int() = delete;
};

TEST_FUNC constexpr bool test()
{
  int a[] = {0, 0, 0, 0};
  {
    auto r = ranges::iota(a, a, 7);
    assert(r.out == a && r.value == 7 && a[0] == 0);
  }
  {
    using Iter = cpp20_output_iterator<int*>;
    auto r     = ranges::iota(Iter(a), sentinel_wrapper<Iter>(Iter(a + 4)), counter{5});
    static_assert(cuda::std::is_same_v<decltype(r), ranges::iota_result<Iter, counter>>);
    assert(base(r.out) == a + 4 && r.value.value == 9);
    for (int i = 0; i < 4; ++i)
    {
      assert(a[i] == i + 5);
    }
  }
  {
    auto r = ranges::iota(a, counter{1});
    static_assert(cuda::std::is_same_v<decltype(r), ranges::iota_result<int*, counter>>);
    assert(r.out == a + 4 && r.value.value == 5);
    for (int i = 0; i < 4; ++i)
    {
      assert(a[i] == i + 1);
    }
  }
  {
    auto r = ranges::iota(ranges::subrange<int*, sentinel_wrapper<int*>>{a, sentinel_wrapper<int*>{a + 2}}, 8);
    static_assert(cuda::std::is_same_v<decltype(r), ranges::iota_result<int*, int>>);
    assert(r.out == a + 2 && r.value == 10);
    assert(a[0] == 8 && a[1] == 9 && a[2] == 3);
  }
  {
    auto r = ranges::iota(cuda::std::array<int, 3>{}, counter{4});
    static_assert(cuda::std::is_same_v<decltype(r), ranges::iota_result<ranges::dangling, counter>>);
    assert(r.value.value == 7);
  }
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
