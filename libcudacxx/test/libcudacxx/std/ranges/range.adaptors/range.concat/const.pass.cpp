//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

// The const base must be a range with compatible references. Its iterator
// need not advertise the input category.
struct ReadableOutput
{
  using iterator_concept = cuda::std::output_iterator_tag;
  using value_type       = int;
  using difference_type  = cuda::std::ptrdiff_t;
  int* current           = nullptr;

  TEST_FUNC constexpr int& operator*() const
  {
    return *current;
  }
  TEST_FUNC constexpr ReadableOutput& operator++()
  {
    ++current;
    return *this;
  }
  TEST_FUNC constexpr void operator++(int)
  {
    ++*this;
  }
  TEST_FUNC friend constexpr bool operator==(ReadableOutput x, ReadableOutput y)
  {
    return x.current == y.current;
  }
  TEST_FUNC friend constexpr bool operator!=(ReadableOutput x, ReadableOutput y)
  {
    return !(x == y);
  }
};

struct Mixed : ranges::view_base
{
  int* p;
  TEST_FUNC constexpr int* begin()
  {
    return p;
  }
  TEST_FUNC constexpr int* end()
  {
    return p + 2;
  }
  TEST_FUNC constexpr ReadableOutput begin() const
  {
    return {p};
  }
  TEST_FUNC constexpr ReadableOutput end() const
  {
    return {p + 2};
  }
};

static_assert(ranges::input_range<Mixed>);
static_assert(ranges::range<const Mixed>);
static_assert(!ranges::input_range<const Mixed>);
using Output = ranges::subrange<ReadableOutput>;
static_assert(!cuda::std::is_invocable_v<decltype(views::concat), Output, Mixed>);

TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 3, 4};
  const auto v = views::concat(Mixed{{}, values}, Mixed{{}, values + 2});
  static_assert(ranges::input_range<decltype(v)>);
  static_assert(!ranges::forward_range<decltype(v)>);
  static_assert(cuda::std::same_as<ranges::range_reference_t<decltype(v)>, int&>);
  auto it = v.begin();
  for (int& value : values)
  {
    assert(it != v.end());
    assert(&*it == &value);
    assert(ranges::iter_move(it) == value);
    ++it;
  }
  assert(it == v.end());
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
