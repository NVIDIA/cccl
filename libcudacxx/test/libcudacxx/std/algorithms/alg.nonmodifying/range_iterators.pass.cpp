//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/algorithm>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/random>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "test_iterators.h"
#include "test_macros.h"

// Without nested iterator tags a prvalue iterator can model forward_iterator
// even though iterator_traits only deduces input_iterator_tag.
struct by_value
{
  using value_type      = int;
  using difference_type = cuda::std::ptrdiff_t;
  const int* pos        = nullptr;

  TEST_FUNC constexpr int operator*() const
  {
    return *pos;
  }
  TEST_FUNC constexpr by_value& operator++()
  {
    ++pos;
    return *this;
  }
  TEST_FUNC constexpr by_value operator++(int)
  {
    auto prev = *this;
    ++*this;
    return prev;
  }
  TEST_FUNC friend constexpr bool operator==(by_value a, by_value b)
  {
    return a.pos == b.pos;
  }
  TEST_FUNC friend constexpr bool operator!=(by_value a, by_value b)
  {
    return !(a == b);
  }
};

static_assert(cuda::std::forward_iterator<by_value>);
static_assert(
  cuda::std::is_same_v<cuda::std::iterator_traits<by_value>::iterator_category, cuda::std::input_iterator_tag>);

struct non_assignable
{
  int data;
  TEST_FUNC constexpr explicit non_assignable(int n)
      : data(n)
  {}
  non_assignable(const non_assignable&)            = delete;
  non_assignable& operator=(const non_assignable&) = delete;
  TEST_FUNC friend constexpr bool operator==(const non_assignable& a, const non_assignable& b)
  {
    return a.data == b.data;
  }
  TEST_FUNC constexpr operator int() const
  {
    return data;
  }
};

struct make_value
{
  TEST_FUNC constexpr non_assignable operator()(int n) const
  {
    return non_assignable{n};
  }
};

TEST_FUNC constexpr bool test()
{
  const int values[]   = {1, 2, 2, 3};
  const int pattern[]  = {2, 2};
  const int permuted[] = {3, 2, 1, 2};
  by_value first{values};
  by_value last{values + 4};
  assert(cuda::std::min_element(first, last) == first);
  assert(cuda::std::max_element(first, last).pos == values + 3);
  assert(cuda::std::minmax_element(first, last).second.pos == values + 3);
  assert(cuda::std::find_end(first, last, pattern, pattern + 2).pos == values + 1);
  assert(cuda::std::search(first, last, pattern, pattern + 2).pos == values + 1);
  assert(cuda::std::search_n(first, last, 2, 2).pos == values + 1);
  assert(cuda::std::is_permutation(first, last, permuted, permuted + 4));

  auto range           = cuda::std::views::iota(1, 5);
  const int reversed[] = {4, 3, 2, 1};
  assert(cuda::std::is_permutation(range.begin(), range.end(), reversed, reversed + 4));
  assert(!cuda::std::is_permutation(reversed, reversed + 3, range.begin(), range.end(), cuda::std::equal_to<>{}));

  // Reread the previous input iterator instead of storing a copy of its value.
  auto transformed = cuda::std::views::transform(values, make_value{});
  static_assert(cuda::std::forward_iterator<decltype(transformed.begin())>);
  int output[4] = {};
  auto end      = cuda::std::unique_copy(transformed.begin(), transformed.end(), cpp17_output_iterator<int*>{output});
  assert(base(end) == output + 3);
  assert(output[0] == 1 && output[1] == 2 && output[2] == 3);
  return true;
}

#if !_CCCL_TILE_COMPILATION() // sample is a host/device algorithm.
TEST_HOST_DEVICE_FUNC void test_sample()
{
  const int values[] = {1, 2, 3, 4, 5};
  int result[3]      = {};
  cuda::std::minstd_rand generator;
  auto end =
    cuda::std::sample(by_value{values}, by_value{values + 5}, cpp17_output_iterator<int*>{result}, 3, generator);
  assert(base(end) == result + 3);
  assert(result[0] < result[1] && result[1] < result[2]);
}
#endif // !_CCCL_TILE_COMPILATION()

int main(int, char**)
{
#if !_CCCL_TILE_COMPILATION()
  test_sample();
#endif // !_CCCL_TILE_COMPILATION()
  test();
  static_assert(test());
  return 0;
}
