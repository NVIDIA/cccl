//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// cuda::std::ranges::chunk_by_view::iterator

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;

// Asymmetric and non-transitive. Each element must be compared with its immediate neighbor.
struct Consecutive
{
  TEST_FUNC constexpr bool operator()(int left, int right) const
  {
    return left + 1 == right;
  }
};

template <class Iter, class Sent>
TEST_FUNC constexpr void test_iterator()
{
  int values[] = {1, 2, 3, 5, 8, 9};
  ranges::subrange<Iter, Sent> input{Iter(values), Sent(Iter(values + 6))};
  auto chunks = cuda::std::views::chunk_by(input, Consecutive{});

  using View     = decltype(chunks);
  using Iterator = ranges::iterator_t<View>;
  using Concept  = cuda::std::conditional_t<cuda::std::bidirectional_iterator<Iter>,
                                            cuda::std::bidirectional_iterator_tag,
                                            cuda::std::forward_iterator_tag>;
  using Sentinel = cuda::std::conditional_t<cuda::std::same_as<Iter, Sent>, Iterator, cuda::std::default_sentinel_t>;
  static_assert(ranges::view<View>);
  static_assert(ranges::forward_range<View>);
  static_assert(ranges::bidirectional_range<View> == ranges::bidirectional_range<decltype(input)>);
  static_assert(ranges::common_range<View> == ranges::common_range<decltype(input)>);
  static_assert(!ranges::random_access_range<View>);
  static_assert(!ranges::borrowed_range<View>);
  static_assert(!ranges::sized_range<View>);
  static_assert(!ranges::range<const View>);
  static_assert(cuda::std::same_as<typename Iterator::iterator_concept, Concept>);
  static_assert(cuda::std::same_as<typename Iterator::iterator_category, cuda::std::input_iterator_tag>);
  static_assert(cuda::std::same_as<typename Iterator::difference_type, cuda::std::iter_difference_t<Iter>>);
  static_assert(cuda::std::same_as<ranges::range_value_t<View>, ranges::subrange<Iter>>);
  static_assert(cuda::std::same_as<ranges::range_reference_t<View>, ranges::subrange<Iter>>);
  static_assert(cuda::std::same_as<ranges::sentinel_t<View>, Sentinel>);

  Iterator singular{};
  assert(singular == Iterator{});
  assert(singular == cuda::std::default_sentinel);

  auto it = chunks.begin();
  assert(it != chunks.end());
  assert(cuda::std::default_sentinel != it);
  assert((*it).begin() == Iter(values));
  assert((*it).end() == Iter(values + 3));
  auto first = it++;
  assert(first == chunks.begin());
  assert(first != it);
  assert((*it).begin() == Iter(values + 3));
  assert((*it).end() == Iter(values + 4));
  assert(&++it == &it);
  assert((*it).begin() == Iter(values + 4));
  assert((*it).end() == Iter(values + 6));
  assert(++it == chunks.end());
  assert(cuda::std::default_sentinel == it);

  if constexpr (ranges::bidirectional_range<View>)
  {
    auto last = it--;
    assert(last == chunks.end());
    assert((*it).begin() == Iter(values + 4));
    assert((*it).end() == Iter(values + 6));
    assert(&--it == &it);
    assert((*it).begin() == Iter(values + 3));
    assert((*it).end() == Iter(values + 4));
    assert(--it == first);
    assert((*it).end() == Iter(values + 3));
  }
}

TEST_FUNC constexpr bool test()
{
  using Forward = forward_iterator<int*>;
  using Bidi    = bidirectional_iterator<int*>;
  test_iterator<Forward, Forward>();
  test_iterator<Forward, sentinel_wrapper<Forward>>();
  test_iterator<Bidi, Bidi>();
  test_iterator<Bidi, sentinel_wrapper<Bidi>>();
  test_iterator<int*, int*>();

  int values[] = {1, 2, 3};
  auto one     = cuda::std::views::chunk_by(values, Consecutive{});
  assert(++one.begin() == one.end());
  assert(--one.end() == one.begin());
  (*one.begin()).front() = 9;
  assert(values[0] == 9);

  int repeated[] = {1, 1, 1};
  auto many      = cuda::std::views::chunk_by(repeated, Consecutive{});
  auto it        = many.begin();
  for (int i = 0; i != 3; ++i, ++it)
  {
    assert((*it).begin() == repeated + i);
    assert((*it).end() == repeated + i + 1);
  }
  assert(it == many.end());
  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  return 0;
}
