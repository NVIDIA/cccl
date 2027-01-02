//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// <ranges>

// class enumerate_view

// class enumerate_view::iterator

// friend constexpr strong_ordering operator<=>(const iterator& x, const iterator& y) noexcept;

// Without operator<=>, the iterator provides operator<, operator>, operator<= and operator>= instead.

#include <cuda/std/cassert>
#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#  include <cuda/std/compare>
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/tuple>

#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

template <class Iter1, class Iter2>
TEST_FUNC constexpr void compareOperatorTest(const Iter1& iter1, const Iter2& iter2)
{
  assert(!(iter1 < iter1));
  assert(iter1 < iter2);
  assert(!(iter2 < iter1));

  assert(iter1 <= iter1);
  assert(iter1 <= iter2);
  assert(!(iter2 <= iter1));

  assert(!(iter1 > iter1));
  assert(!(iter1 > iter2));
  assert(iter2 > iter1);

  assert(iter1 >= iter1);
  assert(!(iter1 >= iter2));
  assert(iter2 >= iter1);

  assert(iter1 == iter1);
  assert(!(iter1 == iter2));
  assert(iter2 == iter2);

  assert(!(iter1 != iter1));
  assert(iter1 != iter2);
  assert(!(iter2 != iter2));
}

template <class Iter>
TEST_FUNC constexpr void relationalOperatorsAreNoexceptTest(const Iter& it1, const Iter& it2)
{
  static_assert(cuda::std::same_as<decltype(it1 < it2), bool>);
  static_assert(cuda::std::same_as<decltype(it1 > it2), bool>);
  static_assert(cuda::std::same_as<decltype(it1 <= it2), bool>);
  static_assert(cuda::std::same_as<decltype(it1 >= it2), bool>);
  static_assert(noexcept(it1 < it2));
  static_assert(noexcept(it1 > it2));
  static_assert(noexcept(it1 <= it2));
  static_assert(noexcept(it1 >= it2));
}

template <typename Iter>
TEST_FUNC constexpr void testBase_with_CommonRange()
{
  using CommonRange = MinimalRange<Iter, Iter>;
  static_assert(cuda::std::ranges::range<CommonRange>);
  static_assert(cuda::std::ranges::common_range<CommonRange>);

  int arr[] = {94, 1, 2, 82};

  CommonRange range{Iter{arr}, Iter{arr + 4}};

  auto ev = range | cuda::std::views::enumerate;

  const auto it1 = ev.begin();
  assert(*it1 == cuda::std::make_tuple(0, 94));
  const auto it2 = ++ev.begin();
  assert(*it2 == cuda::std::make_tuple(1, 1));

#if TEST_HAS_SPACESHIP()
  decltype(auto) result = it1 <=> it2;
  static_assert(cuda::std::same_as<decltype(result), cuda::std::strong_ordering>);
  static_assert(noexcept(operator<=>(it1, it2)));

  assert(result == cuda::std::strong_ordering::less);
  assert((it1 <=> it1) == cuda::std::strong_ordering::equal);
  assert((it2 <=> it2) == cuda::std::strong_ordering::equal);
  assert((it2 <=> it1) == cuda::std::strong_ordering::greater);
#endif // TEST_HAS_SPACESHIP()
  relationalOperatorsAreNoexceptTest(it1, it2);

  compareOperatorTest(it1, it2);
}

template <typename Iter>
TEST_FUNC constexpr void testBase_with_NonCommonRange()
{
  using Sent           = sentinel_wrapper<Iter>;
  using NonCommonRange = MinimalRange<Iter, Sent>;
  static_assert(!cuda::std::ranges::common_range<NonCommonRange>);

  int arr[] = {94, 1, 2, 82};

  NonCommonRange range{Iter{arr}, Sent{Iter{arr + 4}}};

  auto ev = range | cuda::std::views::enumerate;

  const auto it1 = ev.begin();
  assert(*it1 == cuda::std::make_tuple(0, 94));
  const auto it2 = ++ev.begin();
  assert(*it2 == cuda::std::make_tuple(1, 1));

#if TEST_HAS_SPACESHIP()
  decltype(auto) result = it1 <=> it2;
  static_assert(cuda::std::same_as<decltype(result), cuda::std::strong_ordering>);
  static_assert(noexcept(operator<=>(it1, it2)));

  assert(result == cuda::std::strong_ordering::less);
  assert((it1 <=> it1) == cuda::std::strong_ordering::equal);
  assert((it2 <=> it2) == cuda::std::strong_ordering::equal);
  assert((it2 <=> it1) == cuda::std::strong_ordering::greater);
#endif // TEST_HAS_SPACESHIP()
  relationalOperatorsAreNoexceptTest(it1, it2);

  compareOperatorTest(it1, it2);
}

TEST_FUNC constexpr bool test()
{
  testBase_with_CommonRange<forward_iterator<int*>>();
  testBase_with_CommonRange<bidirectional_iterator<int*>>();
  testBase_with_CommonRange<random_access_iterator<int*>>();
  testBase_with_CommonRange<contiguous_iterator<int*>>();
  testBase_with_CommonRange<int*>();
  testBase_with_CommonRange<int const*>();

  testBase_with_NonCommonRange<cpp17_input_iterator<int*>>();
  testBase_with_NonCommonRange<forward_iterator<int*>>();
  testBase_with_NonCommonRange<bidirectional_iterator<int*>>();
  testBase_with_NonCommonRange<random_access_iterator<int*>>();
  testBase_with_NonCommonRange<contiguous_iterator<int*>>();
  testBase_with_NonCommonRange<int*>();
  testBase_with_NonCommonRange<int const*>();

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
