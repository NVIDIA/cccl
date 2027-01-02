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

// constexpr iterator& operator+=(difference_type x)
//   requires random_access_range<Base>;
// constexpr iterator& operator-=(difference_type x)
//   requires random_access_range<Base>;

//    friend constexpr iterator operator+(const iterator& x, difference_type y)
//      requires random_access_range<Base>;
//    friend constexpr iterator operator+(difference_type x, const iterator& y)
//      requires random_access_range<Base>;
//    friend constexpr iterator operator-(const iterator& x, difference_type y)
//      requires random_access_range<Base>;
//    friend constexpr difference_type operator-(const iterator& x, const iterator& y) noexcept;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "test_iterators.h"
#include "test_macros.h"

// Concepts.

template <typename T, typename U>
_CCCL_CONCEPT HasPlusEqual = _CCCL_REQUIRES_EXPR((T, U), T t, U u)((t += u));

template <typename T, typename U>
_CCCL_CONCEPT HasMinusEqual = _CCCL_REQUIRES_EXPR((T, U), T t, U u)((t -= u));

template <typename T, typename U>
_CCCL_CONCEPT HasPlus = _CCCL_REQUIRES_EXPR((T, U), T t, U u)((t + u));

// `iterator - difference_type` yields an iterator.
template <typename T>
_CCCL_CONCEPT HasMinusOffset = _CCCL_REQUIRES_EXPR((T), T t, cuda::std::iter_difference_t<T> n)(_Same_as(T)(t - n));

// `iterator - iterator`, `iterator - sentinel` and `sentinel - iterator` yield a distance. Every base range below has
// `ptrdiff_t` as its difference type.
template <typename T, typename U>
_CCCL_CONCEPT HasMinusDistance = _CCCL_REQUIRES_EXPR((T, U), T t, U u)(_Same_as(cuda::std::ptrdiff_t)(t - u));

// Iterator types.

template <class BaseRange>
using EnumerateIter = cuda::std::ranges::iterator_t<cuda::std::ranges::enumerate_view<BaseRange>>;

template <class BaseRange>
using EnumerateSent = cuda::std::ranges::sentinel_t<cuda::std::ranges::enumerate_view<BaseRange>>;

// SFINAE.

using CommonRandomAccessRange = cuda::std::ranges::subrange<int*>;
static_assert(cuda::std::ranges::common_range<CommonRandomAccessRange>);
static_assert(cuda::std::ranges::random_access_range<CommonRandomAccessRange>);
static_assert(cuda::std::sized_sentinel_for<cuda::std::ranges::iterator_t<CommonRandomAccessRange>,
                                            cuda::std::ranges::iterator_t<CommonRandomAccessRange>>);
static_assert(HasPlusEqual<EnumerateIter<CommonRandomAccessRange>, int>);
static_assert(HasMinusEqual<EnumerateIter<CommonRandomAccessRange>, int>);
static_assert(HasPlus<EnumerateIter<CommonRandomAccessRange>, int>);
static_assert(HasPlus<int, EnumerateIter<CommonRandomAccessRange>>);
static_assert(HasMinusOffset<EnumerateIter<CommonRandomAccessRange>>);
static_assert(cuda::std::same_as<EnumerateIter<CommonRandomAccessRange>, EnumerateSent<CommonRandomAccessRange>>);
static_assert(HasMinusDistance<EnumerateIter<CommonRandomAccessRange>, EnumerateIter<CommonRandomAccessRange>>);

using NonCommonRandomAccessRange =
  cuda::std::ranges::subrange<cuda::std::counted_iterator<int*>, cuda::std::default_sentinel_t>;
static_assert(!cuda::std::ranges::common_range<NonCommonRandomAccessRange>);
static_assert(cuda::std::ranges::random_access_range<NonCommonRandomAccessRange>);
static_assert(cuda::std::sized_sentinel_for<cuda::std::ranges::iterator_t<NonCommonRandomAccessRange>,
                                            cuda::std::ranges::iterator_t<NonCommonRandomAccessRange>>);
static_assert(HasPlusEqual<EnumerateIter<NonCommonRandomAccessRange>, int>);
static_assert(HasMinusEqual<EnumerateIter<NonCommonRandomAccessRange>, int>);
static_assert(HasPlus<EnumerateIter<NonCommonRandomAccessRange>, int>);
static_assert(HasPlus<int, EnumerateIter<NonCommonRandomAccessRange>>);
static_assert(HasMinusOffset<EnumerateIter<NonCommonRandomAccessRange>>);
static_assert(HasMinusDistance<EnumerateIter<NonCommonRandomAccessRange>, EnumerateIter<NonCommonRandomAccessRange>>);
// `counted_iterator` is a sized sentinel for `default_sentinel_t`.
static_assert(HasMinusDistance<EnumerateIter<NonCommonRandomAccessRange>, EnumerateSent<NonCommonRandomAccessRange>>);
static_assert(HasMinusDistance<EnumerateSent<NonCommonRandomAccessRange>, EnumerateIter<NonCommonRandomAccessRange>>);

using NonRandomAccessRange = cuda::std::ranges::subrange<bidirectional_iterator<int*>>;
static_assert(!cuda::std::ranges::random_access_range<NonRandomAccessRange>);
static_assert(cuda::std::ranges::bidirectional_range<NonRandomAccessRange>);
static_assert(!cuda::std::sized_sentinel_for<cuda::std::ranges::iterator_t<NonRandomAccessRange>,
                                             cuda::std::ranges::iterator_t<NonRandomAccessRange>>);
static_assert(!HasPlusEqual<EnumerateIter<NonRandomAccessRange>, int>);
static_assert(!HasMinusEqual<EnumerateIter<NonRandomAccessRange>, int>);
static_assert(!HasPlus<EnumerateIter<NonRandomAccessRange>, int>);
static_assert(!HasPlus<int, EnumerateIter<NonRandomAccessRange>>);
static_assert(!HasMinusOffset<EnumerateIter<NonRandomAccessRange>>);
// The base is not sized, so `end()` returns a sentinel, and the base iterators cannot measure the distance to it.
static_assert(!cuda::std::same_as<EnumerateIter<NonRandomAccessRange>, EnumerateSent<NonRandomAccessRange>>);
static_assert(!HasMinusDistance<EnumerateIter<NonRandomAccessRange>, EnumerateSent<NonRandomAccessRange>>);
static_assert(!HasMinusDistance<EnumerateSent<NonRandomAccessRange>, EnumerateIter<NonRandomAccessRange>>);
// The distance between two iterators comes from their indices, so it needs nothing from the base.
static_assert(HasMinusDistance<EnumerateIter<NonRandomAccessRange>, EnumerateIter<NonRandomAccessRange>>);

template <typename Iter>
TEST_FUNC constexpr void test_with_common_range()
{
  using CommonRange = cuda::std::ranges::subrange<Iter>;
  static_assert(cuda::std::ranges::common_range<CommonRange>);

  int arr[] = {94, 1, 2, 82};
  Iter baseIt{arr};
  Iter baseSt{arr + 4};

  CommonRange range{baseIt, baseSt};

  auto ev = range | cuda::std::views::enumerate;

  using DifferenceT = cuda::std::ranges::range_difference_t<decltype(ev)>;
  using IteratorT   = cuda::std::ranges::iterator_t<decltype(ev)>;

  // constexpr iterator& operator+=(difference_type x)
  {
    auto it = ev.begin();
    constexpr DifferenceT diff{3};

    decltype(auto) resultIt = (it += diff);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT&>);

    assert(resultIt == it);
    assert(base(resultIt.base()) == &arr[3]);
    assert(*resultIt.base() == 82);
  }

  // constexpr iterator& operator-=(difference_type x)
  {
    auto it = ev.end();
    constexpr DifferenceT diff{4};

    decltype(auto) resultIt = (it -= diff);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT&>);

    assert(resultIt == it);
    assert(base(resultIt.base()) == &arr[0]);
    assert(*resultIt.base() == 94);
  }

  //    friend constexpr iterator operator+(const iterator& x, difference_type y)
  {
    auto it = ev.begin();
    constexpr DifferenceT diff{3};

    decltype(auto) resultIt = (it + diff);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT>);

    assert(base(resultIt.base()) == &arr[3]);
    assert(*resultIt.base() == 82);
  }

  //    friend constexpr iterator operator+(difference_type x, const iterator& y)
  {
    auto it = ev.begin();
    constexpr DifferenceT diff{3};

    decltype(auto) resultIt = (diff + it);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT>);

    assert(base(resultIt.base()) == &arr[3]);
    assert(*resultIt.base() == 82);
  }

  //    friend constexpr iterator operator-(const iterator& x, difference_type y)
  {
    auto it = ev.end();
    constexpr DifferenceT diff{4};

    decltype(auto) resultIt = (it - diff);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT>);

    assert(base(resultIt.base()) == &arr[0]);
    assert(*resultIt.base() == 94);
  }

  //    friend constexpr difference_type operator-(const iterator& x, const iterator& y) noexcept;
  {
    auto it1 = ev.begin();
    auto it2 = ev.end();

    decltype(auto) resultIt = (it2 - it1);
    static_assert(cuda::std::same_as<decltype(resultIt), DifferenceT>);
    static_assert(noexcept(it1 - it2));

    assert(resultIt == DifferenceT{4});
    assert(((it2 - DifferenceT{1}) - (it1 + DifferenceT{1})) == DifferenceT{2});
  }
}

template <typename Iter, typename Sent = sentinel_wrapper<Iter>>
TEST_FUNC constexpr void test_with_noncommon_range()
{
  using NonCommonRange = cuda::std::ranges::subrange<Iter, Sent>;
  static_assert(!cuda::std::ranges::common_range<NonCommonRange>);

  int arr[] = {94, 1, 2, 82};
  Iter baseIt{arr};
  Sent baseSt{Iter{arr + 4}};

  NonCommonRange range{baseIt, baseSt};

  auto ev = range | cuda::std::views::enumerate;

  using DifferenceT = cuda::std::ranges::range_difference_t<decltype(ev)>;
  using IteratorT   = cuda::std::ranges::iterator_t<decltype(ev)>;

  // constexpr iterator& operator+=(difference_type x)
  {
    auto it = ev.begin();
    constexpr DifferenceT diff{3};
    decltype(auto) resultIt = (it += diff);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT&>);

    assert(resultIt == it);
    assert(base(it.base()) == &arr[3]);
    assert(*it.base() == 82);
  }

  // constexpr iterator& operator-=(difference_type x)
  {
    constexpr DifferenceT diff{4};
    auto it = ev.begin() + diff;

    decltype(auto) resultIt = (it -= diff);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT&>);

    assert(resultIt == it);
    assert(base(resultIt.base()) == &arr[0]);
    assert(*resultIt.base() == 94);
  }

  //    friend constexpr iterator operator+(const iterator& x, difference_type y)
  {
    auto it = ev.begin();
    constexpr DifferenceT diff{3};

    decltype(auto) resultIt = (it + diff);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT>);

    assert(base(resultIt.base()) == &arr[3]);
    assert(*resultIt.base() == 82);
  }

  //    friend constexpr iterator operator+(difference_type x, const iterator& y)
  {
    auto it = ev.begin();
    constexpr DifferenceT diff{3};

    decltype(auto) resultIt = (diff + it);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT>);

    assert(base(resultIt.base()) == &arr[3]);
    assert(*resultIt.base() == 82);
  }

  //    friend constexpr iterator operator-(const iterator& x, difference_type y)
  {
    constexpr DifferenceT diff{4};
    auto it = ev.begin() + diff;

    decltype(auto) resultIt = (it - diff);
    static_assert(cuda::std::same_as<decltype(resultIt), IteratorT>);

    assert(base(resultIt.base()) == &arr[0]);
    assert(*resultIt.base() == 94);
  }

  //    friend constexpr difference_type operator-(const iterator& x, const iterator& y) noexcept;
  {
    auto it1 = ev.begin();
    auto it2 = ev.begin() + DifferenceT{3};

    decltype(auto) result = (it2 - it1);
    static_assert(cuda::std::same_as<decltype(result), DifferenceT>);
    static_assert(noexcept(it2 - it1));

    assert(result == DifferenceT{3});
    assert((it1 - it2) == DifferenceT{-3});
  }
}

// friend constexpr range_difference_t<Base> operator-(const iterator& x, const sentinel& y)
//   requires sized_sentinel_for<sentinel_t<Base>, iterator_t<Base>>;
// friend constexpr range_difference_t<Base> operator-(const sentinel& x, const iterator& y)
//   requires sized_sentinel_for<sentinel_t<Base>, iterator_t<Base>>;
TEST_FUNC constexpr void test_with_counted_range()
{
  int arr[] = {94, 1, 2, 82};
  NonCommonRandomAccessRange range{cuda::std::counted_iterator<int*>{arr, 4}, cuda::std::default_sentinel};

  auto ev           = range | cuda::std::views::enumerate;
  using DifferenceT = cuda::std::ranges::range_difference_t<decltype(ev)>;

  auto it = ev.begin() + DifferenceT{1};
  auto st = ev.end();
  static_assert(cuda::std::same_as<decltype(it - st), DifferenceT>);
  static_assert(cuda::std::same_as<decltype(st - it), DifferenceT>);
  assert((st - it) == DifferenceT{3});
  assert((it - st) == DifferenceT{-3});
}

TEST_FUNC constexpr bool test()
{
  test_with_common_range<random_access_iterator<int*>>();
  test_with_common_range<contiguous_iterator<int*>>();
  test_with_common_range<int*>();
  test_with_common_range<int const*>();

  test_with_noncommon_range<random_access_iterator<int*>>();
  test_with_noncommon_range<contiguous_iterator<int*>>();
  test_with_noncommon_range<int*>();
  test_with_noncommon_range<int const*>();

  test_with_counted_range();

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
