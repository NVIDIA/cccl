//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: a non-__tile__ variable cannot be used in tile code

// template<forward_iterator I1, sentinel_for<I1> S1,
//          forward_iterator I2, sentinel_for<I2> S2, class Proj = identity>
//     requires indirectly_comparable<I1, I2, Pred, Proj1, Proj2>
//     constexpr bool ranges::contains_subrange(I1 first1, S1 last1, I2 first2, S2 last2,
//                                     Pred pred = {}, Proj1 proj1 = {}, Proj2 proj2 = {});       // since C++23

// template<forward_range R1, forward_range R2,
//          class Pred = ranges::equal_to, class Proj1 = identity, class Proj2 = identity>
//     requires indirectly_comparable<iterator_t<R1>, iterator_t<R2>, Pred, Proj1, Proj2>
//     constexpr bool ranges::contains_subrange(R1&& r1, R2&& r2, Pred pred = {},
//                                              Proj1 proj1 = {}, Proj2 proj2 = {});                 // since C++23

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "almost_satisfies_types.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "type_algorithms.h"

#if TEST_STD_VER > 2017
template <class Iter1, class Sent1 = Iter1, class Iter2 = int*, class Sent2 = Iter2>
concept HasContainsSubrangeIt = requires(Iter1 first1, Sent1 last1, Iter2 first2, Sent2 last2) {
  cuda::std::ranges::contains_subrange(first1, last1, first2, last2);
};
#else
template <class Iter1, class Sent1 = Iter1, class Iter2 = int*, class Sent2 = Iter2, class = void>
inline constexpr bool HasContainsSubrangeIt = false;

template <class Iter1, class Sent1, class Iter2, class Sent2>
inline constexpr bool HasContainsSubrangeIt<
  Iter1,
  Sent1,
  Iter2,
  Sent2,
  cuda::std::void_t<decltype(cuda::std::ranges::contains_subrange(cuda::std::declval<Iter1&>(),
                                                                  cuda::std::declval<Sent1&>(),
                                                                  cuda::std::declval<Iter2&>(),
                                                                  cuda::std::declval<Sent2&>()))>> = true;
#endif

static_assert(HasContainsSubrangeIt<int*>);
static_assert(!HasContainsSubrangeIt<ForwardIteratorNotDerivedFrom>);
static_assert(!HasContainsSubrangeIt<ForwardIteratorNotIncrementable>);
static_assert(!HasContainsSubrangeIt<int*, SentinelForNotSemiregular>);
static_assert(!HasContainsSubrangeIt<int*, int*, int**>); // not indirectly comparable
static_assert(!HasContainsSubrangeIt<int*, SentinelForNotWeaklyEqualityComparableWith>);
static_assert(!HasContainsSubrangeIt<int*, int*, ForwardIteratorNotDerivedFrom>);
static_assert(!HasContainsSubrangeIt<int*, int*, ForwardIteratorNotIncrementable>);
static_assert(!HasContainsSubrangeIt<int*, int*, int*, SentinelForNotSemiregular>);
static_assert(!HasContainsSubrangeIt<int*, int*, int*, SentinelForNotWeaklyEqualityComparableWith>);

#if TEST_STD_VER > 2017
template <class Range1, class Range2 = UncheckedRange<int*>>
concept HasContainsSubrangeR = requires(Range1&& range1, Range2&& range2) {
  cuda::std::ranges::contains_subrange(cuda::std::forward<Range1>(range1), cuda::std::forward<Range2>(range2));
};
#else
template <class Range1, class Range2 = UncheckedRange<int*>, class = void>
inline constexpr bool HasContainsSubrangeR = false;

template <class Range1, class Range2>
inline constexpr bool HasContainsSubrangeR<Range1,
                                           Range2,
                                           cuda::std::void_t<decltype(cuda::std::ranges::contains_subrange(
                                             cuda::std::declval<Range1>(), cuda::std::declval<Range2>()))>> = true;
#endif

static_assert(HasContainsSubrangeR<UncheckedRange<int*>>);
static_assert(!HasContainsSubrangeR<ForwardRangeNotDerivedFrom>);
static_assert(!HasContainsSubrangeR<ForwardIteratorNotIncrementable>);
static_assert(!HasContainsSubrangeR<ForwardRangeNotSentinelSemiregular>);
static_assert(!HasContainsSubrangeR<ForwardRangeNotSentinelEqualityComparableWith>);
static_assert(!HasContainsSubrangeR<UncheckedRange<int*>, UncheckedRange<int**>>); // not indirectly comparable
static_assert(!HasContainsSubrangeR<UncheckedRange<int*>, ForwardRangeNotDerivedFrom>);
static_assert(!HasContainsSubrangeR<UncheckedRange<int*>, ForwardRangeNotIncrementable>);
static_assert(!HasContainsSubrangeR<UncheckedRange<int*>, ForwardRangeNotSentinelSemiregular>);
static_assert(!HasContainsSubrangeR<UncheckedRange<int*>, ForwardRangeNotSentinelEqualityComparableWith>);

// `operator==` alone is not enough: the two element types must model equality_comparable_with.
static_assert(HasContainsSubrangeIt<EqualityOnlyA*, EqualityOnlyA*, EqualityOnlyA*>);
static_assert(HasContainsSubrangeR<UncheckedRange<EqualityOnlyA*>, UncheckedRange<EqualityOnlyA*>>);
static_assert(!HasContainsSubrangeIt<EqualityOnlyA*, EqualityOnlyA*, EqualityOnlyB*>);
static_assert(!HasContainsSubrangeR<UncheckedRange<EqualityOnlyA*>, UncheckedRange<EqualityOnlyB*>>);

struct NegatedEqual
{
  TEST_FUNC constexpr bool operator()(int l, int r) const
  {
    return l * -1 == r;
  }
};

struct MinusThree
{
  TEST_FUNC constexpr int operator()(int i) const
  {
    return i - 3;
  }
};

struct Negate
{
  TEST_FUNC constexpr int operator()(int i) const
  {
    return i * -1;
  }
};

template <class Iter1, class Sent1 = Iter1, class Iter2, class Sent2 = Iter2>
TEST_FUNC constexpr void test_iterators()
{
  { // simple tests
    int a[]       = {1, 2, 3, 4, 5, 6};
    int p[]       = {3, 4, 5};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      decltype(auto) ret =
        cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      static_assert(cuda::std::same_as<decltype(ret), bool>);
      assert(ret);
    }
    {
      decltype(auto) ret = cuda::std::ranges::contains_subrange(whole, subrange);
      static_assert(cuda::std::same_as<decltype(ret), bool>);
      assert(ret);
    }
  }

  { // no match
    int a[]       = {1, 2, 3, 4, 5, 6};
    int p[]       = {3, 4, 2};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(!ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(!ret);
    }
  }

  { // range consists of just one element
    int a[]       = {3};
    int p[]       = {3, 4, 2};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(!ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(!ret);
    }
  }

  { // subrange consists of just one element
    int a[]       = {23, 1, 20, 3, 54, 2};
    int p[]       = {3};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(ret);
    }
  }

  { // range has zero length
    cuda::std::array<int, 0> a = {};
    int p[]                    = {3, 4, 2};
    auto whole                 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a.data()), Sent1(Iter1(a.data())));
    auto subrange              = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(!ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(!ret);
    }
  }

  { // subrange has zero length
    int a[]                    = {3, 4, 2};
    cuda::std::array<int, 0> p = {};
    auto whole                 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange              = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p.data()), Sent2(Iter2(p.data())));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(ret);
    }
  }

  { // range and subrange both have zero length
    cuda::std::array<int, 0> a = {};
    cuda::std::array<int, 0> p = {};
    auto whole                 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a.data()), Sent1(Iter1(a.data())));
    auto subrange              = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p.data()), Sent2(Iter2(p.data())));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(ret);
    }
  }

  { // range and subrange are identical
    int a[]       = {3, 4, 11, 32, 54, 2};
    int p[]       = {3, 4, 11, 32, 54, 2};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(ret);
    }
  }

  { // subrange is longer than range
    int a[]       = {3, 4, 2};
    int p[]       = {23, 3, 4, 2, 11, 32, 54, 2};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(!ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(!ret);
    }
  }

  { // subrange is the prefix
    int a[]       = {3, 43, 5, 100, 433, 278, 6457, 900};
    int p[]       = {3, 43, 5};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(ret);
    }
  }

  { // subrange is the suffix
    int a[]       = {3, 43, 5, 7, 68, 100, 433, 900};
    int p[]       = {100, 433, 900};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(ret);
    }
  }

  { // subrange is a subsequence
    int a[]       = {23, 1, 0, 54, 2};
    int p[]       = {1, 0, 2};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(!ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(!ret);
    }
  }

  { // repeated subrange
    int a[]       = {23, 1, 0, 2, 54, 1, 0, 2, 23, 33};
    int p[]       = {1, 0, 2};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret = cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end());
      assert(ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange);
      assert(ret);
    }
  }

  { // check that the predicate is used
    int a[]       = {23, 81, 61, 0, 42, 25, 1, 2, 1, 29, 2};
    int p[]       = {-1, -2, -1};
    auto pred     = NegatedEqual{};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    {
      bool ret =
        cuda::std::ranges::contains_subrange(whole.begin(), whole.end(), subrange.begin(), subrange.end(), pred);
      assert(ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange, pred);
      assert(ret);
    }
  }

  { // check that the projections are used
    int a[]       = {1, 3, 15, 1, 2, 1, 8};
    int p[]       = {2, 1, 2};
    auto whole    = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(cuda::std::end(a))));
    auto subrange = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(cuda::std::end(p))));
    auto proj1    = MinusThree{};
    auto proj2    = Negate{};
    {
      bool ret = cuda::std::ranges::contains_subrange(
        whole.begin(), whole.end(), subrange.begin(), subrange.end(), {}, proj1, proj2);
      assert(ret);
    }
    {
      bool ret = cuda::std::ranges::contains_subrange(whole, subrange, {}, proj1, proj2);
      assert(ret);
    }
  }
}

template <class Iter1>
struct TestIter2
{
  template <class Iter2>
  TEST_FUNC constexpr void operator()() const
  {
    test_iterators<Iter1, Iter1, Iter2, Iter2>();
    test_iterators<Iter1, Iter1, Iter2, sized_sentinel<Iter2>>();
    test_iterators<Iter1, sized_sentinel<Iter1>, Iter2, Iter2>();
    test_iterators<Iter1, sized_sentinel<Iter1>, Iter2, sized_sentinel<Iter2>>();
  }
};

struct TestIter1
{
  template <class Iter1>
  TEST_FUNC constexpr void operator()() const
  {
    types::for_each(types::forward_iterator_list<int*>{}, TestIter2<Iter1>{});
  }
};

struct AlwaysTrue
{
  TEST_FUNC constexpr bool operator()(int) const
  {
    return true;
  }
};

TEST_FUNC constexpr bool test()
{
  types::for_each(types::forward_iterator_list<int*>{}, TestIter1{});

  // filter_view caches begin() with construct_at, which is not constexpr before C++20.
  if (TEST_STD_VER >= 2020 || !TEST_IS_CONSTANT_EVALUATED())
  {
    assert(cuda::std::ranges::contains_subrange(
      cuda::std::views::iota(0, 5), cuda::std::views::iota(0, 5) | cuda::std::views::filter(AlwaysTrue{})));
  }
  assert(!cuda::std::ranges::contains_subrange(
    cuda::std::views::iota(0ULL, 42ULL), cuda::std::views::iota(0ULL, 1ULL << 32)));

  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)

  return 0;
}
