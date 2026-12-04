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

// template<forward_iterator I1, sentinel_for<I1> S1, forward_iterator I2,
//          sentinel_for<I2> S2, class Pred = ranges::equal_to,
//          class Proj1 = identity, class Proj2 = identity>
//   requires indirectly_comparable<I1, I2, Pred, Proj1, Proj2>
//   constexpr subrange<I1>
//     ranges::search(I1 first1, S1 last1, I2 first2, S2 last2, Pred pred = {},
//                    Proj1 proj1 = {}, Proj2 proj2 = {});
// template<forward_range R1, forward_range R2, class Pred = ranges::equal_to,
//          class Proj1 = identity, class Proj2 = identity>
//   requires indirectly_comparable<iterator_t<R1>, iterator_t<R2>, Pred, Proj1, Proj2>
//   constexpr borrowed_subrange_t<R1>
//     ranges::search(R1&& r1, R2&& r2, Pred pred = {},
//                    Proj1 proj1 = {}, Proj2 proj2 = {});

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/ranges>

#include "almost_satisfies_types.h"
#include "test_iterators.h"
#include "test_macros.h"

#if TEST_STD_VER > 2017
template <class Iter1, class Sent1 = Iter1, class Iter2 = int*, class Sent2 = Iter2>
concept HasSearchIt = requires(Iter1 first1, Sent1 last1, Iter2 first2, Sent2 last2) {
  cuda::std::ranges::search(first1, last1, first2, last2);
};
#else
template <class Iter1, class Sent1 = Iter1, class Iter2 = int*, class Sent2 = Iter2, class = void>
inline constexpr bool HasSearchIt = false;

template <class Iter1, class Sent1, class Iter2, class Sent2>
inline constexpr bool HasSearchIt<
  Iter1,
  Sent1,
  Iter2,
  Sent2,
  cuda::std::void_t<decltype(cuda::std::ranges::search(cuda::std::declval<Iter1&>(),
                                                       cuda::std::declval<Sent1&>(),
                                                       cuda::std::declval<Iter2&>(),
                                                       cuda::std::declval<Sent2&>()))>> = true;
#endif

static_assert(HasSearchIt<int*>);
static_assert(!HasSearchIt<ForwardIteratorNotDerivedFrom>);
static_assert(!HasSearchIt<ForwardIteratorNotIncrementable>);
static_assert(!HasSearchIt<int*, SentinelForNotSemiregular>);
static_assert(!HasSearchIt<int*, int*, int**>); // not indirectly comparable
static_assert(!HasSearchIt<int*, SentinelForNotWeaklyEqualityComparableWith>);
static_assert(!HasSearchIt<int*, int*, ForwardIteratorNotDerivedFrom>);
static_assert(!HasSearchIt<int*, int*, ForwardIteratorNotIncrementable>);
static_assert(!HasSearchIt<int*, int*, int*, SentinelForNotSemiregular>);
static_assert(!HasSearchIt<int*, int*, int*, SentinelForNotWeaklyEqualityComparableWith>);

#if TEST_STD_VER > 2017
template <class Range1, class Range2 = UncheckedRange<int*>>
concept HasSearchR = requires(Range1 range1, Range2 range2) { cuda::std::ranges::search(range1, range2); };
#else
template <class Range1, class Range2 = UncheckedRange<int*>, class = void>
inline constexpr bool HasSearchR = false;

template <class Range1, class Range2>
inline constexpr bool HasSearchR<
  Range1,
  Range2,
  cuda::std::void_t<decltype(cuda::std::ranges::search(cuda::std::declval<Range1&>(), cuda::std::declval<Range2&>()))>> =
  true;
#endif

static_assert(HasSearchR<UncheckedRange<int*>>);
static_assert(!HasSearchR<ForwardRangeNotDerivedFrom>);
static_assert(!HasSearchR<ForwardIteratorNotIncrementable>);
static_assert(!HasSearchR<ForwardRangeNotSentinelSemiregular>);
static_assert(!HasSearchR<ForwardRangeNotSentinelEqualityComparableWith>);
static_assert(!HasSearchR<UncheckedRange<int*>, UncheckedRange<int**>>); // not indirectly comparable
static_assert(!HasSearchR<UncheckedRange<int*>, ForwardRangeNotDerivedFrom>);
static_assert(!HasSearchR<UncheckedRange<int*>, ForwardRangeNotIncrementable>);
static_assert(!HasSearchR<UncheckedRange<int*>, ForwardRangeNotSentinelSemiregular>);
static_assert(!HasSearchR<UncheckedRange<int*>, ForwardRangeNotSentinelEqualityComparableWith>);

// `operator==` alone is not enough: the two element types must model equality_comparable_with.
static_assert(HasSearchIt<EqualityOnlyA*, EqualityOnlyA*, EqualityOnlyA*>);
static_assert(HasSearchR<UncheckedRange<EqualityOnlyA*>, UncheckedRange<EqualityOnlyA*>>);
static_assert(!HasSearchIt<EqualityOnlyA*, EqualityOnlyA*, EqualityOnlyB*>);
static_assert(!HasSearchR<UncheckedRange<EqualityOnlyA*>, UncheckedRange<EqualityOnlyB*>>);

struct Greater
{
  TEST_FUNC constexpr bool operator()(int l, int r) const
  {
    return l > r;
  }
};

struct PlusThree
{
  TEST_FUNC constexpr int operator()(int i) const
  {
    return i + 3;
  }
};

struct TimesTwo
{
  TEST_FUNC constexpr int operator()(int i) const
  {
    return i * 2;
  }
};

template <class Iter1, class Sent1, class Iter2, class Sent2 = Iter2>
TEST_FUNC constexpr void test_iterators()
{
  { // simple test
    {
      int a[]            = {1, 2, 3, 4, 5, 6};
      int p[]            = {3, 4};
      decltype(auto) ret = cuda::std::ranges::search(Iter1(a), Sent1(Iter1(a + 6)), Iter2(p), Sent2(Iter2(p + 2)));
      static_assert(cuda::std::same_as<decltype(ret), cuda::std::ranges::subrange<Iter1, Iter1>>);
      assert(base(ret.begin()) == a + 2);
      assert(base(ret.end()) == a + 4);
    }
    {
      int a[]            = {1, 2, 3, 4, 5, 6};
      int p[]            = {3, 4};
      auto range1        = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 6)));
      auto range2        = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 2)));
      decltype(auto) ret = cuda::std::ranges::search(range1, range2);
      static_assert(cuda::std::same_as<decltype(ret), cuda::std::ranges::subrange<Iter1, Iter1>>);
      assert(base(ret.begin()) == a + 2);
      assert(base(ret.end()) == a + 4);
    }
  }

  { // matching part begins at the front
    {
      int a[]  = {7, 5, 3, 7, 3, 6};
      int p[]  = {7, 5, 3};
      auto ret = cuda::std::ranges::search(Iter1(a), Sent1(Iter1(a + 6)), Iter2(p), Sent2(Iter2(p + 3)));
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a + 3);
    }
    {
      int a[]     = {7, 5, 3, 7, 3, 6};
      int p[]     = {7, 5, 3};
      auto range1 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 6)));
      auto range2 = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 3)));
      auto ret    = cuda::std::ranges::search(range1, range2);
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a + 3);
    }
  }

  { // matching part ends at the back
    {
      int a[]  = {9, 3, 6, 4, 8};
      int p[]  = {4, 8};
      auto ret = cuda::std::ranges::search(Iter1(a), Sent1(Iter1(a + 5)), Iter2(p), Sent2(Iter2(p + 2)));
      assert(base(ret.begin()) == a + 3);
      assert(base(ret.end()) == a + 5);
    }
    {
      int a[]     = {9, 3, 6, 4, 8};
      int p[]     = {4, 8};
      auto range1 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 5)));
      auto range2 = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 2)));
      auto ret    = cuda::std::ranges::search(range1, range2);
      assert(base(ret.begin()) == a + 3);
      assert(base(ret.end()) == a + 5);
    }
  }

  { // pattern does not match
    {
      int a[]  = {9, 3, 6, 4, 8};
      int p[]  = {1};
      auto ret = cuda::std::ranges::search(Iter1(a), Sent1(Iter1(a + 5)), Iter2(p), Sent2(Iter2(p + 1)));
      assert(base(ret.begin()) == a + 5);
      assert(base(ret.end()) == a + 5);
    }
    {
      int a[]     = {9, 3, 6, 4, 8};
      int p[]     = {1};
      auto range1 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 5)));
      auto range2 = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 1)));
      auto ret    = cuda::std::ranges::search(range1, range2);
      assert(base(ret.begin()) == a + 5);
      assert(base(ret.end()) == a + 5);
    }
  }

  { // range and pattern are identical
    {
      int a[]  = {6, 7, 8, 9};
      int p[]  = {6, 7, 8, 9};
      auto ret = cuda::std::ranges::search(Iter1(a), Sent1(Iter1(a + 4)), Iter2(p), Sent2(Iter2(p + 4)));
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a + 4);
    }
    {
      int a[]     = {6, 7, 8, 9};
      int p[]     = {6, 7, 8, 9};
      auto range1 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 4)));
      auto range2 = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 4)));
      auto ret    = cuda::std::ranges::search(range1, range2);
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a + 4);
    }
  }

  { // pattern is longer than range
    {
      int a[]  = {6, 7, 8};
      int p[]  = {6, 7, 8, 9};
      auto ret = cuda::std::ranges::search(Iter1(a), Sent1(Iter1(a + 3)), Iter2(p), Sent2(Iter2(p + 4)));
      assert(base(ret.begin()) == a + 3);
      assert(base(ret.end()) == a + 3);
    }
    {
      int a[]     = {6, 7, 8};
      int p[]     = {6, 7, 8, 9};
      auto range1 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 3)));
      auto range2 = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 4)));
      auto ret    = cuda::std::ranges::search(range1, range2);
      assert(base(ret.begin()) == a + 3);
      assert(base(ret.end()) == a + 3);
    }
  }

  { // pattern has zero length
    {
      int a[]                    = {6, 7, 8};
      cuda::std::array<int, 0> p = {};
      auto ret = cuda::std::ranges::search(Iter1(a), Sent1(Iter1(a + 3)), Iter2(p.data()), Sent2(Iter2(p.data())));
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a);
    }
    {
      int a[]                    = {6, 7, 8};
      cuda::std::array<int, 0> p = {};
      auto range1                = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 3)));
      auto range2                = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p.data()), Sent2(Iter2(p.data())));
      auto ret                   = cuda::std::ranges::search(range1, range2);
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a);
    }
  }

  { // range has zero length
    {
      cuda::std::array<int, 0> a = {};
      int p[]                    = {6, 7, 8};
      auto ret = cuda::std::ranges::search(Iter1(a.data()), Sent1(Iter1(a.data())), Iter2(p), Sent2(Iter2(p + 3)));
      assert(base(ret.begin()) == a.data());
      assert(base(ret.end()) == a.data());
    }
    {
      cuda::std::array<int, 0> a = {};
      int p[]                    = {6, 7, 8};
      auto range1                = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a.data()), Sent1(Iter1(a.data())));
      auto range2                = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 3)));
      auto ret                   = cuda::std::ranges::search(range1, range2);
      assert(base(ret.begin()) == a.data());
      assert(base(ret.end()) == a.data());
    }
  }

  { // check that the first match is returned
    {
      int a[]  = {6, 7, 8, 6, 7, 8, 6, 7, 8};
      int p[]  = {6, 7, 8};
      auto ret = cuda::std::ranges::search(Iter1(a), Sent1(Iter1(a + 9)), Iter2(p), Sent2(Iter2(p + 3)));
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a + 3);
    }
    {
      int a[]     = {6, 7, 8, 6, 7, 8, 6, 7, 8};
      int p[]     = {6, 7, 8};
      auto range1 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 9)));
      auto range2 = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 3)));
      auto ret    = cuda::std::ranges::search(range1, range2);
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a + 3);
    }
  }

  { // check that the predicate is used
    {
      int a[]  = {1, 2, 8, 1, 5, 6};
      int p[]  = {7, 0, 4};
      auto ret = cuda::std::ranges::search(Iter1(a), Sent1(Iter1(a + 6)), Iter2(p), Sent2(Iter2(p + 3)), Greater{});
      assert(base(ret.begin()) == a + 2);
      assert(base(ret.end()) == a + 5);
    }
    {
      int a[]     = {1, 2, 8, 1, 5, 6};
      int p[]     = {7, 0, 4};
      auto range1 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 6)));
      auto range2 = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 3)));
      auto ret    = cuda::std::ranges::search(range1, range2, Greater{});
      assert(base(ret.begin()) == a + 2);
      assert(base(ret.end()) == a + 5);
    }
  }

  { // check that the projections are used
    {
      int a[]  = {1, 3, 5, 1, 5, 6};
      int p[]  = {2, 3, 4};
      auto ret = cuda::std::ranges::search(
        Iter1(a), Sent1(Iter1(a + 6)), Iter2(p), Sent2(Iter2(p + 3)), {}, PlusThree{}, TimesTwo{});
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a + 3);
    }
    {
      int a[]     = {1, 3, 5, 1, 5, 6};
      int p[]     = {2, 3, 4};
      auto range1 = cuda::std::ranges::subrange<Iter1, Sent1>(Iter1(a), Sent1(Iter1(a + 6)));
      auto range2 = cuda::std::ranges::subrange<Iter2, Sent2>(Iter2(p), Sent2(Iter2(p + 3)));
      auto ret    = cuda::std::ranges::search(range1, range2, {}, PlusThree{}, TimesTwo{});
      assert(base(ret.begin()) == a);
      assert(base(ret.end()) == a + 3);
    }
  }
}

template <class Iter1, class Sent1 = Iter1>
TEST_FUNC constexpr void test_iterators2()
{
  test_iterators<Iter1, Sent1, forward_iterator<int*>>();
  test_iterators<Iter1, Sent1, forward_iterator<int*>, sized_sentinel<forward_iterator<int*>>>();
  test_iterators<Iter1, Sent1, bidirectional_iterator<int*>>();
  test_iterators<Iter1, Sent1, bidirectional_iterator<int*>, sized_sentinel<bidirectional_iterator<int*>>>();
  test_iterators<Iter1, Sent1, random_access_iterator<int*>>();
  test_iterators<Iter1, Sent1, random_access_iterator<int*>, sized_sentinel<random_access_iterator<int*>>>();
  test_iterators<Iter1, Sent1, contiguous_iterator<int*>>();
  test_iterators<Iter1, Sent1, contiguous_iterator<int*>, sized_sentinel<contiguous_iterator<int*>>>();
  test_iterators<Iter1, Sent1, int*>();
}

TEST_FUNC constexpr bool test()
{
  test_iterators2<forward_iterator<int*>>();
  test_iterators2<forward_iterator<int*>, sized_sentinel<forward_iterator<int*>>>();
  test_iterators2<bidirectional_iterator<int*>>();
  test_iterators2<bidirectional_iterator<int*>, sized_sentinel<bidirectional_iterator<int*>>>();
  test_iterators2<random_access_iterator<int*>>();
  test_iterators2<random_access_iterator<int*>, sized_sentinel<random_access_iterator<int*>>>();
  test_iterators2<contiguous_iterator<int*>>();
  test_iterators2<contiguous_iterator<int*>, sized_sentinel<contiguous_iterator<int*>>>();
  test_iterators2<int*>();

  { // check that cuda::std::invoke is used
    struct S
    {
      int i;

      TEST_FUNC constexpr S identity()
      {
        return *this;
      }

      TEST_FUNC constexpr bool compare(const S& s)
      {
        return i == s.i;
      }
    };
    {
      S a[]    = {{1}, {2}, {3}, {4}};
      S p[]    = {{2}, {3}};
      auto ret = cuda::std::ranges::search(a, a + 4, p, p + 2, &S::compare, &S::identity, &S::identity);
      assert(ret.begin() == a + 1);
      assert(ret.end() == a + 3);
    }
    {
      S a[]    = {{1}, {2}, {3}, {4}};
      S p[]    = {{2}, {3}};
      auto ret = cuda::std::ranges::search(a, p, &S::compare, &S::identity, &S::identity);
      assert(ret.begin() == a + 1);
      assert(ret.end() == a + 3);
    }
  }

  { // check that cuda::std::ranges::dangling is returned
    decltype(auto) ret =
      cuda::std::ranges::search(cuda::std::array<int, 4>{1, 2, 3, 4}, cuda::std::array<int, 2>{2, 3});
    static_assert(cuda::std::same_as<decltype(ret), cuda::std::ranges::dangling>);
    unused(ret);
  }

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
