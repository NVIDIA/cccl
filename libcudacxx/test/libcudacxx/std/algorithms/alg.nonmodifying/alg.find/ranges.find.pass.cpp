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

// template<input_iterator I, sentinel_for<I> S, class T, class Proj = identity>
//   requires indirect_binary_predicate<ranges::equal_to, projected<I, Proj>, const T*>
//   constexpr I ranges::find(I first, S last, const T& value, Proj proj = {});
// template<input_range R, class T, class Proj = identity>
//   requires indirect_binary_predicate<ranges::equal_to, projected<iterator_t<R>, Proj>, const T*>
//   constexpr borrowed_iterator_t<R>
//     ranges::find(R&& r, const T& value, Proj proj = {});

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/ranges>

#include "almost_satisfies_types.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "type_algorithms.h"

TEST_DIAG_SUPPRESS_MSVC(4242) // conversion from 'const _Ty' to 'ElementT', possible loss of data
TEST_DIAG_SUPPRESS_MSVC(4244) // conversion from 'const _Ty' to 'ElementT', possible loss of data

// types::cpp20_input_iterator_list is C++20-only; cpp20_input_iterator itself is available in C++17.
template <class Ptr>
using cpp20_input_iterator_list =
  types::concatenate_t<types::forward_iterator_list<Ptr>,
                       types::type_list<cpp20_input_iterator<Ptr>, cpp17_input_iterator<Ptr>>>;

struct NotEqualityComparable
{};

#if TEST_STD_VER > 2017
template <class It, class Sent = It>
concept HasFindIt = requires(It it, Sent sent) { cuda::std::ranges::find(it, sent, *it); };
#else
template <class It, class Sent = It, class = void>
inline constexpr bool HasFindIt = false;

template <class It, class Sent>
inline constexpr bool
  HasFindIt<It,
            Sent,
            cuda::std::void_t<decltype(cuda::std::ranges::find(
              cuda::std::declval<It&>(), cuda::std::declval<Sent&>(), *cuda::std::declval<It&>()))>> = true;
#endif

static_assert(HasFindIt<int*>);
static_assert(!HasFindIt<NotEqualityComparable*>);
static_assert(!HasFindIt<InputIteratorNotDerivedFrom>);
static_assert(!HasFindIt<InputIteratorNotIndirectlyReadable>);
static_assert(!HasFindIt<InputIteratorNotInputOrOutputIterator>);
static_assert(!HasFindIt<cpp20_input_iterator<int*>, SentinelForNotSemiregular>);
static_assert(!HasFindIt<cpp20_input_iterator<int*>, InputRangeNotSentinelEqualityComparableWith>);

static_assert(!HasFindIt<int*, int>);
static_assert(!HasFindIt<int, int*>);

#if TEST_STD_VER > 2017
template <class Range, class ValT>
concept HasFindR = requires(Range r) { cuda::std::ranges::find(r, ValT{}); };
#else
template <class Range, class ValT, class = void>
inline constexpr bool HasFindR = false;

template <class Range, class ValT>
inline constexpr bool HasFindR<
  Range,
  ValT,
  cuda::std::void_t<decltype(cuda::std::ranges::find(cuda::std::declval<Range&>(), cuda::std::declval<ValT>()))>> =
  true;
#endif

static_assert(HasFindR<cuda::std::array<int, 1>, int>);
static_assert(!HasFindR<int, int>);
static_assert(!HasFindR<cuda::std::array<NotEqualityComparable, 1>, NotEqualityComparable>);
static_assert(!HasFindR<InputRangeNotDerivedFrom, int>);
static_assert(!HasFindR<InputRangeNotIndirectlyReadable, int>);
static_assert(!HasFindR<InputRangeNotInputOrOutputIterator, int>);
static_assert(!HasFindR<InputRangeNotSentinelSemiregular, int>);
static_assert(!HasFindR<InputRangeNotSentinelEqualityComparableWith, int>);

// `operator==` alone is not enough: the element and value types must model equality_comparable_with.
template <class Iter, class T>
_CCCL_CONCEPT HasFindValue = _CCCL_REQUIRES_EXPR((Iter, T), Iter it, const T& value)(
  (cuda::std::ranges::find(it, it, value)),
  (cuda::std::ranges::find(cuda::std::ranges::subrange<Iter>(it, it), value)));

static_assert(HasFindValue<EqualityOnlyA*, EqualityOnlyA>);
static_assert(!HasFindValue<EqualityOnlyA*, EqualityOnlyB>);
static_assert(!HasFindValue<EqualityOnlyB*, EqualityOnlyA>);

template <class It, class Sent = It>
TEST_FUNC constexpr void test_iterators()
{
  using ValueT = cuda::std::iter_value_t<It>;
  { // simple test
    {
      ValueT a[]         = {1, 2, 3, 4};
      decltype(auto) ret = cuda::std::ranges::find(It(a), Sent(It(a + 4)), 4);
      static_assert(cuda::std::same_as<decltype(ret), It>);
      assert(base(ret) == a + 3);
      assert(*ret == 4);
    }
    {
      ValueT a[]         = {1, 2, 3, 4};
      auto range         = cuda::std::ranges::subrange<It, Sent>(It(a), Sent(It(a + 4)));
      decltype(auto) ret = cuda::std::ranges::find(range, 4);
      static_assert(cuda::std::same_as<decltype(ret), It>);
      assert(base(ret) == a + 3);
      assert(*ret == 4);
    }
  }

  { // check that an empty range works
    {
      cuda::std::array<ValueT, 0> a = {};
      auto ret                      = cuda::std::ranges::find(It(a.data()), Sent(It(a.data())), 1);
      assert(base(ret) == a.data());
    }
    {
      cuda::std::array<ValueT, 0> a = {};
      auto range                    = cuda::std::ranges::subrange<It, Sent>(It(a.data()), Sent(It(a.data())));
      auto ret                      = cuda::std::ranges::find(range, 1);
      assert(base(ret) == a.data());
    }
  }

  { // check that last is returned with no match
    {
      ValueT a[] = {1, 1, 1};
      auto ret   = cuda::std::ranges::find(a, a + 3, 0);
      assert(ret == a + 3);
    }
    {
      ValueT a[] = {1, 1, 1};
      auto ret   = cuda::std::ranges::find(a, 0);
      assert(ret == a + 3);
    }
  }
}

template <class ElementT>
class TriviallyComparable
{
  ElementT el_;

public:
  TEST_FUNC constexpr TriviallyComparable(ElementT el)
      : el_(el)
  {}
  TEST_FUNC friend constexpr bool operator==(const TriviallyComparable& lhs, const TriviallyComparable& rhs)
  {
    return lhs.el_ == rhs.el_;
  }
#if TEST_STD_VER < 2020
  TEST_FUNC friend constexpr bool operator!=(const TriviallyComparable& lhs, const TriviallyComparable& rhs)
  {
    return lhs.el_ != rhs.el_;
  }
#endif
};

// Equality goes through a user-provided comparison rather than the object representation.
template <class ElementT>
class Comparable
{
  ElementT value_;

public:
  TEST_FUNC constexpr Comparable(ElementT i)
      : value_(i)
  {}

  TEST_FUNC friend constexpr bool operator==(const Comparable& lhs, const Comparable& rhs)
  {
    return lhs.value_ == rhs.value_;
  }
  TEST_FUNC friend constexpr bool operator==(const Comparable& lhs, long long rhs)
  {
    return lhs.value_ == rhs;
  }
#if TEST_STD_VER < 2020
  TEST_FUNC friend constexpr bool operator==(long long lhs, const Comparable& rhs)
  {
    return rhs == lhs;
  }
  TEST_FUNC friend constexpr bool operator!=(const Comparable& lhs, const Comparable& rhs)
  {
    return !(lhs == rhs);
  }
  TEST_FUNC friend constexpr bool operator!=(const Comparable& lhs, long long rhs)
  {
    return !(lhs == rhs);
  }
  TEST_FUNC friend constexpr bool operator!=(long long lhs, const Comparable& rhs)
  {
    return !(rhs == lhs);
  }
#endif
};

struct TestIterators
{
  template <class Iter>
  TEST_FUNC constexpr void operator()() const
  {
    if constexpr (cuda::std::forward_iterator<Iter>)
    {
      test_iterators<Iter>();
    }
    test_iterators<Iter, sentinel_wrapper<Iter>>();
    test_iterators<Iter, sized_sentinel<Iter>>();
  }
};

struct TestElementType
{
  template <class T>
  TEST_FUNC constexpr void operator()() const
  {
    types::for_each(cpp20_input_iterator_list<T*>{}, TestIterators{});
  }
};

struct CountProjection
{
  int& projection_count;
  TEST_FUNC constexpr int operator()(int i) const
  {
    ++projection_count;
    return i;
  }
};

TEST_FUNC constexpr bool test()
{
  types::for_each(types::type_list<char, wchar_t, int, long, TriviallyComparable<char>, TriviallyComparable<wchar_t>>{},
                  TestElementType{});

  { // check that the first element is returned
    {
      struct S
      {
        int comp;
        int other;
      };
      S a[]    = {{0, 0}, {0, 2}, {0, 1}};
      auto ret = cuda::std::ranges::find(a, 0, &S::comp);
      assert(ret == a);
      assert(ret->comp == 0);
      assert(ret->other == 0);
    }
    {
      struct S
      {
        int comp;
        int other;
      };
      S a[]    = {{0, 0}, {0, 2}, {0, 1}};
      auto ret = cuda::std::ranges::find(a, a + 3, 0, &S::comp);
      assert(ret == a);
      assert(ret->comp == 0);
      assert(ret->other == 0);
    }
  }

  {
    // check that an iterator is returned with a borrowing range
    int a[]            = {1, 2, 3, 4};
    decltype(auto) ret = cuda::std::ranges::find(cuda::std::views::all(a), 1);
    static_assert(cuda::std::same_as<decltype(ret), int*>);
    assert(ret == a);
    assert(*ret == 1);
  }

  {
    // count invocations of the projection
    {
      int a[]              = {1, 2, 3, 4};
      int projection_count = 0;
      auto ret             = cuda::std::ranges::find(a, a + 4, 2, CountProjection{projection_count});
      assert(ret == a + 1);
      assert(*ret == 2);
      assert(projection_count == 2);
    }
    {
      int a[]              = {1, 2, 3, 4};
      int projection_count = 0;
      auto ret             = cuda::std::ranges::find(a, 2, CountProjection{projection_count});
      assert(ret == a + 1);
      assert(*ret == 2);
      assert(projection_count == 2);
    }
  }

  return true;
}

template <int Size>
TEST_FUNC void test_large_range()
{
  int data[Size] = {};
  for (auto& x : data)
  {
    x = 3;
  }

  { // last element match
    data[Size - 1] = 4;
    assert(cuda::std::ranges::find(data, 4) == data + Size - 1);
    assert(cuda::std::ranges::find(data, data + Size, 4) == data + Size - 1);
    data[Size - 1] = 3;
  }

  { // second-last element match
    data[Size - 2] = 4;
    assert(cuda::std::ranges::find(data, 4) == data + Size - 2);
    assert(cuda::std::ranges::find(data, data + Size, 4) == data + Size - 2);
    data[Size - 2] = 3;
  }

  { // no match
    assert(cuda::std::ranges::find(data, 4) == data + Size);
    assert(cuda::std::ranges::find(data, data + Size, 4) == data + Size);
  }
}

TEST_FUNC void test_large_ranges()
{
  test_large_range<2>();
  test_large_range<3>();
  test_large_range<1023>();
  test_large_range<1024>();
  test_large_range<1025>();
  test_large_range<2047>();
  test_large_range<2048>();
  test_large_range<2049>();
}

int main(int, char**)
{
  test_large_ranges();
  test();
#if TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)

  types::for_each(cpp20_input_iterator_list<Comparable<char>*>{}, TestIterators{});
  types::for_each(cpp20_input_iterator_list<Comparable<wchar_t>*>{}, TestIterators{});

  return 0;
}
