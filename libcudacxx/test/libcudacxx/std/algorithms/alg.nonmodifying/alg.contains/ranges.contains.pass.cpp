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
//     requires indirect_binary_predicate<ranges::equal_to, projected<I, Proj>, const T*>
//     constexpr bool ranges::contains(I first, S last, const T& value, Proj proj = {});       // since C++23

// template<input_range R, class T, class Proj = identity>
//     requires indirect_binary_predicate<ranges::equal_to, projected<iterator_t<R>, Proj>, const T*>
//     constexpr bool ranges::contains(R&& r, const T& value, Proj proj = {});                 // since C++23

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/iterator>
#include <cuda/std/ranges>

#include "almost_satisfies_types.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "type_algorithms.h"

// types::cpp20_input_iterator_list is C++20-only; cpp20_input_iterator itself is available in C++17.
template <class Ptr>
using cpp20_input_iterator_list =
  types::concatenate_t<types::forward_iterator_list<Ptr>,
                       types::type_list<cpp20_input_iterator<Ptr>, cpp17_input_iterator<Ptr>>>;

struct NotEqualityComparable
{};

#if TEST_STD_VER > 2017
template <class Iter, class Sent = Iter>
concept HasContainsIt = requires(Iter iter, Sent sent) { cuda::std::ranges::contains(iter, sent, *iter); };
#else
template <class Iter, class Sent = Iter, class = void>
inline constexpr bool HasContainsIt = false;

template <class Iter, class Sent>
inline constexpr bool
  HasContainsIt<Iter,
                Sent,
                cuda::std::void_t<decltype(cuda::std::ranges::contains(
                  cuda::std::declval<Iter&>(), cuda::std::declval<Sent&>(), *cuda::std::declval<Iter&>()))>> = true;
#endif

static_assert(HasContainsIt<int*>);
static_assert(HasContainsIt<int*, int*>);
static_assert(!HasContainsIt<NotEqualityComparable*>);
static_assert(!HasContainsIt<InputIteratorNotDerivedFrom>);
static_assert(!HasContainsIt<InputIteratorNotIndirectlyReadable>);
static_assert(!HasContainsIt<InputIteratorNotInputOrOutputIterator>);
static_assert(!HasContainsIt<cpp20_input_iterator<int*>, SentinelForNotSemiregular>);
static_assert(!HasContainsIt<cpp20_input_iterator<int*>, InputRangeNotSentinelEqualityComparableWith>);
static_assert(!HasContainsIt<cpp20_input_iterator<int*>, sentinel_wrapper<cpp20_input_iterator<int*>>>);

static_assert(!HasContainsIt<int*, int>);
static_assert(!HasContainsIt<int, int*>);

#if TEST_STD_VER > 2017
template <class Range, class ValT>
concept HasContainsR =
  requires(Range&& range) { cuda::std::ranges::contains(cuda::std::forward<Range>(range), ValT{}); };
#else
template <class Range, class ValT, class = void>
inline constexpr bool HasContainsR = false;

template <class Range, class ValT>
inline constexpr bool HasContainsR<
  Range,
  ValT,
  cuda::std::void_t<decltype(cuda::std::ranges::contains(cuda::std::declval<Range>(), cuda::std::declval<ValT>()))>> =
  true;
#endif

static_assert(!HasContainsR<int, int>);
static_assert(HasContainsR<int[1], int>);
static_assert(!HasContainsR<NotEqualityComparable[1], NotEqualityComparable>);
static_assert(!HasContainsR<InputRangeNotDerivedFrom, int>);
static_assert(!HasContainsR<InputRangeNotIndirectlyReadable, int>);
static_assert(!HasContainsR<InputRangeNotInputOrOutputIterator, int>);
static_assert(!HasContainsR<InputRangeNotSentinelSemiregular, int>);
static_assert(!HasContainsR<InputRangeNotSentinelEqualityComparableWith, int>);

// `operator==` alone is not enough: the element and value types must model equality_comparable_with.
template <class Iter, class T>
_CCCL_CONCEPT HasContainsValueIt =
  _CCCL_REQUIRES_EXPR((Iter, T), Iter it, const T& value)((cuda::std::ranges::contains(it, it, value)));

template <class Iter, class T>
_CCCL_CONCEPT HasContainsValueR = _CCCL_REQUIRES_EXPR((Iter, T), Iter it, const T& value)(
  (cuda::std::ranges::contains(cuda::std::ranges::subrange<Iter>(it, it), value)));

static_assert(HasContainsValueIt<EqualityOnlyA*, EqualityOnlyA>);
static_assert(HasContainsValueR<EqualityOnlyA*, EqualityOnlyA>);
static_assert(!HasContainsValueIt<EqualityOnlyA*, EqualityOnlyB>);
static_assert(!HasContainsValueR<EqualityOnlyA*, EqualityOnlyB>);

struct Negate
{
  TEST_FUNC constexpr int operator()(int i) const
  {
    return i * -1;
  }
};

template <class Iter, class Sent = Iter>
TEST_FUNC constexpr void test_iterators()
{
  using ValueT = cuda::std::iter_value_t<Iter>;
  { // simple tests
    ValueT a[] = {1, 2, 3, 4, 5, 6};
    {
      decltype(auto) ret = cuda::std::ranges::contains(Iter(a), Sent(Iter(a + 6)), 3);
      static_assert(cuda::std::same_as<decltype(ret), bool>);
      assert(ret);
    }
    {
      auto whole         = cuda::std::ranges::subrange<Iter, Sent>(Iter(a), Sent(Iter(a + 6)));
      decltype(auto) ret = cuda::std::ranges::contains(whole, 3);
      static_assert(cuda::std::same_as<decltype(ret), bool>);
      assert(ret);
    }
  }

  { // check that a range with a single element works
    ValueT a[] = {32};
    {
      bool ret = cuda::std::ranges::contains(Iter(a), Sent(Iter(a + 1)), 32);
      assert(ret);
    }
    {
      auto whole = cuda::std::ranges::subrange<Iter, Sent>(Iter(a), Sent(Iter(a + 1)));
      bool ret   = cuda::std::ranges::contains(whole, 32);
      assert(ret);
    }
  }

  { // check that an empty range works
    cuda::std::array<ValueT, 0> a = {};
    {
      bool ret = cuda::std::ranges::contains(Iter(a.data()), Sent(Iter(a.data())), 1);
      assert(!ret);
    }
    {
      auto whole = cuda::std::ranges::subrange<Iter, Sent>(Iter(a.data()), Sent(Iter(a.data())));
      bool ret   = cuda::std::ranges::contains(whole, 1);
      assert(!ret);
    }
  }

  { // check that the first element matches
    ValueT a[] = {32, 3, 2, 1, 0, 23, 21, 9, 40, 100};
    {
      bool ret = cuda::std::ranges::contains(Iter(a), Sent(Iter(a + 10)), 32);
      assert(ret);
    }
    {
      auto whole = cuda::std::ranges::subrange<Iter, Sent>(Iter(a), Sent(Iter(a + 10)));
      bool ret   = cuda::std::ranges::contains(whole, 32);
      assert(ret);
    }
  }

  { // check that the last element matches
    ValueT a[] = {3, 22, 1, 43, 99, 0, 56, 100, 32};
    {
      bool ret = cuda::std::ranges::contains(Iter(a), Sent(Iter(a + 9)), 32);
      assert(ret);
    }
    {
      auto whole = cuda::std::ranges::subrange<Iter, Sent>(Iter(a), Sent(Iter(a + 9)));
      bool ret   = cuda::std::ranges::contains(whole, 32);
      assert(ret);
    }
  }

  { // no match
    ValueT a[] = {13, 1, 21, 4, 5};
    {
      bool ret = cuda::std::ranges::contains(Iter(a), Sent(Iter(a + 5)), 10);
      assert(!ret);
    }
    {
      auto whole = cuda::std::ranges::subrange<Iter, Sent>(Iter(a), Sent(Iter(a + 5)));
      bool ret   = cuda::std::ranges::contains(whole, 10);
      assert(!ret);
    }
  }

  { // check that the projections are used
    int a[] = {1, 9, 0, 13, 25};
    {
      bool ret = cuda::std::ranges::contains(a, a + 5, -13, Negate{});
      assert(ret);
    }
    {
      auto range = cuda::std::ranges::subrange<int*>(a, a + 5);
      bool ret   = cuda::std::ranges::contains(range, -13, Negate{});
      assert(ret);
    }
  }
}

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

template <class T>
struct CountProjection
{
  int& projection_count;
  TEST_FUNC constexpr T operator()(T i) const
  {
    ++projection_count;
    return i;
  }
};

// Stands in for std::string: a move leaves the source with a different value, so a projection applied
// through a move_iterator sees the original value only the first time it reads an element.
struct MoveClears
{
  int value;

  TEST_FUNC constexpr MoveClears(int v)
      : value(v)
  {}
  MoveClears(const MoveClears&) = default;
  TEST_FUNC constexpr MoveClears(MoveClears&& other)
      : value(other.value)
  {
    other.value = 0;
  }
  MoveClears& operator=(const MoveClears&) = default;
  TEST_FUNC constexpr MoveClears& operator=(MoveClears&& other)
  {
    value       = other.value;
    other.value = 0;
    return *this;
  }
};

struct CountMoveClearsProjection
{
  int& projection_count;
  TEST_FUNC constexpr int operator()(const MoveClears i) const
  {
    ++projection_count;
    return i.value;
  }
};

struct Square
{
  TEST_FUNC constexpr int operator()(int x) const
  {
    return x * x;
  }
};

TEST_FUNC constexpr bool test()
{
  types::for_each(types::type_list<char, long long>{}, TestElementType{});

  { // count invocations of the projection for contiguous iterators
    int a[]              = {1, 9, 0, 13, 25};
    int projection_count = 0;
    {
      bool ret = cuda::std::ranges::contains(a, a + 5, 0, CountProjection<int>{projection_count});
      assert(ret);
      assert(projection_count == 3);
      projection_count = 0;
    }
    {
      bool ret = cuda::std::ranges::contains(a, 0, CountProjection<int>{projection_count});
      assert(ret);
      assert(projection_count == 3);
    }
  }

  { // check invocations of the projection for an element type that is modified by moving from it
    using Iter           = forward_iterator<cuda::std::move_iterator<MoveClears*>>;
    int projection_count = 0;
    {
      MoveClears a[] = {1, 1, 42, 1, 1};
      auto whole     = cuda::std::ranges::subrange<Iter>(
        Iter(cuda::std::move_iterator<MoveClears*>(a)), Iter(cuda::std::move_iterator<MoveClears*>(a + 5)));
      bool ret =
        cuda::std::ranges::contains(whole.begin(), whole.end(), 42, CountMoveClearsProjection{projection_count});
      assert(ret);
      assert(projection_count == 3);
      projection_count = 0;
    }
    {
      MoveClears a[] = {1, 1, 42, 1, 1};
      auto whole     = cuda::std::ranges::subrange<Iter>(
        Iter(cuda::std::move_iterator<MoveClears*>(a)), Iter(cuda::std::move_iterator<MoveClears*>(a + 5)));
      bool ret = cuda::std::ranges::contains(whole, 42, CountMoveClearsProjection{projection_count});
      assert(ret);
      assert(projection_count == 3);
    }
  }

  { // check invocations of the projection for non-contiguous iterators
    using Iter           = forward_iterator<bool*>;
    bool a[]             = {false, false, true, false};
    auto whole           = cuda::std::ranges::subrange<Iter>(Iter(a), Iter(a + 4));
    int projection_count = 0;
    {
      bool ret = cuda::std::ranges::contains(whole.begin(), whole.end(), true, CountProjection<bool>{projection_count});
      assert(ret);
      assert(projection_count == 3);
      projection_count = 0;
    }
    {
      bool ret = cuda::std::ranges::contains(whole, true, CountProjection<bool>{projection_count});
      assert(ret);
      assert(projection_count == 3);
    }
  }

  { // check invocations of the projection for views::transform
    int a[]              = {1, 2, 3, 4, 5};
    int projection_count = 0;
    auto square_number   = a | cuda::std::views::transform(Square{});
    {
      bool ret = cuda::std::ranges::contains(
        square_number.begin(), square_number.end(), 16, CountProjection<int>{projection_count});
      assert(ret);
      assert(projection_count == 4);
      projection_count = 0;
    }
    {
      bool ret = cuda::std::ranges::contains(square_number, 16, CountProjection<int>{projection_count});
      assert(ret);
      assert(projection_count == 4);
    }
  }

  return true;
}

// test for non-contiguous bidirectional iterators
TEST_FUNC constexpr bool test_bidirectional()
{
  using Iter           = bidirectional_iterator<int*>;
  int a[]              = {7, 5, 0, 16, 8};
  auto whole           = cuda::std::ranges::subrange<Iter>(Iter(a), Iter(a + 5));
  int projection_count = 0;
  {
    bool ret = cuda::std::ranges::contains(whole.begin(), whole.end(), 0, CountProjection<int>{projection_count});
    assert(ret);
    assert(projection_count == 3);
    projection_count = 0;
  }
  {
    bool ret = cuda::std::ranges::contains(whole, 0, CountProjection<int>{projection_count});
    assert(ret);
    assert(projection_count == 3);
  }

  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)

  assert(test_bidirectional());
#if TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test_bidirectional());
#endif // TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)

  return 0;
}
