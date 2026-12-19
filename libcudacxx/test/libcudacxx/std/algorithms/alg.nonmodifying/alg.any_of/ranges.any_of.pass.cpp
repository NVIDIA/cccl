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

// template<input_iterator I, sentinel_for<I> S, class Proj = identity,
//          indirect_unary_predicate<projected<I, Proj>> Pred>
//   constexpr bool ranges::any_of(I first, S last, Pred pred, Proj proj = {});
// template<input_range R, class Proj = identity,
//          indirect_unary_predicate<projected<iterator_t<R>, Proj>> Pred>
//   constexpr bool ranges::any_of(R&& r, Pred pred, Proj proj = {});

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/ranges>

#include "almost_satisfies_types.h"
#include "boolean_testable.h"
#include "host_device_types.h"
#include "test_iterators.h"

struct Predicate
{
  TEST_HOST_DEVICE_FUNC bool operator()(int);
};

#if TEST_STD_VER >= 2020
template <class It, class Sent = It>
concept HasAnyOfIt = requires(It it, Sent sent) { cuda::std::ranges::any_of(it, sent, Predicate{}); };
#else
template <class It, class Sent = It, class = void>
inline constexpr bool HasAnyOfIt = false;

template <class It, class Sent>
inline constexpr bool
  HasAnyOfIt<It,
             Sent,
             cuda::std::void_t<decltype(cuda::std::ranges::any_of(
               cuda::std::declval<It>(), cuda::std::declval<Sent>(), cuda::std::declval<Predicate>()))>> = true;
#endif

static_assert(HasAnyOfIt<int*>);
static_assert(!HasAnyOfIt<InputIteratorNotDerivedFrom>);
static_assert(!HasAnyOfIt<InputIteratorNotIndirectlyReadable>);
static_assert(!HasAnyOfIt<InputIteratorNotInputOrOutputIterator>);
static_assert(!HasAnyOfIt<cpp20_input_iterator<int*>, SentinelForNotSemiregular>);
static_assert(!HasAnyOfIt<cpp20_input_iterator<int*>, InputRangeNotSentinelEqualityComparableWith>);
static_assert(!HasAnyOfIt<int*, int>);
static_assert(!HasAnyOfIt<int, int*>);

#if TEST_STD_VER >= 2020
template <class Pred>
concept HasAnyOfPred = requires(int* it, Pred pred) { cuda::std::ranges::any_of(it, it, pred); };
#else
template <class Pred, class = void>
inline constexpr bool HasAnyOfPred = false;

template <class Pred>
inline constexpr bool
  HasAnyOfPred<Pred,
               cuda::std::void_t<decltype(cuda::std::ranges::any_of(
                 static_cast<int*>(nullptr), static_cast<int*>(nullptr), cuda::std::declval<Pred>()))>> = true;
#endif

static_assert(HasAnyOfPred<Predicate>);
static_assert(!HasAnyOfPred<IndirectUnaryPredicateNotCopyConstructible>);
static_assert(!HasAnyOfPred<IndirectUnaryPredicateNotPredicate>);

#if TEST_STD_VER >= 2020
template <class R>
concept HasAnyOfR = requires(R r) { cuda::std::ranges::any_of(r, Predicate{}); };
#else
template <class R, class = void>
inline constexpr bool HasAnyOfR = false;

template <class R>
inline constexpr bool HasAnyOfR<
  R,
  cuda::std::void_t<decltype(cuda::std::ranges::any_of(cuda::std::declval<R>(), cuda::std::declval<Predicate>()))>> =
  true;
#endif

static_assert(HasAnyOfR<cuda::std::array<int, 0>>);
static_assert(!HasAnyOfR<int>);
static_assert(!HasAnyOfR<InputRangeNotDerivedFrom>);
static_assert(!HasAnyOfR<InputRangeNotIndirectlyReadable>);
static_assert(!HasAnyOfR<InputRangeNotInputOrOutputIterator>);
static_assert(!HasAnyOfR<InputRangeNotSentinelSemiregular>);
static_assert(!HasAnyOfR<InputRangeNotSentinelEqualityComparableWith>);

struct IsEven
{
  TEST_HOST_DEVICE_FUNC constexpr bool operator()(int i) const
  {
    return i % 2 == 0;
  }
};

template <class It, class Sent, cuda::std::size_t N>
TEST_HOST_DEVICE_FUNC constexpr void test_one(cuda::std::array<int, N> a, bool expected)
{
  {
    decltype(auto) ret = cuda::std::ranges::any_of(It(a.data()), Sent(It(a.data() + N)), IsEven{});
    static_assert(cuda::std::same_as<decltype(ret), bool>);
    assert(ret == expected);
  }
  {
    auto range         = cuda::std::ranges::subrange<It, Sent>(It(a.data()), Sent(It(a.data() + N)));
    decltype(auto) ret = cuda::std::ranges::any_of(range, IsEven{});
    static_assert(cuda::std::same_as<decltype(ret), bool>);
    assert(ret == expected);
  }
}

template <class It, class Sent = It>
TEST_HOST_DEVICE_FUNC constexpr void test_iterators()
{
  test_one<It, Sent>(cuda::std::array<int, 0>{}, false); // empty
  test_one<It, Sent>(cuda::std::array{2, 4, 6}, true); // every element matches
  test_one<It, Sent>(cuda::std::array{2, 3, 4}, true); // some elements match
  test_one<It, Sent>(cuda::std::array{1, 3, 5}, false); // no element matches
}

// GCC 7 to 9 reject reading an element through a pointer-to-member projection in a constant expression, so these
// cases stay out of test() to keep the rest evaluated at compile time on every compiler.
TEST_HOST_DEVICE_FUNC constexpr bool test_projection()
{
  // check that the predicate is applied to the projection, through cuda::std::invoke
  struct S
  {
    int comp;
    int other;
  };
  S a[] = {{2, 1}, {4, 3}};
  assert(cuda::std::ranges::any_of(a, a + 2, IsEven{}, &S::comp) == true);
  assert(cuda::std::ranges::any_of(a, IsEven{}, &S::comp) == true);
  assert(cuda::std::ranges::any_of(a, a + 2, IsEven{}, &S::other) == false);
  assert(cuda::std::ranges::any_of(a, IsEven{}, &S::other) == false);

  return true;
}

TEST_HOST_DEVICE_FUNC constexpr bool test()
{
  test_iterators<int*>();
  test_iterators<const int*>();
  test_iterators<cpp20_input_iterator<int*>, sentinel_wrapper<cpp20_input_iterator<int*>>>();
  test_iterators<forward_iterator<int*>>();
  test_iterators<bidirectional_iterator<int*>>();
  test_iterators<random_access_iterator<int*>>();
  test_iterators<contiguous_iterator<int*>>();

  { // check that a non-borrowed rvalue range returns bool rather than ranges::dangling
    decltype(auto) ret = cuda::std::ranges::any_of(cuda::std::array{2, 4, 6}, IsEven{});
    static_assert(cuda::std::same_as<decltype(ret), bool>);
    assert(ret == true);
  }

  { // check that it stops at the first element that decides the result
    struct CountPredicate
    {
      int& predicate_count;
      TEST_HOST_DEVICE_FUNC constexpr bool operator()(int i) const
      {
        ++predicate_count;
        return i % 2 == 0;
      }
    };
    struct CountProjection
    {
      int& projection_count;
      TEST_HOST_DEVICE_FUNC constexpr int operator()(int i) const
      {
        ++projection_count;
        return i;
      }
    };
    {
      int a[]              = {1, 2, 3, 4};
      int predicate_count  = 0;
      int projection_count = 0;
      assert(cuda::std::ranges::any_of(a, a + 4, CountPredicate{predicate_count}, CountProjection{projection_count})
             == true);
      assert(predicate_count == 2);
      assert(projection_count == 2);
    }
    {
      int a[]              = {1, 2, 3, 4};
      int predicate_count  = 0;
      int projection_count = 0;
      assert(cuda::std::ranges::any_of(a, CountPredicate{predicate_count}, CountProjection{projection_count}) == true);
      assert(predicate_count == 2);
      assert(projection_count == 2);
    }
  }

  { // check that a predicate returning a boolean-testable type works
    struct ReturnBooleanTestable
    {
      TEST_HOST_DEVICE_FUNC constexpr BooleanTestable operator()(const int& i) const
      {
        return BooleanTestable{i % 2 == 0};
      }
    };
    int a[] = {2, 3, 4};
    assert(cuda::std::ranges::any_of(a, a + 3, ReturnBooleanTestable{}) == true);
    assert(cuda::std::ranges::any_of(a, ReturnBooleanTestable{}) == true);
  }

  return true;
}

#if !TEST_CUDA_COMPILER(NVRTC)
// The projection returns a type with a host-only destructor, so a call from host code must not need the
// callables to be usable on the device.
void test_host_only_callables()
{
  int a[]         = {1, 2, 3};
  const auto proj = [](int x) {
    return host_only_type{x};
  };
  const auto is_two = [](const host_only_type& x) {
    return x == host_only_type{2};
  };
  assert(cuda::std::ranges::any_of(a, a + 3, is_two, proj));
  assert(cuda::std::ranges::any_of(a, is_two, proj));
}
#endif // !TEST_CUDA_COMPILER(NVRTC)

int main(int, char**)
{
  test();
  static_assert(test());
  test_projection();
#if !TEST_COMPILER(GCC, <, 10)
  static_assert(test_projection());
#endif // !TEST_COMPILER(GCC, <, 10)

#if !TEST_CUDA_COMPILER(NVRTC)
  NV_IF_TARGET(NV_IS_HOST, (test_host_only_callables();))
#endif // !TEST_CUDA_COMPILER(NVRTC)

  return 0;
}
