//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// cuda::std::ranges::cache_latest_view::iterator and sentinel

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "boolean_testable.h"
#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

template <class View>
_CCCL_CONCEPT HasSize = _CCCL_REQUIRES_EXPR((View), View& view)((view.size()));

struct proxy_sentinel
{
  int* end;

  // The comparison cannot throw, but converting its result to bool can.
  TEST_FUNC friend constexpr BooleanTestable operator==(int* it, proxy_sentinel sent) noexcept
  {
    return it == sent.end;
  }

  TEST_FUNC friend constexpr bool operator==(proxy_sentinel sent, int* it) noexcept
  {
    return sent.end == it;
  }

  TEST_FUNC friend constexpr bool operator!=(int* it, proxy_sentinel sent) noexcept
  {
    return it != sent.end;
  }

  TEST_FUNC friend constexpr bool operator!=(proxy_sentinel sent, int* it) noexcept
  {
    return sent.end != it;
  }
};

template <class Iter, class Sent>
TEST_FUNC constexpr void test_iterator()
{
  int values[] = {1, 2, 3};
  ranges::subrange<Iter, Sent> input{Iter(values), Sent(Iter(values + 3))};
  auto view = cuda::std::move(input) | views::cache_latest;

  using View     = decltype(view);
  using Iterator = ranges::iterator_t<View>;
  using Sentinel = ranges::sentinel_t<View>;
  static_assert(ranges::view<View>);
  static_assert(ranges::input_range<View>);
  static_assert(!ranges::forward_range<View>);
  static_assert(!ranges::common_range<View>);
  static_assert(!ranges::borrowed_range<View>);
  static_assert(!ranges::range<const View>);
  static_assert(!cuda::std::default_initializable<Iterator>);
  static_assert(!cuda::std::copy_constructible<Iterator>);
  static_assert(cuda::std::movable<Iterator>);
  static_assert(cuda::std::semiregular<Sentinel>);
  static_assert(cuda::std::same_as<typename Iterator::iterator_concept, cuda::std::input_iterator_tag>);
  static_assert(cuda::std::same_as<typename Iterator::value_type, int>);
  static_assert(cuda::std::same_as<typename Iterator::difference_type, cuda::std::iter_difference_t<Iter>>);
  static_assert(cuda::std::same_as<ranges::range_reference_t<View>, int&>);
  static_assert(cuda::std::sized_sentinel_for<Sentinel, Iterator> == cuda::std::sized_sentinel_for<Sent, Iter>);
  static_assert(ranges::sized_range<View> == ranges::sized_range<decltype(input)>);
  static_assert(HasSize<const View> == ranges::sized_range<const decltype(input)>);

  auto it  = view.begin();
  auto end = view.end();
  static_assert(cuda::std::same_as<decltype(it.base()), const Iter&>);
  static_assert(cuda::std::same_as<decltype(end.base()), Sent>);
  static_assert(noexcept(it.base()));
  static_assert(cuda::std::same_as<decltype(it++), void>);
  static_assert(cuda::std::same_as<decltype(++it), Iterator&>);
  assert(it != end);
  assert(end != it);
  assert(base(it.base()) == values);
  assert(end.base() == Iter(values + 3));
  assert(&*it == values);
  *it = 42;
  assert(values[0] == 42);
  it++;
  assert(*it == 2);
  if constexpr (cuda::std::sized_sentinel_for<Sent, Iter>)
  {
    assert(end - it == 2);
    assert(it - end == -2);
  }
  auto moved = cuda::std::move(it);
  assert(*moved == 2);
  ++moved;
  assert(*moved == 3);
  ++moved;
  assert(moved == end);
  assert(end == moved);
  auto underlying = cuda::std::move(moved).base();
  static_assert(cuda::std::same_as<decltype(underlying), Iter>);
  assert(base(underlying) == values + 3);
}

TEST_FUNC constexpr bool test()
{
  using Input = cpp20_input_iterator<int*>;
  test_iterator<Input, sentinel_wrapper<Input>>();
  test_iterator<Input, sized_sentinel<Input>>();
  test_iterator<int*, int*>();

  int values[] = {1, 2};
  auto proxy   = ranges::subrange(values, proxy_sentinel{values + 2}) | views::cache_latest;
  auto it      = proxy.begin();
  auto end     = proxy.end();
  static_assert(!noexcept(it == end));
  static_assert(!noexcept(end == it));
  static_assert(!noexcept(it != end));
  static_assert(!noexcept(end != it));
  assert(it != end);
  assert(end != it);

  auto first  = values | views::cache_latest;
  auto second = values | views::cache_latest;
  auto a      = first.begin();
  auto b      = second.begin();
  auto last   = first.end();
  static_assert(noexcept(a == last));
  static_assert(noexcept(last == a));
  static_assert(noexcept(a != last));
  static_assert(noexcept(last != a));
  ++b;
  static_assert(noexcept(ranges::iter_move(a)));
  static_assert(noexcept(ranges::iter_swap(a, b)));
  ranges::iter_swap(a, b);
  assert(*a == 2);
  assert(*b == 1);
  const int read_only[] = {3};
  auto immutable        = read_only | views::cache_latest;
  static_assert(!cuda::std::indirectly_swappable<decltype(immutable.begin())>);
  static_assert(cuda::std::same_as<decltype(*immutable.begin()), const int&>);
  assert(&*immutable.begin() == read_only);

  // Verify that customized operations reach the underlying iterators.
  int moves = 0;
  int swaps = 0;
  auto from = ranges::subrange(adl::Iterator::TrackMoves(values, moves), adl::Iterator::TrackMoves(values + 2, moves))
            | views::cache_latest;
  auto to = ranges::subrange(adl::Iterator::TrackSwaps(values + 1, swaps), adl::Iterator::TrackSwaps(values + 2, swaps))
          | views::cache_latest;
  auto x  = from.begin();
  auto y  = to.begin();
  static_assert(!noexcept(ranges::iter_move(x)));
  static_assert(!noexcept(ranges::iter_swap(y, x)));
  int&& ref = ranges::iter_move(x);
  assert(&ref == values);
  assert(moves == 1);
  ranges::iter_swap(y, x);
  assert(swaps == 1);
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
