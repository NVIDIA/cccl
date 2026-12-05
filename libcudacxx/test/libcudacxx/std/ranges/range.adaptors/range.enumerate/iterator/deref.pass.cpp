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

// constexpr auto operator*() const;

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/memory>
#include <cuda/std/ranges>
#include <cuda/std/tuple>
#include <cuda/std/utility>

#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

template <class Iterator, class ValueType = int, class Sentinel = sentinel_wrapper<Iterator>>
TEST_FUNC constexpr void test()
{
  using View              = MinimalView<Iterator, Sentinel>;
  using EnumerateView     = cuda::std::ranges::enumerate_view<View>;
  using EnumerateIterator = cuda::std::ranges::iterator_t<EnumerateView>;

  using Result = cuda::std::tuple<cuda::std::iter_difference_t<EnumerateIterator>,
                                  cuda::std::ranges::range_reference_t<MinimalView<Iterator, Sentinel>>>;

  cuda::std::array array{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  View mv{Iterator(cuda::std::to_address(base(array.begin()))),
          Sentinel(Iterator(cuda::std::to_address(base(array.end()))))};
  EnumerateView ev{cuda::std::move(mv)};

  {
    auto it = ev.begin();
    for (cuda::std::size_t index = 0; index < array.size(); ++index)
    {
      decltype(auto) result = *it;
      static_assert(cuda::std::same_as<decltype(result), Result>);

      auto [resultIndex, resultValue] = result;
      assert(cuda::std::cmp_equal(index, resultIndex));
      assert(array[index] == resultValue);

      ++it;
    }

    assert(it == ev.end());
  }

  // const
  {
    auto constIt = cuda::std::as_const(ev).begin();
    for (cuda::std::size_t index = 0; index < array.size(); ++index)
    {
      decltype(auto) result = *constIt;
      static_assert(cuda::std::same_as<decltype(result), Result>);

      auto [resultIndex, resultValue] = result;
      assert(cuda::std::cmp_equal(index, resultIndex));
      assert(array[index] == resultValue);

      ++constIt;
    }

    assert(constIt == ev.end());
  }
}

// The element of the dereferenced tuple refers to the source element, so writes reach the source range.
TEST_FUNC constexpr void testWriteThrough()
{
  cuda::std::array<int, 3> array{1, 2, 3};
  for (auto [index, value] : cuda::std::views::enumerate(array))
  {
    value = static_cast<int>(index) * 10;
  }
  assert((array == cuda::std::array<int, 3>{0, 10, 20}));
}

// A const source range yields const element references.
TEST_FUNC constexpr void testConstSource()
{
  const cuda::std::array<int, 3> array{5, 6, 7};
  auto view = cuda::std::views::enumerate(array);
  static_assert(cuda::std::same_as<cuda::std::ranges::range_reference_t<decltype(view)>,
                                   cuda::std::tuple<cuda::std::ptrdiff_t, const int&>>);

  cuda::std::ptrdiff_t total = 0;
  for (auto [index, value] : view)
  {
    assert(&value == &array[static_cast<cuda::std::size_t>(index)]);
    total += index * value;
  }
  assert(total == 0 * 5 + 1 * 6 + 2 * 7);
}

TEST_FUNC constexpr bool tests()
{
  testWriteThrough();
  testConstSource();

  test<cpp17_input_iterator<int*>>();
  test<cpp20_input_iterator<int*>>();
  test<forward_iterator<int*>>();
  test<bidirectional_iterator<int*>>();
  test<random_access_iterator<int*>>();
  test<contiguous_iterator<int*>>();
  test<int*>();

  test<cpp17_input_iterator<int const*>, int const>();
  test<cpp20_input_iterator<int const*>, int const>();
  test<forward_iterator<int const*>, int const>();
  test<bidirectional_iterator<int const*>, int const>();
  test<random_access_iterator<int const*>, int const>();
  test<contiguous_iterator<int const*>, int const>();
  test<int const*, int const>();

  return true;
}

int main(int, char**)
{
  tests();
  static_assert(tests());

  return 0;
}
