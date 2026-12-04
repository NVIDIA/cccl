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

// constexpr difference_type index() const noexcept;

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstdint>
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
  using View          = MinimalView<Iterator, Sentinel>;
  using EnumerateView = cuda::std::ranges::enumerate_view<View>;

  cuda::std::array array{94, 82, 47};

  View mv{Iterator(cuda::std::to_address(base(array.begin()))),
          Sentinel(Iterator(cuda::std::to_address(base(array.end()))))};
  EnumerateView ev(cuda::std::move(mv));

  using DifferenceT = cuda::std::ranges::range_difference_t<decltype(ev)>;

  {
    auto it = ev.begin();

    decltype(auto) index = it.index();
    static_assert(cuda::std::same_as<decltype(index), DifferenceT>);

    assert(cuda::std::cmp_equal(0, index));
    ++it;
    assert(cuda::std::cmp_equal(1, it.index()));
    ++it;
    assert(cuda::std::cmp_equal(2, it.index()));
    ++it;

    assert(it == ev.end());

    static_assert(noexcept(it.index()));
  }

  // const
  {
    auto it = cuda::std::as_const(ev).begin();

    decltype(auto) index = it.index();
    static_assert(cuda::std::same_as<decltype(index), DifferenceT>);

    assert(cuda::std::cmp_equal(0, index));
    ++it;
    assert(cuda::std::cmp_equal(1, it.index()));
    ++it;
    assert(cuda::std::cmp_equal(2, it.index()));
    ++it;

    assert(it == ev.end());

    static_assert(noexcept(it.index()));
  }
}

TEST_FUNC constexpr bool tests()
{
  test<cpp17_input_iterator<int*>>();
  test<cpp20_input_iterator<int*>>();
  test<forward_iterator<int*>>();
  test<bidirectional_iterator<int*>>();
  test<random_access_iterator<int*>>();
  test<contiguous_iterator<int*>>();
  test<int*>();

  test<cpp17_input_iterator<const int*>, const int>();
  test<cpp20_input_iterator<const int*>, const int>();
  test<forward_iterator<const int*>, const int>();
  test<bidirectional_iterator<const int*>, const int>();
  test<random_access_iterator<const int*>, const int>();
  test<contiguous_iterator<const int*>, const int>();
  test<const int*, const int>();

  return true;
}

int main(int, char**)
{
  tests();
  static_assert(tests());

  return 0;
}
