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

// constexpr auto operator[](difference_type n) const
//   requires random_access_range<Base>;

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include "test_iterators.h"
#include "test_macros.h"

template <class T, class U>
_CCCL_CONCEPT HasSubscriptOperator = _CCCL_REQUIRES_EXPR((T, U), T t, U u)((t[u]));

template <class BaseRange>
using EnumerateIterator = cuda::std::ranges::iterator_t<cuda::std::ranges::enumerate_view<BaseRange>>;

using Subrange = cuda::std::ranges::subrange<int*>;
static_assert(HasSubscriptOperator<EnumerateIterator<Subrange>, int>);

using BidirectionalRange = cuda::std::ranges::subrange<bidirectional_iterator<int*>>;
static_assert(!HasSubscriptOperator<EnumerateIterator<BidirectionalRange>, int>);

TEST_FUNC constexpr bool test()
{
  // Reference
  {
    cuda::std::array ts = {90, 1, 2, 84};
    auto view           = ts | cuda::std::views::enumerate;
    auto it             = view.begin();

    using DifferenceT = cuda::std::iter_difference_t<decltype(it)>;
    static_assert(cuda::std::is_same_v<decltype(it[2]), cuda::std::tuple<DifferenceT, int&>>);

    assert((it[0] == cuda::std::tuple<DifferenceT, int>(0, 90)));
    assert((it[1] == cuda::std::tuple<DifferenceT, int>(1, 1)));
    assert((it[2] == cuda::std::tuple<DifferenceT, int>(2, 2)));
    assert((it[3] == cuda::std::tuple<DifferenceT, int>(3, 84)));

    // The index is relative to the start of the view, not to it.
    auto next = it + 1;
    assert((next[0] == cuda::std::tuple<DifferenceT, int>(1, 1)));
    assert((next[2] == cuda::std::tuple<DifferenceT, int>(3, 84)));
    assert((next[-1] == cuda::std::tuple<DifferenceT, int>(0, 90)));
  }

  // Value
  {
    auto view = cuda::std::views::iota(0, 4) | cuda::std::views::enumerate;
    auto it   = view.begin();

    using DifferenceT = cuda::std::iter_difference_t<decltype(it)>;
    static_assert(cuda::std::is_same_v<decltype(it[2]), cuda::std::tuple<DifferenceT, int>>);

    assert((it[0] == cuda::std::tuple<DifferenceT, int>(0, 0)));
    assert((it[1] == cuda::std::tuple<DifferenceT, int>(1, 1)));
    assert((it[2] == cuda::std::tuple<DifferenceT, int>(2, 2)));
    assert((it[3] == cuda::std::tuple<DifferenceT, int>(3, 3)));
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
