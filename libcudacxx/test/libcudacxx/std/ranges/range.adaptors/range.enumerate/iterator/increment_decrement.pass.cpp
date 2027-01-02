//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <ranges>

// class enumerate_view::iterator

// constexpr iterator& operator++();
// constexpr void operator++(int);
// constexpr iterator operator++(int) requires forward_range<Base>;
// constexpr iterator& operator--() requires bidirectional_range<Base>;
// constexpr iterator operator--(int) requires bidirectional_range<Base>;

#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

template <class T>
_CCCL_CONCEPT HasPreDecrement = _CCCL_REQUIRES_EXPR((T), T t)((--t));

template <class T>
_CCCL_CONCEPT HasPostDecrement = _CCCL_REQUIRES_EXPR((T), T t)((t--));

template <class Iterator>
using EnumerateIterator =
  cuda::std::ranges::iterator_t<cuda::std::ranges::enumerate_view<MinimalView<Iterator, sentinel_wrapper<Iterator>>>>;

using InputEnumerateIterator   = EnumerateIterator<cpp20_input_iterator<int*>>;
using ForwardEnumerateIterator = EnumerateIterator<forward_iterator<int*>>;
using BidiEnumerateIterator    = EnumerateIterator<bidirectional_iterator<int*>>;

static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<InputEnumerateIterator&>()++), void>);
static_assert(
  cuda::std::is_same_v<decltype(cuda::std::declval<ForwardEnumerateIterator&>()++), ForwardEnumerateIterator>);
static_assert(!HasPreDecrement<ForwardEnumerateIterator>);
static_assert(!HasPostDecrement<ForwardEnumerateIterator>);
static_assert(HasPreDecrement<BidiEnumerateIterator>);
static_assert(HasPostDecrement<BidiEnumerateIterator>);

template <class Iterator>
TEST_FUNC constexpr auto makeView(int* first, int* last)
{
  using View = MinimalView<Iterator, sentinel_wrapper<Iterator>>;
  return cuda::std::ranges::enumerate_view<View>(View(Iterator(first), sentinel_wrapper<Iterator>(Iterator(last))));
}

TEST_FUNC constexpr bool test()
{
  int buff[] = {10, 11, 12};

  // Input: both increments advance the index and the base iterator.
  {
    auto view = makeView<cpp20_input_iterator<int*>>(buff, buff + 3);
    auto it   = view.begin();
    static_assert(cuda::std::is_same_v<decltype(++it), decltype(it)&>);
    assert(&++it == &it);
    assert(it.index() == 1);
    assert(base(it.base()) == buff + 1);
    it++;
    assert(it.index() == 2);
    assert(base(it.base()) == buff + 2);
  }

  // Forward: postfix increment returns the previous position.
  {
    auto view = makeView<forward_iterator<int*>>(buff, buff + 3);
    auto it   = view.begin();
    auto old  = it++;
    assert(old.index() == 0);
    assert(base(old.base()) == buff);
    assert(it.index() == 1);
    assert(base(it.base()) == buff + 1);
    assert((*old == cuda::std::tuple<cuda::std::ptrdiff_t, int>(0, 10)));
  }

  // Bidirectional: decrement steps the index and the base iterator back together.
  {
    auto view = makeView<bidirectional_iterator<int*>>(buff, buff + 3);
    auto it   = view.begin();
    ++it;
    ++it;
    assert(&--it == &it);
    assert(it.index() == 1);
    assert(base(it.base()) == buff + 1);

    auto old = it--;
    assert(old.index() == 1);
    assert(base(old.base()) == buff + 1);
    assert(it.index() == 0);
    assert(base(it.base()) == buff);
    assert((*it == cuda::std::tuple<cuda::std::ptrdiff_t, int>(0, 10)));
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
