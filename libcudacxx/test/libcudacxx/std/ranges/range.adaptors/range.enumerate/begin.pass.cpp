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

// constexpr auto begin() requires (!simple-view<V>);
// constexpr auto begin() const requires range-with-movable-references<const V>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/ranges>
#include <cuda/std/tuple>

#include "test_iterators.h"
#include "test_macros.h"
#include "types.h"

// Types

template <bool Simple>
struct CommonView : cuda::std::ranges::view_base
{
  template <bool Simple2 = Simple, cuda::std::enable_if_t<!Simple2, int> = 0>
  TEST_FUNC constexpr cuda::std::tuple<cuda::std::ptrdiff_t, int>* begin()
  {
    return nullptr;
  }
  TEST_FUNC constexpr const cuda::std::tuple<cuda::std::ptrdiff_t, int>* begin() const
  {
    return nullptr;
  }
  template <bool Simple2 = Simple, cuda::std::enable_if_t<!Simple2, int> = 0>
  TEST_FUNC constexpr cuda::std::tuple<cuda::std::ptrdiff_t, int>* end()
  {
    return nullptr;
  }
  TEST_FUNC constexpr const cuda::std::tuple<cuda::std::ptrdiff_t, int>* end() const
  {
    return nullptr;
  }
};
using SimpleCommonView    = CommonView<true>;
using NonSimpleCommonView = CommonView<false>;

struct NoConstBeginView : cuda::std::ranges::view_base
{
  TEST_FUNC constexpr cuda::std::tuple<cuda::std::ptrdiff_t, int>* begin()
  {
    return nullptr;
  }
  TEST_FUNC constexpr cuda::std::tuple<cuda::std::ptrdiff_t, int>* end()
  {
    return nullptr;
  }
};

// SFINAE

template <class T>
_CCCL_CONCEPT HasConstBegin = _CCCL_REQUIRES_EXPR((T), const T ct)((ct.begin()));

template <class T>
_CCCL_CONCEPT HasBegin = _CCCL_REQUIRES_EXPR((T), T t)((t.begin()));

// Because const begin() and non-const begin() returns different types: iterator<true> vs. iterator<false>
template <class T>
_CCCL_CONCEPT HasConstAndNonConstBegin = _CCCL_REQUIRES_EXPR((T), T t, const T ct)(
  requires(HasConstBegin<T>), requires(!cuda::std::same_as<decltype(t.begin()), decltype(ct.begin())>));

template <class T>
_CCCL_CONCEPT HasOnlyNonConstBegin = HasBegin<T> && !HasConstBegin<T>;

template <class T>
_CCCL_CONCEPT HasOnlyConstBegin = HasConstBegin<T> && !HasConstAndNonConstBegin<T>;

// simple-view<V>
static_assert(HasOnlyConstBegin<cuda::std::ranges::enumerate_view<SimpleCommonView>>);

// !simple-view<V> && range<const V>
static_assert(HasConstAndNonConstBegin<cuda::std::ranges::enumerate_view<NonSimpleCommonView>>);

// !range<const V>
static_assert(HasOnlyNonConstBegin<cuda::std::ranges::enumerate_view<NoConstBeginView>>);

TEST_FUNC constexpr bool test()
{
  int buff[] = {1, 2, 3, 4, 5, 6, 7, 8};

  // Check the return type of begin()
  {
    RangeView range(buff, buff + 1);

    cuda::std::ranges::enumerate_view view(range);
    using Iterator = cuda::std::ranges::iterator_t<decltype(view)>;
    static_assert(cuda::std::same_as<Iterator, decltype(view.begin())>);
    // static_assert(cuda::std::same_as<ValueType<int>, decltype(*view.begin())>);
  }

  // begin() over an empty range
  {
    RangeView range(buff, buff);

    cuda::std::ranges::enumerate_view view(range);
    auto it = view.begin();
    assert(base(it.base()) == buff);
    assert(it == view.end());
  }

  // begin() over a 1-element range
  {
    RangeView range(buff, buff + 1);

    cuda::std::ranges::enumerate_view view(range);
    auto it = view.begin();
    assert(base(it.base()) == buff);
  }

  // begin() over an N-element range
  {
    RangeView range(buff, buff + 8);

    cuda::std::ranges::enumerate_view view(range);
    auto it = view.begin();
    assert(base(it.base()) == buff);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
