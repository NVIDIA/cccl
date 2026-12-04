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

// constexpr enumerate_view() requires default_initializable<V>;

#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include "test_macros.h"

TEST_GLOBAL_VARIABLE constexpr int buff[] = {0, 1};

template <bool DefaultConstructible>
struct DefaultConstructibleView : cuda::std::ranges::view_base
{
  template <bool DefaultConstructible2 = DefaultConstructible, cuda::std::enable_if_t<DefaultConstructible2, int> = 0>
  TEST_FUNC constexpr DefaultConstructibleView()
      : begin_(buff)
      , end_(buff + 1)
  {}

  TEST_FUNC constexpr int const* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr int const* end() const
  {
    return end_;
  }

  int const* begin_;
  int const* end_;
};

static_assert(cuda::std::is_default_constructible_v<cuda::std::ranges::enumerate_view<DefaultConstructibleView<true>>>);
static_assert(
  !cuda::std::is_default_constructible_v<cuda::std::ranges::enumerate_view<DefaultConstructibleView<false>>>);

TEST_FUNC constexpr bool test()
{
  using EnumerateView = cuda::std::ranges::enumerate_view<DefaultConstructibleView<true>>;
  using Element       = cuda::std::tuple<cuda::std::ranges::iterator_t<EnumerateView>::difference_type, int>;

  {
    EnumerateView view;

    assert((*view.begin() == Element{0, 0}));
    assert((*view.end() == Element{1, 1}));

    auto [bi, bv] = *view.begin();
    assert(bi == 0);
    assert(bv == 0);

    auto [ei, ev] = *view.end();
    assert(ei == 1);
    assert(ev == 1);
  }
  {
    EnumerateView view = {};

    assert((*view.begin() == Element{0, 0}));
    assert((*view.end() == Element{1, 1}));

    auto [bi, bv] = *view.begin();
    assert(bi == 0);
    assert(bv == 0);

    auto [ei, ev] = *view.end();
    assert(ei == 1);
    assert(ev == 1);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
