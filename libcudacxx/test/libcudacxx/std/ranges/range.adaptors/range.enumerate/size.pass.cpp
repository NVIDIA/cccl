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

// constexpr auto size() requires sized_range<V>;
// constexpr auto size() const requires sized_range<const V>;

#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"
#include "types.h"

template <class T>
_CCCL_CONCEPT HasMemberSize = _CCCL_REQUIRES_EXPR((T), T t)((t.size()));

struct NonSizedRangeView : cuda::std::ranges::view_base
{
  using iterator = forward_iterator<int*>;
  TEST_FUNC iterator begin() const;
  TEST_FUNC iterator end() const;
};

static_assert(!cuda::std::ranges::sized_range<NonSizedRangeView>);
static_assert(!cuda::std::ranges::sized_range<const NonSizedRangeView>);

static_assert(!HasMemberSize<cuda::std::ranges::enumerate_view<NonSizedRangeView>>);
static_assert(!HasMemberSize<const cuda::std::ranges::enumerate_view<NonSizedRangeView>>);

struct NonConstSizedView : cuda::std::ranges::view_base
{
  using iterator = forward_iterator<int*>;
  TEST_FUNC iterator begin() const;
  TEST_FUNC iterator end() const;
  TEST_FUNC cuda::std::size_t size();
};

// Test the pathological type where it is sized if it's non-const but not sized if it's const.
static_assert(cuda::std::ranges::sized_range<NonConstSizedView>);
static_assert(!cuda::std::ranges::sized_range<const NonConstSizedView>);
static_assert(HasMemberSize<cuda::std::ranges::enumerate_view<NonConstSizedView>>);
static_assert(!HasMemberSize<const cuda::std::ranges::enumerate_view<NonConstSizedView>>);

TEST_FUNC constexpr bool test()
{
  int buffer[] = {1, 2, 3};

  // Non-const and const are sized
  {
    auto view = cuda::std::views::enumerate(buffer);
    assert(view.size() == 3);
    assert(cuda::std::as_const(view).size() == 3);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
