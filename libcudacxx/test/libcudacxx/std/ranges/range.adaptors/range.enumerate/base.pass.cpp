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

// constexpr V base() const & requires copy_constructible<V>;
// constexpr V base() &&;

#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "MoveOnly.h"
#include "test_macros.h"
#include "types.h"

template <class T>
_CCCL_CONCEPT HasBase = _CCCL_REQUIRES_EXPR((T), T&& t)((cuda::std::forward<T>(t).base()));

// SFINAE

static_assert(HasBase<cuda::std::ranges::enumerate_view<RangeView> const&>);
static_assert(HasBase<cuda::std::ranges::enumerate_view<RangeView>&&>);

struct MoveOnlyView : RangeView
{
  MoveOnly mo;
};

static_assert(!HasBase<cuda::std::ranges::enumerate_view<MoveOnlyView> const&>);
static_assert(HasBase<cuda::std::ranges::enumerate_view<MoveOnlyView>&&>);

TEST_FUNC constexpr bool test()
{
  // Check the const& overload
  {
    int buff[] = {0, 1, 2, 3};

    RangeView range(buff, buff + 4);

    cuda::std::ranges::enumerate_view<RangeView> view{range};
    decltype(auto) result = view.base();
    static_assert(cuda::std::same_as<decltype(result), RangeView>);
    assert(result.wasCopyInitialized);
    assert(range.begin() == result.begin());
    assert(range.end() == result.end());
  }
  {
    int buff[] = {0, 1, 2, 3};

    RangeView const range(buff, buff + 4);

    cuda::std::ranges::enumerate_view<RangeView> const view{range};
    decltype(auto) result = view.base();
    static_assert(cuda::std::same_as<decltype(result), RangeView>);
    assert(result.wasCopyInitialized);
    assert(range.begin() == result.begin());
    assert(range.end() == result.end());
  }

  // Check the && overload
  {
    int buff[] = {0, 1, 2, 3};

    RangeView const range(buff, buff + 4);

    cuda::std::ranges::enumerate_view<RangeView> view{range};
    decltype(auto) result = cuda::std::move(view).base();
    static_assert(cuda::std::same_as<decltype(result), RangeView>);
    assert(result.wasMoveInitialized);
    assert(range.begin() == result.begin());
    assert(range.end() == result.end());
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
