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

// constexpr explicit enumerate_view(V base);

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

TEST_FUNC constexpr bool test()
{
  using EnumerateView = cuda::std::ranges::enumerate_view<RangeView>;

  {
    cuda::std::array base = {0, 1, 2, 3, 84};

    RangeView range(base.begin(), base.end());
    EnumerateView view{range};

    auto baseIt = base.begin();
    auto viewIt = view.begin();
    for (cuda::std::size_t index = 0; index != base.size(); ++index)
    {
      auto [vi, vv] = *viewIt;
      assert(cuda::std::cmp_equal(index, vi));
      assert(*baseIt == vv);

      ++baseIt;
      ++viewIt;
    }
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
