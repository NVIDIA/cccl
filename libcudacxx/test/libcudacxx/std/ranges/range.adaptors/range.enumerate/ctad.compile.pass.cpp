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

// template<class R>
//   enumerate_view(R&&) -> enumerate_view<views::all_t<R>>;

#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "test_iterators.h"
#include "test_macros.h"
#include "types.h"

TEST_FUNC constexpr bool test()
{
  {
    MinimalDefaultConstructedView jv;
    cuda::std::ranges::enumerate_view view(jv);
    static_assert(
      cuda::std::is_same_v<decltype(view), cuda::std::ranges::enumerate_view<MinimalDefaultConstructedView>>);
  }

  // Test with a range that isn't a view, to make sure we properly use views::all_t in the implementation.
  {
    NotAViewRange range;
    cuda::std::ranges::enumerate_view view(range);
    static_assert(cuda::std::is_same_v<decltype(view),
                                       cuda::std::ranges::enumerate_view<cuda::std::ranges::ref_view<NotAViewRange>>>);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
