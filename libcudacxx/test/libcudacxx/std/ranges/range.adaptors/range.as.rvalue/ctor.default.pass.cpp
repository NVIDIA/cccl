//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// as_rvalue_view() requires default_initializable<V> = default;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "test_macros.h"
#include "types.h"

static_assert(!cuda::std::default_initializable<cuda::std::ranges::as_rvalue_view<NotDefaultConstructibleView>>);
static_assert(!cuda::std::default_initializable<cuda::std::ranges::as_rvalue_view<MoveOnlyView>>);
static_assert(cuda::std::default_initializable<cuda::std::ranges::as_rvalue_view<DefaultConstructibleView>>);
static_assert(
  cuda::std::is_nothrow_default_constructible_v<cuda::std::ranges::as_rvalue_view<DefaultConstructibleView>>);
static_assert(!cuda::std::is_nothrow_default_constructible_v<cuda::std::ranges::as_rvalue_view<ThrowingDefaultView>>);

TEST_FUNC constexpr bool test()
{
  {
    cuda::std::ranges::as_rvalue_view<DefaultConstructibleView> view;
    assert(view.base().i_ == 23);
  }
  {
    // The default constructor is not explicit.
    cuda::std::ranges::as_rvalue_view<DefaultConstructibleView> view = {};
    assert(view.base().i_ == 23);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
