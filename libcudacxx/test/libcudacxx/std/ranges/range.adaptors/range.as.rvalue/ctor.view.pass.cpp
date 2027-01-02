//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr explicit as_rvalue_view(V base);

#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

static_assert(cuda::std::is_constructible_v<cuda::std::ranges::as_rvalue_view<NotDefaultConstructibleView>, int>);

// Make sure this ctor is marked as "explicit".
static_assert(!cuda::std::is_convertible_v<NotDefaultConstructibleView,
                                           cuda::std::ranges::as_rvalue_view<NotDefaultConstructibleView>>);
static_assert(!cuda::std::is_convertible_v<int, cuda::std::ranges::as_rvalue_view<NotDefaultConstructibleView>>);

static_assert(cuda::std::is_nothrow_constructible_v<cuda::std::ranges::as_rvalue_view<SimpleView>, SimpleView>);

TEST_FUNC constexpr bool test()
{
  int buf[] = {1, 2, 3};

  {
    cuda::std::ranges::as_rvalue_view<NotDefaultConstructibleView> view(42);
    assert(view.base().i_ == 42);
  }
  {
    cuda::std::ranges::as_rvalue_view<MoveOnlyView> view(MoveOnlyView{buf, buf + 3});
    assert(cuda::std::move(view).base().begin_ == buf);
  }
  {
    SimpleView base(buf, buf + 3);
    cuda::std::ranges::as_rvalue_view<SimpleView> view(base);
    assert(view.base().begin_ == buf);
    assert(view.base().end_ == buf + 3);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
